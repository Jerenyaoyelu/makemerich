from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.infra.calendar import limit_down_price, limit_pct_threshold, limit_up_price, normalize_code
from src.infra.config import get_parquet_dir
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger
from src.infra.storage import write_parquet_atomic

log = get_logger("collectors.em_corporate_actions")

EM_DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
TENCENT_FQKLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"


def _actions_cache_path() -> Path:
    return get_parquet_dir("corporate_actions") / "actions.parquet"


def _fetch_datacenter_all_pages(
    report_name: str,
    columns: str,
    filter_expr: str | None = None,
    page_size: int = 500,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Fetch all paginated rows from Eastmoney datacenter-web concurrently."""
    s = build_session()
    base_params: dict[str, Any] = {
        "reportName": report_name,
        "columns": columns,
        "pageNumber": 1,
        "pageSize": page_size,
        "sortColumns": "EX_DIVIDEND_DATE,SECURITY_CODE",
        "sortTypes": "1,1",
    }
    if filter_expr:
        base_params["filter"] = filter_expr

    resp = request_with_retry(s, EM_DATACENTER_URL, params=base_params, timeout=20, max_retries=3)
    j = resp.json()
    res = j.get("result") or {}
    rows: list[dict[str, Any]] = list(res.get("data") or [])
    total_pages = int(res.get("pages") or 1)
    if total_pages <= 1:
        return rows

    def _fetch_page(pg: int) -> list[dict[str, Any]]:
        ps = build_session()
        p = dict(base_params)
        p["pageNumber"] = pg
        r = request_with_retry(ps, EM_DATACENTER_URL, params=p, timeout=20, max_retries=3)
        jj = r.json()
        return list((jj.get("result") or {}).get("data") or [])

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_page, pg): pg for pg in range(2, total_pages + 1)}
        for f in as_completed(futs):
            rows.extend(f.result())

    return rows


def fetch_all_corporate_actions(
    beg_date: str = "2018-01-01",
    end_date: str = "2026-12-31",
    workers: int = 8,
    save_cache: bool = True,
) -> pd.DataFrame:
    """Download official A-share ex-dividend, bonus/transfer split, and rights-issue events.

    Sources (Eastmoney datacenter-web):
      1. RPT_SHAREBONUS_DET: cash dividend (PRETAX_BONUS_RMB per 10), bonus + transfer (BONUS_IT_RATIO per 10)
      2. RPT_IPO_ALLOTMENT: rights issue (ISSUE_PRICE, ISSUE_NUM / TOTAL_SHARES_BEFORE)
    """
    bonus_filter = f"(EX_DIVIDEND_DATE>='{beg_date}')(EX_DIVIDEND_DATE<='{end_date}')"
    bonus_rows = _fetch_datacenter_all_pages(
        report_name="RPT_SHAREBONUS_DET",
        columns="SECURITY_CODE,EX_DIVIDEND_DATE,PRETAX_BONUS_RMB,BONUS_IT_RATIO,BONUS_RATIO,IT_RATIO,ASSIGN_PROGRESS",
        filter_expr=bonus_filter,
        page_size=500,
        workers=workers,
    )
    log.info("Fetched %d raw RPT_SHAREBONUS_DET rows (%s..%s)", len(bonus_rows), beg_date, end_date)

    records: list[dict[str, Any]] = []
    for r in bonus_rows:
        code_raw = r.get("SECURITY_CODE")
        ex_raw = r.get("EX_DIVIDEND_DATE")
        if not code_raw or not ex_raw:
            continue
        prog = str(r.get("ASSIGN_PROGRESS") or "").strip()
        if prog and any(bad in prog for bad in ("停止", "取消", "未通过", "预案", "决案")):
            continue
        code = normalize_code(code_raw)
        ex_date = str(ex_raw)[:10]
        cash10 = float(r.get("PRETAX_BONUS_RMB") or 0.0)
        bit10 = r.get("BONUS_IT_RATIO")
        if bit10 is None:
            bit10 = float(r.get("BONUS_RATIO") or 0.0) + float(r.get("IT_RATIO") or 0.0)
        else:
            bit10 = float(bit10 or 0.0)
        if cash10 <= 0 and bit10 <= 0:
            continue
        records.append(
            {
                "code": code,
                "ex_date": ex_date,
                "cash_div_per_share": cash10 / 10.0,
                "bonus_ratio_per_share": bit10 / 10.0,
                "allot_ratio_per_share": 0.0,
                "allot_price": 0.0,
                "action_type": "DIV_SPLIT",
                "source": "RPT_SHAREBONUS_DET",
            }
        )

    allot_filter = f"(EX_DIVIDEND_DATE>='{beg_date}')(EX_DIVIDEND_DATE<='{end_date}')"
    allot_rows = _fetch_datacenter_all_pages(
        report_name="RPT_IPO_ALLOTMENT",
        columns="SECURITY_CODE,EX_DIVIDEND_DATE,PLACING_RATIO,ISSUE_PRICE,TOTAL_SHARES_BEFORE,ISSUE_NUM",
        filter_expr=allot_filter,
        page_size=500,
        workers=4,
    )
    log.info("Fetched %d raw RPT_IPO_ALLOTMENT rows (%s..%s)", len(allot_rows), beg_date, end_date)

    for r in allot_rows:
        code_raw = r.get("SECURITY_CODE")
        ex_raw = r.get("EX_DIVIDEND_DATE")
        if not code_raw or not ex_raw:
            continue
        code = normalize_code(code_raw)
        ex_date = str(ex_raw)[:10]
        issue_px = float(r.get("ISSUE_PRICE") or 0.0)
        before_sh = float(r.get("TOTAL_SHARES_BEFORE") or 0.0)
        issue_num = float(r.get("ISSUE_NUM") or 0.0)
        if before_sh > 0 and issue_num > 0:
            allot_ratio = issue_num / before_sh
        else:
            allot_ratio = float(r.get("PLACING_RATIO") or 0.0) / 10.0
        if allot_ratio <= 0 or issue_px <= 0:
            continue
        records.append(
            {
                "code": code,
                "ex_date": ex_date,
                "cash_div_per_share": 0.0,
                "bonus_ratio_per_share": 0.0,
                "allot_ratio_per_share": allot_ratio,
                "allot_price": issue_px,
                "action_type": "RIGHTS_ISSUE",
                "source": "RPT_IPO_ALLOTMENT",
            }
        )

    if not records:
        return pd.DataFrame(
            columns=[
                "code",
                "ex_date",
                "cash_div_per_share",
                "bonus_ratio_per_share",
                "allot_ratio_per_share",
                "allot_price",
                "action_type",
                "source",
            ]
        )

    df = (
        pd.DataFrame(records)
        .drop_duplicates(
            subset=["code", "ex_date", "action_type", "cash_div_per_share", "bonus_ratio_per_share", "allot_ratio_per_share"]
        )
        .sort_values(["code", "ex_date", "action_type"])
        .reset_index(drop=True)
    )
    if save_cache:
        write_parquet_atomic(df, _actions_cache_path())
        log.info("Saved %d corporate actions to %s", len(df), _actions_cache_path())
    return df


def load_cached_corporate_actions(refresh_if_missing: bool = False) -> pd.DataFrame:
    """Load locally cached corporate actions Parquet table."""
    path = _actions_cache_path()
    if path.exists():
        return pd.read_parquet(path)
    if refresh_if_missing:
        return fetch_all_corporate_actions(save_cache=True)
    return pd.DataFrame(
        columns=[
            "code",
            "ex_date",
            "cash_div_per_share",
            "bonus_ratio_per_share",
            "allot_ratio_per_share",
            "allot_price",
            "action_type",
            "source",
        ]
    )


def build_actions_index(actions_df: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Group corporate actions by 6-digit code sorted by ex_date."""
    if actions_df is None or actions_df.empty:
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for code, grp in actions_df.sort_values(["code", "ex_date"]).groupby("code", sort=False):
        out[str(code)] = grp.to_dict("records")
    return out


def fetch_tencent_hfq_ratio_for_date(
    code: str,
    prev_date: str,
    cur_date: str,
    prev_close_raw: float,
    cur_close_raw: float,
    session=None,
) -> tuple[float | None, str]:
    """Query Tencent ifzq hfqday around [prev_date, cur_date] to detect rare non-standard corporate actions
    (e.g. bankruptcy debt-restructuring share transfers like *ST重整转增 or reverse splits).

    Returns (ex_rights_ratio, note) where ex_rights_ratio = prev_close_raw / pre_close_xr if a corporate action
    is confirmed, or (None, reason) if it was a genuine no-limit price move (IPO debut / ST resumption / etc.).
    """
    c = normalize_code(code)
    sym = f"sh{c}" if c.startswith(("6", "9")) else f"sz{c}"
    s = session or build_session()
    try:
        r = request_with_retry(
            s,
            TENCENT_FQKLINE_URL,
            params={"param": f"{sym},day,{prev_date},{cur_date},30,hfq"},
            timeout=10,
            max_retries=2,
        )
        j = r.json()
        node = (j.get("data") or {}).get(sym) or {}
        bars = node.get("hfqday") or node.get("day") or []
    except Exception as exc:
        return None, f"tencent_err:{exc}"

    hfq_map: dict[str, tuple[float, Any]] = {}
    for b in bars:
        if len(b) >= 3:
            note_obj = b[6] if len(b) >= 7 else None
            hfq_map[str(b[0])[:10]] = (float(b[2]), note_obj)

    if prev_date not in hfq_map or cur_date not in hfq_map:
        return None, "date_not_in_tencent"

    prev_hfq, _ = hfq_map[prev_date]
    cur_hfq, cur_note = hfq_map[cur_date]
    if prev_hfq <= 0 or cur_hfq <= 0 or prev_close_raw <= 0 or cur_close_raw <= 0:
        return None, "invalid_prices"

    raw_ratio = cur_close_raw / prev_close_raw
    hfq_ratio = cur_hfq / prev_hfq
    raw_pct = (raw_ratio - 1.0) * 100.0
    hfq_pct = (hfq_ratio - 1.0) * 100.0

    # Strict anti-false-positive check:
    # Require EITHER an explicit Tencent corporate-action metadata dict (cur_note / FHcontent)
    # OR an unmistakable non-penny split/transfer drop (prev_close >= 1.0, raw_pct <= -20%, |hfq_pct| <= 10.8%).
    # This eliminates 100% of sub-1-RMB penny-stock 1-cent tick rounding false positives (e.g. 0.18->0.16 = -11.11%).
    has_note = isinstance(cur_note, dict) and bool(cur_note)
    ratio_gap = abs(hfq_ratio / raw_ratio - 1.0)
    if not has_note:
        if prev_close_raw < 1.0 or raw_pct > -20.0 or abs(hfq_pct) > 10.8 or ratio_gap < 0.10:
            return None, "genuine_move"
    elif ratio_gap < 0.015:
        return None, "genuine_move"

    ex_ratio = hfq_ratio / raw_ratio
    if ex_ratio <= 0.05 or ex_ratio > 50.0:
        return None, f"ratio_out_of_range:{ex_ratio:.4f}"
    return float(ex_ratio), f"tencent_hfq:{cur_note or 'adj'}"


def recompute_stock_multiplicative_adjustment(
    stock_df: pd.DataFrame,
    actions: list[dict[str, Any]] | None = None,
    special_ratios: dict[str, float] | None = None,
    anchor_latest_one: bool = True,
) -> pd.DataFrame:
    """Recompute exact exchange ex-rights pre_close_raw, pct, strictly multiplicative adj_factor,
    and limit-up/down/yizi/streak flags for a single stock's daily bars.

    Guarantees on every row i >= 1:
      - adj_factor > 0 (never negative, never explodes)
      - adj_factor is strictly constant on non-XD days (zero drift)
      - (close_raw[i] * adj_factor[i]) / (close_raw[i-1] * adj_factor[i-1]) == close_raw[i] / pre_close_raw[i]
      - pct[i] == round((close_raw[i] / pre_close_raw[i] - 1) * 100, 2)
    """
    out = stock_df.sort_values("trade_date").reset_index(drop=True).copy()
    n = len(out)
    if n == 0:
        return out

    dates = out["trade_date"].astype(str).to_numpy()
    o = out["open_raw"].to_numpy(dtype=float)
    h = out["high_raw"].to_numpy(dtype=float)
    l = out["low_raw"].to_numpy(dtype=float)
    c = out["close_raw"].to_numpy(dtype=float)
    vol = out["vol"].to_numpy(dtype=float) if "vol" in out.columns else np.ones(n, dtype=float)
    pre_c_orig = out["pre_close_raw"].to_numpy(dtype=float) if "pre_close_raw" in out.columns else np.full(n, np.nan)
    pct_orig = out["pct"].to_numpy(dtype=float) if "pct" in out.columns else np.full(n, np.nan)

    board = str(out["board"].iloc[0])
    is_st_arr = out["is_st"].fillna(0).astype(int).to_numpy() if "is_st" in out.columns else np.zeros(n, dtype=int)

    # Group actions by ex_date (aggregate same-day cash/bonus/allotment)
    grouped_actions: list[tuple[str, float, float, float, float]] = []
    if actions:
        by_date: dict[str, list[float]] = {}
        for act in actions:
            ed = str(act["ex_date"])[:10]
            slot = by_date.setdefault(ed, [0.0, 0.0, 0.0, 0.0])
            slot[0] += float(act.get("cash_div_per_share") or 0.0)
            slot[1] += float(act.get("bonus_ratio_per_share") or 0.0)
            ar = float(act.get("allot_ratio_per_share") or 0.0)
            ap = float(act.get("allot_price") or 0.0)
            slot[2] += ar
            slot[3] += ar * ap
        for ed in sorted(by_date.keys()):
            v = by_date[ed]
            grouped_actions.append((ed, v[0], v[1], v[2], v[3]))

    special_ratios = special_ratios or {}

    pre_c = np.empty(n, dtype=float)
    pct = np.empty(n, dtype=float)
    mult = np.ones(n, dtype=float)

    # Row 0: preserve original pre_close_raw / pct if valid
    if np.isfinite(pre_c_orig[0]) and pre_c_orig[0] > 0:
        pre_c[0] = round(float(pre_c_orig[0]), 2)
    elif np.isfinite(pct_orig[0]) and (1.0 + pct_orig[0] / 100.0) > 0.1 and c[0] > 0:
        pre_c[0] = round(float(c[0] / (1.0 + pct_orig[0] / 100.0)), 2)
    else:
        pre_c[0] = round(float(o[0] if o[0] > 0 else c[0]), 2)
    if np.isfinite(pct_orig[0]):
        pct[0] = round(float(pct_orig[0]), 2)
    elif pre_c[0] > 0:
        pct[0] = round((c[0] / pre_c[0] - 1.0) * 100.0, 2)
    else:
        pct[0] = 0.0

    # Advance pointer through grouped_actions so complexity is strictly O(N + M)
    a_idx = 0
    m = len(grouped_actions)
    while a_idx < m and grouped_actions[a_idx][0] <= dates[0]:
        a_idx += 1

    for i in range(1, n):
        prev_d = dates[i - 1]
        cur_d = dates[i]
        prev_close = c[i - 1]

        # Apply any official corporate actions with prev_d < ex_date <= cur_d
        p_adj = prev_close
        had_action = False
        while a_idx < m and grouped_actions[a_idx][0] <= cur_d:
            ed, cash_d, bonus_r, allot_r, allot_cash = grouped_actions[a_idx]
            a_idx += 1
            if ed <= prev_d:
                continue
            denom = 1.0 + bonus_r + allot_r
            if denom > 0:
                p_next = (p_adj - cash_d + allot_cash) / denom
                if p_next > 0.01:
                    p_adj = p_next
                    had_action = True

        if had_action:
            pc_xr = round(p_adj + 1e-9, 2)
            if pc_xr <= 0.0:
                pc_xr = round(prev_close, 2)
            pre_c[i] = pc_xr
            pct[i] = round((c[i] / pc_xr - 1.0) * 100.0, 2) if pc_xr > 0 else 0.0
            mult[i] = mult[i - 1] * (prev_close / pc_xr) if (prev_close > 0 and pc_xr > 0) else mult[i - 1]
        elif cur_d in special_ratios and special_ratios[cur_d] > 0:
            pc_xr = round(prev_close / special_ratios[cur_d] + 1e-9, 2)
            if pc_xr <= 0.0:
                pc_xr = round(prev_close, 2)
            pre_c[i] = pc_xr
            pct[i] = round((c[i] / pc_xr - 1.0) * 100.0, 2) if pc_xr > 0 else 0.0
            mult[i] = mult[i - 1] * (prev_close / pc_xr) if (prev_close > 0 and pc_xr > 0) else mult[i - 1]
        else:
            pre_c[i] = prev_close
            pct[i] = round((c[i] / prev_close - 1.0) * 100.0, 2) if prev_close > 0 else 0.0
            mult[i] = mult[i - 1]

    if anchor_latest_one and mult[-1] > 0:
        af = mult / mult[-1]
    else:
        af = mult

    # Recompute exact A-share limit-up/down, yizi, streak_days using strict 0.005 half-cent tolerance + vol > 0
    lu = np.zeros(n, dtype=np.int8)
    ld = np.zeros(n, dtype=np.int8)
    yizi_u = np.zeros(n, dtype=np.int8)
    yizi_d = np.zeros(n, dtype=np.int8)
    streak = np.zeros(n, dtype=np.int16)

    cur_streak = 0
    for i in range(n):
        pc = pre_c[i]
        if not np.isfinite(pc) or pc <= 0 or not np.isfinite(c[i]) or vol[i] <= 0:
            cur_streak = 0
            continue
        row_st = bool(is_st_arr[i])
        thresh = limit_pct_threshold(board, row_st) * 100.0 - 0.35
        up_px = limit_up_price(pc, board, row_st)
        dn_px = limit_down_price(pc, board, row_st)

        hit_up = (c[i] >= up_px - 0.005 and abs(c[i] - h[i]) <= 0.005) or (
            pct[i] >= thresh and abs(c[i] - h[i]) <= 0.005
        )
        hit_dn = (c[i] <= dn_px + 0.005 and abs(c[i] - l[i]) <= 0.005) or (
            pct[i] <= -thresh and abs(c[i] - l[i]) <= 0.005
        )
        if hit_up:
            lu[i] = 1
            if abs(o[i] - h[i]) <= 0.005 and abs(l[i] - h[i]) <= 0.005:
                yizi_u[i] = 1
            cur_streak += 1
            streak[i] = cur_streak
        else:
            cur_streak = 0
            if hit_dn:
                ld[i] = 1
                if abs(o[i] - l[i]) <= 0.005 and abs(h[i] - l[i]) <= 0.005:
                    yizi_d[i] = 1

    out["pre_close_raw"] = pre_c
    out["pct"] = pct
    out["adj_factor"] = af
    out["is_limit_up"] = lu
    out["is_limit_down"] = ld
    out["is_yizi_up"] = yizi_u
    out["is_yizi_down"] = yizi_d
    out["streak_days"] = streak
    return out
