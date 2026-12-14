from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

from src.collectors.em_corporate_actions import (
    build_actions_index,
    load_cached_corporate_actions,
    recompute_stock_multiplicative_adjustment,
)
from src.infra.calendar import (
    detect_board,
    em_secid,
    limit_down_price,
    limit_pct_threshold,
    limit_up_price,
    normalize_code,
)
from src.infra.config import load_settings
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger

log = get_logger("collectors.em_kline")

EM_KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
SOHU_BATCH_KLINE_URL = "https://q.stock.sohu.com/hisHq"

# Thread-safe circuit breaker for Eastmoney push2his + gentle concurrency cap for Tencent fallback
_EM_KLINE_LOCK = threading.Lock()
_EM_KLINE_FAIL_STREAK = 0
_EM_KLINE_COOLDOWN_UNTIL = 0.0
_EM_KLINE_BACKOFF_STEPS = (300.0, 900.0, 1800.0)
_TENCENT_KLINE_SEM = threading.Semaphore(4)


def _is_em_kline_in_cooldown() -> bool:
    with _EM_KLINE_LOCK:
        return time.time() < _EM_KLINE_COOLDOWN_UNTIL


def _record_em_kline_failure() -> tuple[int, float]:
    global _EM_KLINE_FAIL_STREAK, _EM_KLINE_COOLDOWN_UNTIL
    with _EM_KLINE_LOCK:
        _EM_KLINE_FAIL_STREAK += 1
        cd = 0.0
        if _EM_KLINE_FAIL_STREAK >= 3:
            step_idx = min(_EM_KLINE_FAIL_STREAK - 3, len(_EM_KLINE_BACKOFF_STEPS) - 1)
            cd = _EM_KLINE_BACKOFF_STEPS[step_idx]
            _EM_KLINE_COOLDOWN_UNTIL = max(_EM_KLINE_COOLDOWN_UNTIL, time.time() + cd)
        return _EM_KLINE_FAIL_STREAK, cd


def _record_em_kline_success() -> None:
    global _EM_KLINE_FAIL_STREAK, _EM_KLINE_COOLDOWN_UNTIL
    with _EM_KLINE_LOCK:
        _EM_KLINE_FAIL_STREAK = 0
        _EM_KLINE_COOLDOWN_UNTIL = 0.0


def _secid_to_tencent_sym(secid: str) -> str:
    mkt, code = secid.split(".", 1)
    return f"sh{code}" if mkt == "1" else f"sz{code}"


def _fetch_tencent_kline_raw(
    secid: str, beg: str, end: str, session=None
) -> list[str]:
    """Fallback daily raw K-line fetcher via Tencent web.ifzq.gtimg.cn (immune to push2his drops).
    Automatically chunks multi-year ranges because Tencent rejects single-request counts > 2000.
    """
    s = session or build_session()
    sym = _secid_to_tencent_sym(secid)
    beg_fmt = f"{beg[:4]}-{beg[4:6]}-{beg[6:8]}" if "-" not in beg else beg[:10]
    end_fmt = f"{end[:4]}-{end[4:6]}-{end[6:8]}" if "-" not in end else end[:10]

    # Split into <=4-year chunks (each <=1000 trading days, strictly below Tencent's 2000-bar hard cap)
    start_yr = int(beg_fmt[:4])
    end_yr = int(end_fmt[:4])
    raw_by_date: dict[str, list[Any]] = {}
    yr = start_yr
    while yr <= end_yr:
        chunk_end_yr = min(end_yr, yr + 3)
        c_beg = beg_fmt if yr == start_yr else f"{yr}-01-01"
        c_end = end_fmt if chunk_end_yr == end_yr else f"{chunk_end_yr}-12-31"
        with _TENCENT_KLINE_SEM:
            resp = request_with_retry(
                s,
                TENCENT_KLINE_URL,
                params={"param": f"{sym},day,{c_beg},{c_end},1500,"},
                timeout=12,
                max_retries=3,
                backoff=0.6,
            )
            time.sleep(0.04)
        node = (resp.json().get("data") or {}).get(sym) or {}
        bars = node.get("day") or []
        for b in bars:
            if len(b) < 6:
                continue
            td = str(b[0])[:10]
            if beg_fmt <= td <= end_fmt:
                raw_by_date[td] = b
        yr = chunk_end_yr + 1

    out: list[str] = []
    prev_c = None
    for td in sorted(raw_by_date.keys()):
        b = raw_by_date[td]
        o, cl, hi, lo = float(b[1]), float(b[2]), float(b[3]), float(b[4])
        vol = float(b[5])
        # Tencent index/stock day bars report volume in lots (手); amount may be absent -> estimate if missing
        amt = float(b[8]) if len(b) >= 9 and str(b[8]).replace(".", "", 1).isdigit() else vol * 100.0 * cl
        pct = ((cl / prev_c - 1.0) * 100.0) if (prev_c and prev_c > 0) else 0.0
        prev_c = cl
        # Match Eastmoney CSV layout: td,o,c,h,l,vol,amt,amp,pct,chg,turn
        out.append(f"{td},{o},{cl},{hi},{lo},{vol},{amt},0,{pct:.2f},0,0")
    return out


def _fetch_kline_raw(
    secid: str, fqt: int, beg: str, end: str, session=None
) -> list[str]:
    s = session or build_session()
    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": 101,
        "fqt": fqt,
        "beg": beg.replace("-", ""),
        "end": end.replace("-", ""),
    }
    if fqt == 0 and _is_em_kline_in_cooldown():
        return _fetch_tencent_kline_raw(secid, beg=beg, end=end, session=s)

    try:
        resp = request_with_retry(s, EM_KLINE_URL, params=params, timeout=10, max_retries=2)
        data = resp.json().get("data") or {}
        lines = data.get("klines") or []
        if lines:
            _record_em_kline_success()
            return lines
    except Exception as exc:
        if fqt == 0:
            streak, cd = _record_em_kline_failure()
            if streak <= 3 or streak % 50 == 0:
                cd_note = f" (tripped {int(cd)}s circuit breaker)" if cd > 0 else ""
                log.warning("EM push2his failed for %s (%s)%s; falling back to Tencent K-line", secid, exc, cd_note)
            return _fetch_tencent_kline_raw(secid, beg=beg, end=end, session=s)
        raise
    return []


def fetch_benchmark_indices(beg: str = "20180901", end: str = "20261231") -> pd.DataFrame:
    """Fetch official exchange benchmark indices for RegPressureEngine."""
    cfg = load_settings()["benchmark_indices"]
    s = build_session()
    frames = []
    for key, secid in cfg.items():
        lines = _fetch_kline_raw(secid, fqt=0, beg=beg, end=end, session=s)
        rows = []
        for ln in lines:
            p = ln.split(",")
            if len(p) < 9:
                continue
            rows.append(
                {
                    "trade_date": p[0],
                    "index_key": key,
                    "secid": secid,
                    "open": float(p[1]),
                    "close": float(p[2]),
                    "high": float(p[3]),
                    "low": float(p[4]),
                    "vol": float(p[5]),
                    "amount": float(p[6]),
                    "pct": float(p[8]),
                }
            )
        if rows:
            frames.append(pd.DataFrame(rows))
            log.info("Fetched benchmark index %s (%s): %d bars", key, secid, len(rows))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["index_key", "trade_date"]).reset_index(drop=True)


def compute_limit_and_streak_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Given single-stock sorted daily bars with raw OHLC + pre_close_raw + board + is_st,
    compute exact A-share limit-up/down, yizi-up/down, and streak_days flags."""
    out = df.copy()
    board = str(out["board"].iloc[0])
    is_st_arr = out["is_st"].fillna(0).astype(int).to_numpy() if "is_st" in out.columns else np.zeros(len(out), dtype=int)

    pre_c = out["pre_close_raw"].to_numpy(dtype=float)
    o = out["open_raw"].to_numpy(dtype=float)
    h = out["high_raw"].to_numpy(dtype=float)
    l = out["low_raw"].to_numpy(dtype=float)
    c = out["close_raw"].to_numpy(dtype=float)
    pct = out["pct"].to_numpy(dtype=float)
    vol = out["vol"].to_numpy(dtype=float) if "vol" in out.columns else np.ones(len(out), dtype=float)

    n = len(out)
    lu = np.zeros(n, dtype=np.int8)
    ld = np.zeros(n, dtype=np.int8)
    yizi_u = np.zeros(n, dtype=np.int8)
    yizi_d = np.zeros(n, dtype=np.int8)
    streak = np.zeros(n, dtype=np.int16)

    cur_streak = 0
    for i in range(n):
        pc = pre_c[i]
        if np.isnan(pc) or pc <= 0 or np.isnan(c[i]) or vol[i] <= 0:
            cur_streak = 0
            continue
        row_st = bool(is_st_arr[i])
        thresh = limit_pct_threshold(board, row_st) * 100.0 - 0.35
        up_px = limit_up_price(pc, board, row_st)
        dn_px = limit_down_price(pc, board, row_st)
        # Strict half-cent tolerance + vol > 0 (100% consistent with job_post_close.py)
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

    out["is_limit_up"] = lu
    out["is_limit_down"] = ld
    out["is_yizi_up"] = yizi_u
    out["is_yizi_down"] = yizi_d
    out["streak_days"] = streak
    return out


def fetch_stock_kline_dual(
    code: str,
    name: str = "",
    industry: str = "UNKNOWN",
    beg: str = "20181001",
    end: str = "20261231",
    session=None,
    actions: list[dict[str, Any]] | None = None,
) -> pd.DataFrame | None:
    """Fetch raw daily K-lines (fqt=0 with Tencent fallback) and compute exact, strictly multiplicative
    ex-rights pre_close_raw, pct, and adj_factor from official exchange corporate actions.

    Never uses Eastmoney linear-subtracted QFQ (fqt=1), eliminating negative-QFQ jumps and XD drift.
    """
    c = normalize_code(code)
    secid = em_secid(c)
    s = session or build_session()
    raw_lines = _fetch_kline_raw(secid, fqt=0, beg=beg, end=end, session=s)
    if not raw_lines:
        return None

    board = detect_board(c)
    is_st = int(("ST" in name.upper()) or ("退" in name))
    rows: list[dict[str, Any]] = []
    for ln in raw_lines:
        p = ln.split(",")
        if len(p) < 11:
            continue
        td = p[0]
        o, cl, hi, lo = float(p[1]), float(p[2]), float(p[3]), float(p[4])
        vol, amt = float(p[5]), float(p[6])
        if cl <= 0 or vol <= 0:
            continue
        pct = float(p[8])
        turn = float(p[10])
        rows.append(
            {
                "trade_date": td,
                "code": c,
                "name": name,
                "board": board,
                "is_st": is_st,
                "industry": industry,
                "open_raw": o,
                "high_raw": hi,
                "low_raw": lo,
                "close_raw": cl,
                "adj_factor": 1.0,
                "pct": pct,
                "vol": vol,
                "amount": amt,
                "turnover": turn,
            }
        )
    if not rows:
        return None

    df = pd.DataFrame(rows).sort_values("trade_date").reset_index(drop=True)
    if actions is None:
        cached = load_cached_corporate_actions(refresh_if_missing=False)
        if not cached.empty:
            sub_act = cached[cached["code"] == c]
            actions = sub_act.to_dict("records") if not sub_act.empty else []
        else:
            actions = []

    df = recompute_stock_multiplicative_adjustment(df, actions=actions, anchor_latest_one=True)

    # Historical PIT float market cap (亿元) inferred from amount / (turnover/100), smoothed by 10d median
    # Avoids look-ahead bias from current share count * historical price!
    raw_cap = np.where(
        (df["turnover"] >= 0.3) & (df["amount"] > 0),
        (df["amount"] / (df["turnover"] / 100.0)) / 1e8,
        np.nan,
    )
    cap_s = pd.Series(raw_cap)
    df["mktcap_float_yi"] = cap_s.rolling(10, min_periods=1).median().ffill().bfill()
    return df


def _fetch_sohu_batch_chunk(
    codes: list[str], beg_ymd: str, end_ymd: str, session=None
) -> dict[str, list[dict[str, Any]]]:
    """Fetch raw daily OHLCV + exact amount + exact turnover for a batch of codes via Sohu hisHq."""
    if not codes:
        return {}
    s = session or build_session()
    code_param = ",".join(f"cn_{c}" for c in codes)
    resp = request_with_retry(
        s,
        SOHU_BATCH_KLINE_URL,
        params={"code": code_param, "start": beg_ymd, "end": end_ymd},
        timeout=12,
        max_retries=2,
        backoff=0.8,
    )
    payload = resp.json()
    if not isinstance(payload, list):
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for item in payload:
        if not isinstance(item, dict) or item.get("status") != 0:
            continue
        raw_code = str(item.get("code") or "")
        c = normalize_code(raw_code.replace("cn_", ""))
        hq = item.get("hq") or []
        parsed_rows: list[dict[str, Any]] = []
        # Sohu returns newest-first -> reverse to ascending chronological order
        for r in reversed(hq):
            if not isinstance(r, list) or len(r) < 10:
                continue
            try:
                td = str(r[0])[:10]
                o, cl = float(r[1]), float(r[2])
                pct = float(str(r[4]).replace("%", "").strip() or 0.0)
                lo, hi = float(r[5]), float(r[6])
                vol = float(r[7])  # lots (手)
                amt = float(r[8]) * 10000.0  # 万元 -> 元
                turn = float(str(r[9]).replace("%", "").strip() or 0.0)
                if cl <= 0 or vol <= 0:
                    continue
                parsed_rows.append(
                    {
                        "trade_date": td,
                        "open_raw": o,
                        "high_raw": hi,
                        "low_raw": lo,
                        "close_raw": cl,
                        "pct": pct,
                        "vol": vol,
                        "amount": amt,
                        "turnover": turn,
                    }
                )
            except Exception:
                continue
        if parsed_rows:
            out[c] = parsed_rows
    return out


def fetch_sohu_kline_batch(
    meta_df: pd.DataFrame,
    beg: str,
    end: str,
    batch_size: int = 35,
) -> pd.DataFrame:
    """Fast, exact-amount/turnover multi-stock batch historical K-line fetcher via Sohu hisHq (~90 calls for 3,200 stocks)."""
    beg_ymd = beg.replace("-", "")
    end_ymd = end.replace("-", "")
    meta_clean = meta_df[["code", "name", "industry"]].drop_duplicates(subset=["code"]).copy()
    meta_clean["code"] = meta_clean["code"].map(normalize_code)
    meta_map = meta_clean.set_index("code").to_dict("index")
    all_codes = meta_clean["code"].tolist()
    actions_idx = build_actions_index(load_cached_corporate_actions(refresh_if_missing=False))

    s = build_session()
    raw_by_code: dict[str, list[dict[str, Any]]] = {}

    def _fetch_resilient(chunk: list[str]) -> None:
        if not chunk:
            return
        try:
            got = _fetch_sohu_batch_chunk(chunk, beg_ymd, end_ymd, session=s)
            raw_by_code.update(got)
            time.sleep(0.18)
        except Exception:
            if len(chunk) <= 4:
                for sc in chunk:
                    try:
                        time.sleep(0.15)
                        got = _fetch_sohu_batch_chunk([sc], beg_ymd, end_ymd, session=s)
                        raw_by_code.update(got)
                    except Exception:
                        pass
            else:
                mid = len(chunk) // 2
                time.sleep(0.4)
                _fetch_resilient(chunk[:mid])
                _fetch_resilient(chunk[mid:])

    total_batches = (len(all_codes) + batch_size - 1) // batch_size
    for b_idx in range(0, len(all_codes), batch_size):
        chunk = all_codes[b_idx : b_idx + batch_size]
        _fetch_resilient(chunk)
        cur_b = b_idx // batch_size + 1
        if cur_b % 20 == 0 or cur_b == total_batches:
            log.info(
                "Sohu batch kline progress: batch %d/%d (ok=%d/%d)",
                cur_b,
                total_batches,
                len(raw_by_code),
                len(all_codes),
            )

    frames: list[pd.DataFrame] = []
    for c, rows in raw_by_code.items():
        m = meta_map.get(c, {})
        name = str(m.get("name") or "")
        ind = str(m.get("industry") or "UNKNOWN")
        board = detect_board(c)
        is_st = int(("ST" in name.upper()) or ("退" in name))
        df = pd.DataFrame(rows).sort_values("trade_date").reset_index(drop=True)
        df["code"] = c
        df["name"] = name
        df["board"] = board
        df["is_st"] = is_st
        df["industry"] = ind
        df["adj_factor"] = 1.0
        df = recompute_stock_multiplicative_adjustment(df, actions=actions_idx.get(c, []), anchor_latest_one=True)
        raw_cap = np.where(
            (df["turnover"] >= 0.3) & (df["amount"] > 0),
            (df["amount"] / (df["turnover"] / 100.0)) / 1e8,
            np.nan,
        )
        df["mktcap_float_yi"] = pd.Series(raw_cap).rolling(10, min_periods=1).median().ffill().bfill()
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_kline_batch(
    meta_df: pd.DataFrame,
    beg: str = "20181001",
    end: str = "20261231",
    workers: int = 10,
    required_dates: list[str] | None = None,
) -> pd.DataFrame:
    """Concurrently fetch clean multiplicative-adjusted klines for stocks in meta_df(code, name, industry).
    Automatically uses fast Sohu multi-stock batch fallback when short-window large batch or Eastmoney push2his is in cooldown!
    """
    min_codes_req = max(1, int(len(meta_df) * 0.5))

    def _sohu_has_sufficient_coverage(df: pd.DataFrame) -> bool:
        if df is None or df.empty or "code" not in df.columns:
            return False
        if df["code"].nunique() < min_codes_req:
            return False
        if required_dates:
            for req_d in required_dates:
                if int(df.loc[df["trade_date"] == req_d, "code"].nunique()) < min_codes_req:
                    return False
        return True

    # Fast-path Sohu multi-stock batch (35x fewer HTTP calls, ~30s for 3,193 stocks vs 22m on EM/Tencent fallback!):
    # 1) Prefer Sohu directly for large (>50) short-window (<=90d) incremental catchup batches;
    # 2) Or whenever EM push2his is already in cooldown / fails probe.
    if len(meta_df) > 50:
        prefer_sohu = _is_em_kline_in_cooldown()
        if not prefer_sohu:
            try:
                b_dt = datetime.strptime(beg.replace("-", "")[:8], "%Y%m%d")
                e_dt = datetime.strptime(end.replace("-", "")[:8], "%Y%m%d")
                if 0 <= (e_dt - b_dt).days <= 90:
                    prefer_sohu = True
                    log.info(
                        "Large short-window batch (%d stocks, %s..%s): preferring Sohu multi-stock batch API",
                        len(meta_df),
                        beg,
                        end,
                    )
            except Exception:
                pass
        if prefer_sohu:
            sohu_df = fetch_sohu_kline_batch(meta_df, beg=beg, end=end, batch_size=35)
            if _sohu_has_sufficient_coverage(sohu_df):
                return sohu_df
            log.warning(
                "Sohu batch returned insufficient coverage (%d/%d stocks, required_dates=%s); falling back to EM/Tencent worker pool",
                sohu_df["code"].nunique() if not sohu_df.empty else 0,
                len(meta_df),
                required_dates,
            )
        if not _is_em_kline_in_cooldown():
            try:
                probe_c = normalize_code(str(meta_df["code"].iloc[0]))
                with build_session() as ps:
                    r_p = request_with_retry(
                        ps,
                        EM_KLINE_URL,
                        params={
                            "secid": em_secid(probe_c),
                            "fields1": "f1,f2,f3",
                            "fields2": "f51,f52,f53",
                            "klt": 101,
                            "fqt": 0,
                            "beg": beg.replace("-", ""),
                            "end": end.replace("-", ""),
                        },
                        timeout=6,
                        max_retries=1,
                    )
                    if (r_p.json().get("data") or {}).get("klines"):
                        _record_em_kline_success()
                    else:
                        for _ in range(3):
                            _record_em_kline_failure()
            except Exception as exc:
                log.warning("EM push2his batch probe failed (%s); switching batch backfill to Sohu multi-stock API!", exc)
                for _ in range(3):
                    _record_em_kline_failure()
        if _is_em_kline_in_cooldown() and not prefer_sohu:
            sohu_df = fetch_sohu_kline_batch(meta_df, beg=beg, end=end, batch_size=35)
            if _sohu_has_sufficient_coverage(sohu_df):
                return sohu_df

    results: list[pd.DataFrame] = []
    failed = 0
    actions_idx = build_actions_index(load_cached_corporate_actions(refresh_if_missing=False))

    def _task(row_tuple):
        code, name, ind = row_tuple
        c = normalize_code(code)
        with build_session() as s:
            return fetch_stock_kline_dual(
                c,
                name=name,
                industry=ind,
                beg=beg,
                end=end,
                session=s,
                actions=actions_idx.get(c, []),
            )

    tasks = list(meta_df[["code", "name", "industry"]].itertuples(index=False, name=None))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_task, t): t[0] for t in tasks}
        done = 0
        for f in as_completed(futs):
            done += 1
            try:
                res = f.result()
                if res is not None and not res.empty:
                    results.append(res)
                else:
                    failed += 1
            except Exception:
                failed += 1
            if done % 500 == 0 or done == len(tasks):
                log.info("Kline backfill progress: %d/%d (ok=%d, failed=%d)", done, len(tasks), len(results), failed)

    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True)
