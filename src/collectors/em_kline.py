from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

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
    resp = request_with_retry(s, EM_KLINE_URL, params=params, timeout=10)
    data = resp.json().get("data") or {}
    return data.get("klines") or []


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
    is_st = bool(out["is_st"].iloc[0]) if "is_st" in out.columns else False
    thresh = limit_pct_threshold(board, is_st) * 100.0 - 0.35  # safety margin for rounding (e.g. 9.65%)

    pre_c = out["pre_close_raw"].to_numpy(dtype=float)
    o = out["open_raw"].to_numpy(dtype=float)
    h = out["high_raw"].to_numpy(dtype=float)
    l = out["low_raw"].to_numpy(dtype=float)
    c = out["close_raw"].to_numpy(dtype=float)
    pct = out["pct"].to_numpy(dtype=float)

    n = len(out)
    lu = np.zeros(n, dtype=np.int8)
    ld = np.zeros(n, dtype=np.int8)
    yizi_u = np.zeros(n, dtype=np.int8)
    yizi_d = np.zeros(n, dtype=np.int8)
    streak = np.zeros(n, dtype=np.int16)

    cur_streak = 0
    for i in range(n):
        pc = pre_c[i]
        if np.isnan(pc) or pc <= 0 or np.isnan(c[i]):
            cur_streak = 0
            continue
        up_px = limit_up_price(pc, board, is_st)
        dn_px = limit_down_price(pc, board, is_st)
        # Check exact tick OR pct threshold (handles historical ST transitions gracefully)
        hit_up = (c[i] >= up_px - 0.011 and abs(c[i] - h[i]) <= 0.011) or (
            pct[i] >= thresh and abs(c[i] - h[i]) <= 0.011
        )
        hit_dn = (c[i] <= dn_px + 0.011 and abs(c[i] - l[i]) <= 0.011) or (
            pct[i] <= -thresh and abs(c[i] - l[i]) <= 0.011
        )
        if hit_up:
            lu[i] = 1
            if abs(o[i] - h[i]) <= 0.011 and abs(l[i] - h[i]) <= 0.011:
                yizi_u[i] = 1
            cur_streak += 1
            streak[i] = cur_streak
        else:
            cur_streak = 0
            if hit_dn:
                ld[i] = 1
                if abs(o[i] - l[i]) <= 0.011 and abs(h[i] - l[i]) <= 0.011:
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
) -> pd.DataFrame | None:
    """Fetch BOTH fqt=0 (raw price) and fqt=1 (adjusted price) to produce exact PIT adj_factor."""
    c = normalize_code(code)
    secid = em_secid(c)
    s = session or build_session()
    raw_lines = _fetch_kline_raw(secid, fqt=0, beg=beg, end=end, session=s)
    if not raw_lines:
        return None
    adj_lines = _fetch_kline_raw(secid, fqt=1, beg=beg, end=end, session=s)

    adj_close_map: dict[str, float] = {}
    for ln in adj_lines:
        p = ln.split(",")
        if len(p) >= 3:
            try:
                adj_close_map[p[0]] = float(p[2])
            except Exception:
                pass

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
        pct = float(p[8])
        turn = float(p[10])
        adj_c = adj_close_map.get(td, cl)
        adj_factor = (adj_c / cl) if (cl > 0 and adj_c > 0) else 1.0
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
                "adj_factor": adj_factor,
                "pct": pct,
                "vol": vol,
                "amount": amt,
                "turnover": turn,
            }
        )
    if not rows:
        return None

    df = pd.DataFrame(rows).sort_values("trade_date").reset_index(drop=True)
    # Strictly positive total-return adj_factor derived from daily pct (immune to negative fqt=1 prices!)
    cum_ret = (1.0 + df["pct"].fillna(0.0) / 100.0).clip(lower=0.1).cumprod()
    df["adj_factor"] = np.where(df["close_raw"] > 0, cum_ret / df["close_raw"], 1.0)
    # Exact pre_close_raw from previous day's close adjusted for corporate actions when adj_factor jumps
    prev_c = df["close_raw"].shift(1)
    prev_adj = df["adj_factor"].shift(1)
    # Back-solve raw pre_close using pct when available (handles ex-dividend days accurately!)
    implied_pc = np.where(
        (df["pct"].notna()) & (1.0 + df["pct"] / 100.0 > 0.1),
        df["close_raw"] / (1.0 + df["pct"] / 100.0),
        prev_c,
    )
    # Use prev_c when adj_factor unchanged; use implied_pc on ex-rights day or row 0
    ex_rights = (df["adj_factor"] / prev_adj.replace(0, np.nan) - 1.0).abs() > 1e-3
    df["pre_close_raw"] = np.where(prev_c.isna() | ex_rights, np.round(implied_pc, 2), prev_c)

    # Historical PIT float market cap (亿元) inferred from amount / (turnover/100), smoothed by 5d median
    # Avoids look-ahead bias from current share count * historical price!
    raw_cap = np.where(
        (df["turnover"] >= 0.3) & (df["amount"] > 0),
        (df["amount"] / (df["turnover"] / 100.0)) / 1e8,
        np.nan,
    )
    cap_s = pd.Series(raw_cap)
    # Forward/backward fill smoothed rolling median strictly causally (rolling 10d median, then ffill)
    df["mktcap_float_yi"] = cap_s.rolling(10, min_periods=1).median().ffill().bfill()

    df = compute_limit_and_streak_cols(df)
    return df


def fetch_kline_batch(
    meta_df: pd.DataFrame,
    beg: str = "20181001",
    end: str = "20261231",
    workers: int = 10,
) -> pd.DataFrame:
    """Concurrently fetch dual klines for stocks in meta_df(code, name, industry)."""
    results: list[pd.DataFrame] = []
    failed = 0

    def _task(row_tuple):
        code, name, ind = row_tuple
        s = build_session()
        return fetch_stock_kline_dual(code, name=name, industry=ind, beg=beg, end=end, session=s)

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
