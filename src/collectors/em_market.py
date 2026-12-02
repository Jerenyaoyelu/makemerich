from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

from src.infra.calendar import detect_board, normalize_code
from src.infra.config import get_parquet_dir
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger

log = get_logger("collectors.em_market")

EM_CLIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"
EM_FS = "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048"
EM_FIELDS = "f12,f14,f2,f3,f5,f6,f8,f15,f16,f17,f18,f20,f21,f100"
TX_QUOTE_URL = "https://qt.gtimg.cn/q="

_EM_CB_LOCK = threading.Lock()
_EM_CLIST_COOLDOWN_UNTIL = 0.0
_EM_CLIST_FAIL_STREAK = 0
_EM_CLIST_BACKOFF_STEPS = (300.0, 900.0, 1800.0)


def _to_float(val: Any) -> float:
    if val is None or val == "-" or val == "":
        return float("nan")
    try:
        return float(val)
    except Exception:
        return float("nan")


def _tx_symbol(code: str) -> str:
    c = normalize_code(code)
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("0", "2", "3")):
        return f"sz{c}"
    return f"bj{c}"


def _load_universe_and_industry() -> tuple[list[str], dict[str, str]]:
    """Load cached A-share code universe & Shenwan industry mapping for Tencent full-market fallback."""
    snap_path = get_parquet_dir("daily_bars").parent / "latest_snapshot.parquet"
    codes: list[str] = []
    ind_map: dict[str, str] = {}
    if snap_path.exists():
        try:
            old = pd.read_parquet(snap_path, columns=["code", "industry"]).dropna(subset=["code"])
            old["code"] = old["code"].map(normalize_code)
            codes = old["code"].drop_duplicates().tolist()
            ind_map = dict(zip(old["code"], old["industry"].fillna("UNKNOWN").astype(str)))
        except Exception as exc:
            log.warning("Failed to load latest_snapshot universe: %s", exc)
    if len(codes) < 3000:
        try:
            from src.infra.storage import DuckDBWarehouse

            wh = DuckDBWarehouse()
            if wh.has_table("daily_bars"):
                df_u = wh.query(
                    """
                    SELECT code, arg_max(industry, trade_date) AS industry
                    FROM daily_bars
                    GROUP BY code
                    """
                )
                for c, ind in zip(df_u["code"], df_u["industry"]):
                    nc = normalize_code(c)
                    if nc not in ind_map:
                        codes.append(nc)
                        ind_map[nc] = str(ind or "UNKNOWN")
        except Exception as exc:
            log.warning("Failed to load daily_bars universe fallback: %s", exc)
    return list(dict.fromkeys(c for c in codes if len(c) == 6)), ind_map


def fetch_full_market_snapshot_tencent(trade_date: str, workers: int = 6) -> pd.DataFrame:
    """Fast (~1.5s) full-market snapshot via Tencent qt.gtimg.cn batches when Eastmoney push2 throttles."""
    codes, ind_map = _load_universe_and_industry()
    if not codes:
        raise RuntimeError("No local stock universe available for Tencent full-market fallback")

    chunk_size = 500
    chunks = [codes[i : i + chunk_size] for i in range(0, len(codes), chunk_size)]

    def _fetch_chunk(chunk: list[str]) -> list[dict[str, Any]]:
        syms = ",".join(_tx_symbol(c) for c in chunk)
        rows: list[dict[str, Any]] = []
        with build_session() as s:
            resp = request_with_retry(s, TX_QUOTE_URL + syms, timeout=8, max_retries=2, encoding="gbk")
        for ln in resp.text.strip().splitlines():
            if '="' not in ln:
                continue
            body = ln.split('="', 1)[1].rstrip('";')
            p = body.split("~")
            if len(p) < 46:
                continue
            code = normalize_code(p[2])
            if len(code) != 6:
                continue
            name = str(p[1] or "").strip()
            board = detect_board(code)
            is_st = int(("ST" in name.upper()) or ("退" in name))
            close_raw = _to_float(p[3])
            pre_close_raw = _to_float(p[4])
            open_raw = _to_float(p[5])
            pct = _to_float(p[32])
            high_raw = _to_float(p[33])
            low_raw = _to_float(p[34])
            vol = _to_float(p[36])  # 手
            amt_wan = _to_float(p[37])
            amount = amt_wan * 1e4 if pd.notna(amt_wan) else float("nan")
            turnover = _to_float(p[38])
            mktcap_float_yi = _to_float(p[44])
            mktcap_total_yi = _to_float(p[45])
            # Suspended / delisted zombie stocks report open=0 or vol=0 or amt=0 while keeping stale historical p[3]!
            is_dead_or_suspended = (
                pd.isna(close_raw)
                or close_raw <= 0
                or pd.isna(open_raw)
                or open_raw <= 0
                or pd.isna(vol)
                or vol <= 0
                or pd.isna(amt_wan)
                or amt_wan <= 0
            )
            if is_dead_or_suspended:
                close_raw = float("nan")
                open_raw = float("nan")
                high_raw = float("nan")
                low_raw = float("nan")
                amount = float("nan")
                pct = float("nan")
            rows.append(
                {
                    "trade_date": trade_date,
                    "code": code,
                    "name": name,
                    "board": board,
                    "is_st": is_st,
                    "open_raw": open_raw if (pd.notna(open_raw) and open_raw > 0) else close_raw,
                    "high_raw": high_raw if (pd.notna(high_raw) and high_raw > 0) else close_raw,
                    "low_raw": low_raw if (pd.notna(low_raw) and low_raw > 0) else close_raw,
                    "close_raw": close_raw,
                    "pre_close_raw": pre_close_raw,
                    "pct": pct,
                    "vol": vol,
                    "amount": amount,
                    "turnover": turnover,
                    "mktcap_total_yi": mktcap_total_yi,
                    "mktcap_float_yi": mktcap_float_yi,
                    "industry": ind_map.get(code, "UNKNOWN") or "UNKNOWN",
                }
            )
        return rows

    all_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_chunk, ch) for ch in chunks]
        for f in as_completed(futs):
            all_records.extend(f.result())

    df = pd.DataFrame(all_records).drop_duplicates(subset=["code"]).reset_index(drop=True)
    valid_cnt = int(df["close_raw"].notna().sum()) if not df.empty else 0
    log.info("Fetched full market snapshot via Tencent fallback %s: total=%d, valid_price=%d", trade_date, len(df), valid_cnt)
    return df


def _fetch_page(pn: int, pz: int = 100) -> tuple[int, list[dict[str, Any]]]:
    with build_session({"Referer": "https://quote.eastmoney.com/"}) as s:
        params = {
            "pn": pn,
            "pz": pz,
            "po": 1,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": "f12",
            "fs": EM_FS,
            "fields": EM_FIELDS,
        }
        resp = request_with_retry(s, EM_CLIST_URL, params=params, timeout=8, max_retries=2)
        data = resp.json().get("data") or {}
        total = int(data.get("total") or 0)
        diff = data.get("diff") or []
        return total, diff


def fetch_full_market_snapshot(trade_date: str, workers: int = 4) -> pd.DataFrame:
    """Fetch full A-share EOD/live snapshot (~5,500 stocks); auto-falls back to Tencent batch if Eastmoney drops.
    Uses a 180s circuit breaker after Eastmoney failures so intraday queries stay fast (~1.3s via Tencent).
    """
    global _EM_CLIST_COOLDOWN_UNTIL, _EM_CLIST_FAIL_STREAK
    now_ts = time.time()
    with _EM_CB_LOCK:
        in_cooldown = now_ts < _EM_CLIST_COOLDOWN_UNTIL
    if in_cooldown:
        return fetch_full_market_snapshot_tencent(trade_date, workers=6)

    try:
        pz = 100
        total, first_rows = _fetch_page(1, pz=pz)
        if total == 0 or not first_rows:
            raise RuntimeError("Eastmoney full market snapshot returned empty data")

        pages = math.ceil(total / pz)
        all_rows = list(first_rows)
        if pages > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_fetch_page, p, pz) for p in range(2, pages + 1)]
                for f in as_completed(futs):
                    _, rows = f.result()
                    all_rows.extend(rows)

        records = []
        for row in all_rows:
            code = normalize_code(row.get("f12", ""))
            if not code or len(code) != 6:
                continue
            name = str(row.get("f14") or "").strip()
            board = detect_board(code)
            is_st = int(("ST" in name.upper()) or ("退" in name))
            close_raw = _to_float(row.get("f2"))
            open_raw = _to_float(row.get("f17"))
            high_raw = _to_float(row.get("f15"))
            low_raw = _to_float(row.get("f16"))
            pre_close_raw = _to_float(row.get("f18"))
            pct = _to_float(row.get("f3"))
            vol = _to_float(row.get("f5"))  # 手
            amount = _to_float(row.get("f6"))  # 元
            turnover = _to_float(row.get("f8"))  # %
            mktcap_total_yi = _to_float(row.get("f20")) / 1e8
            mktcap_float_yi = _to_float(row.get("f21")) / 1e8
            industry = str(row.get("f100") or "").strip()
            if industry in ("-", ""):
                industry = "UNKNOWN"
            records.append(
                {
                    "trade_date": trade_date,
                    "code": code,
                    "name": name,
                    "board": board,
                    "is_st": is_st,
                    "open_raw": open_raw,
                    "high_raw": high_raw,
                    "low_raw": low_raw,
                    "close_raw": close_raw,
                    "pre_close_raw": pre_close_raw,
                    "pct": pct,
                    "vol": vol,
                    "amount": amount,
                    "turnover": turnover,
                    "mktcap_total_yi": mktcap_total_yi,
                    "mktcap_float_yi": mktcap_float_yi,
                    "industry": industry,
                }
            )

        df = pd.DataFrame(records).drop_duplicates(subset=["code"]).reset_index(drop=True)
        valid_cnt = int(df["close_raw"].notna().sum())
        with _EM_CB_LOCK:
            _EM_CLIST_FAIL_STREAK = 0
        log.info("Fetched full market snapshot %s: total=%d, valid_price=%d", trade_date, len(df), valid_cnt)
        return df
    except Exception as exc:
        with _EM_CB_LOCK:
            _EM_CLIST_FAIL_STREAK += 1
            cd_sec = _EM_CLIST_BACKOFF_STEPS[min(_EM_CLIST_FAIL_STREAK - 1, len(_EM_CLIST_BACKOFF_STEPS) - 1)]
            _EM_CLIST_COOLDOWN_UNTIL = time.time() + cd_sec
        log.warning(
            "Eastmoney full snapshot failed (%s); switching to Tencent batch fallback (%ds backoff, streak=%d)...",
            exc,
            int(cd_sec),
            _EM_CLIST_FAIL_STREAK,
        )
        return fetch_full_market_snapshot_tencent(trade_date, workers=6)
