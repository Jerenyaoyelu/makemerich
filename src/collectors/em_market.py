from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from typing import Any

import numpy as np
import pandas as pd

from src.infra.calendar import detect_board, normalize_code
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger

log = get_logger("collectors.em_market")

EM_CLIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"
EM_FS = "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048"
EM_FIELDS = "f12,f14,f2,f3,f5,f6,f8,f15,f16,f17,f18,f20,f21,f100"


def _to_float(val: Any) -> float:
    if val is None or val == "-" or val == "":
        return float("nan")
    try:
        return float(val)
    except Exception:
        return float("nan")


def _fetch_page(pn: int, pz: int = 100) -> tuple[int, list[dict[str, Any]]]:
    s = build_session()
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
    resp = request_with_retry(s, EM_CLIST_URL, params=params, timeout=10)
    data = resp.json().get("data") or {}
    total = int(data.get("total") or 0)
    diff = data.get("diff") or []
    return total, diff


def fetch_full_market_snapshot(trade_date: str, workers: int = 6) -> pd.DataFrame:
    """Fetch full A-share EOD/live snapshot (~5,500 stocks) in ~5 seconds."""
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
    # Health gate: filter valid trading rows (non-suspended)
    valid_cnt = int(df["close_raw"].notna().sum())
    log.info("Fetched full market snapshot %s: total=%d, valid_price=%d", trade_date, len(df), valid_cnt)
    return df
