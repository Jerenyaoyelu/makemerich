from __future__ import annotations

import datetime as dt
import math
from typing import Any

import pandas as pd

from src.infra.calendar import detect_board, normalize_code
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger

log = get_logger("collectors.ths_pool")

THS_POOL_URL = "https://data.10jqka.com.cn/dataapi/limit_up/limit_up_pool"
THS_FIELDS = "199112,10,9001,330323,330324,330325,9002,330329,133971,133970,1968584,3475914,9003,9004"
EM_ZT_FALLBACK_URL = "https://push2ex.eastmoney.com/getTopicZTPool"


def _unix_to_hhmmss(ts: Any) -> str:
    try:
        v = int(float(ts))
        if v <= 0:
            return ""
        # THS returns Beijing unix seconds
        return dt.datetime.fromtimestamp(v).strftime("%H:%M:%S")
    except Exception:
        return ""


def fetch_ths_limit_up_pool(trade_date: str) -> pd.DataFrame:
    """Fetch THS limit-up pool for a given YYYY-MM-DD (valid for recent ~12 months)."""
    ymd = trade_date.replace("-", "")
    s = build_session({"Referer": "https://data.10jqka.com.cn/datacenterph/limitup/limtupInfo.html"})
    all_info: list[dict[str, Any]] = []
    page = 1
    limit = 100
    while True:
        params = {
            "page": page,
            "limit": limit,
            "field": THS_FIELDS,
            "filter": "HS,GEM2STAR",
            "order_field": "330324",
            "order_type": "0",
            "date": ymd,
        }
        resp = request_with_retry(s, THS_POOL_URL, params=params, timeout=10)
        j = resp.json()
        if j.get("status_code") != 0:
            raise RuntimeError(f"THS limit_up_pool error for {trade_date}: {j.get('status_msg')}")
        data = j.get("data") or {}
        info = data.get("info") or []
        all_info.extend(info)
        pg = data.get("page") or {}
        total_raw = pg.get("total") or pg.get("count")
        total_cnt = int(total_raw) if total_raw else 0
        if not info or len(info) < limit or (total_cnt > 0 and len(all_info) >= total_cnt) or page >= 15:
            break
        page += 1

    rows = []
    for it in all_info:
        code = normalize_code(it.get("code", ""))
        if not code:
            continue
        rows.append(
            {
                "trade_date": trade_date,
                "code": code,
                "name": str(it.get("name") or "").strip(),
                "board": detect_board(code),
                "price": float(it.get("latest") or 0.0),
                "order_amount": float(it.get("order_amount") or 0.0),
                "order_volume": float(it.get("order_volume") or 0.0),
                "change_rate": float(it.get("change_rate") or 0.0),
                "high_days": str(it.get("high_days") or "首板").strip(),
                "first_time": _unix_to_hhmmss(it.get("first_limit_up_time")),
                "open_num": int(it.get("open_num") or 0),
                "limit_type": str(it.get("limit_up_type") or "").strip(),
                "raw_reason": str(it.get("reason_type") or "").strip(),
                "source": "ths",
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(subset=["code"]).reset_index(drop=True)
    log.info("Fetched THS limit_up_pool %s: %d stocks", trade_date, len(df))
    return df


def fetch_em_zt_fallback(trade_date: str) -> pd.DataFrame:
    """Hot-standby fallback for TODAY's limit-up pool via Eastmoney getTopicZTPool."""
    ymd = trade_date.replace("-", "")
    s = build_session()
    params = {
        "ut": "7eea3edcaed734bea9cbfc24409ed989",
        "dpt": "wz.ztzt",
        "Pageindex": 0,
        "pagesize": 500,
        "sort": "fbt:asc",
        "date": ymd,
    }
    resp = request_with_retry(s, EM_ZT_FALLBACK_URL, params=params, timeout=10)
    pool = (resp.json().get("data") or {}).get("pool") or []
    rows = []
    for it in pool:
        code = normalize_code(it.get("c", ""))
        fbt = str(it.get("fbt") or "").zfill(6)
        first_time = f"{fbt[:2]}:{fbt[2:4]}:{fbt[4:6]}" if len(fbt) == 6 else ""
        lbc = int(it.get("lbc") or 1)
        high_days = "首板" if lbc <= 1 else f"{lbc}天{lbc}板"
        rows.append(
            {
                "trade_date": trade_date,
                "code": code,
                "name": str(it.get("n") or "").strip(),
                "board": detect_board(code),
                "price": float(it.get("p") or 0.0) / 1000.0,
                "order_amount": float(it.get("fund") or 0.0),
                "order_volume": 0.0,
                "change_rate": float(it.get("zdp") or 0.0),
                "high_days": high_days,
                "first_time": first_time,
                "open_num": int(it.get("zbc") or 0),
                "limit_type": "一字板" if int(it.get("zbc") or 0) == 0 and first_time <= "09:25:59" else "换手板",
                "raw_reason": str(it.get("hybk") or "").strip(),
                "source": "em_fallback",
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(subset=["code"]).reset_index(drop=True)
    log.info("Fetched EM fallback limit_up_pool %s: %d stocks", trade_date, len(df))
    return df


def fetch_limit_up_pool_safe(trade_date: str) -> tuple[pd.DataFrame, bool]:
    """Try THS primary; fallback to EM hot-standby. Returns (df, degraded)."""
    try:
        df = fetch_ths_limit_up_pool(trade_date)
        if not df.empty:
            return df, False
    except Exception as exc:
        log.warning("THS limit_up_pool failed for %s (%s), switching to EM fallback", trade_date, exc)
    df_fb = fetch_em_zt_fallback(trade_date)
    return df_fb, True
