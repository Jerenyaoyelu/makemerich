from __future__ import annotations

import pandas as pd

from src.infra.calendar import normalize_code
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger

log = get_logger("collectors.em_lhb")

EM_DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def fetch_lhb_day(trade_date: str) -> pd.DataFrame:
    """Fetch Dragon-Tiger List (龙虎榜) summary for a specific trade_date (YYYY-MM-DD)."""
    s = build_session()
    params = {
        "reportName": "RPT_DAILYBILLBOARD_DETAILSNEW",
        "columns": (
            "TRADE_DATE,SECURITY_CODE,SECURITY_NAME_ABBR,CLOSE_PRICE,CHANGE_RATE,"
            "TURNOVERRATE,BILLBOARD_NET_AMT,BILLBOARD_BUY_AMT,BILLBOARD_SELL_AMT,"
            "BILLBOARD_DEAL_AMT,DEAL_AMOUNT_RATIO,EXPLAIN"
        ),
        "pageNumber": 1,
        "pageSize": 500,
        "filter": f"(TRADE_DATE='{trade_date}')",
    }
    resp = request_with_retry(s, EM_DATACENTER_URL, params=params, timeout=12)
    j = resp.json()
    if not j.get("success") or not j.get("result"):
        return pd.DataFrame()
    rows = j["result"].get("data") or []
    if not rows:
        return pd.DataFrame()
    out = []
    for r in rows:
        out.append(
            {
                "trade_date": trade_date,
                "code": normalize_code(r.get("SECURITY_CODE", "")),
                "name": str(r.get("SECURITY_NAME_ABBR") or "").strip(),
                "net_buy_yi": float(r.get("BILLBOARD_NET_AMT") or 0.0) / 1e8,
                "buy_yi": float(r.get("BILLBOARD_BUY_AMT") or 0.0) / 1e8,
                "sell_yi": float(r.get("BILLBOARD_SELL_AMT") or 0.0) / 1e8,
                "deal_ratio": float(r.get("DEAL_AMOUNT_RATIO") or 0.0),
                "explain": str(r.get("EXPLAIN") or "").strip(),
            }
        )
    df = pd.DataFrame(out).drop_duplicates(subset=["code"]).reset_index(drop=True)
    log.info("Fetched LHB %s: %d stocks", trade_date, len(df))
    return df
