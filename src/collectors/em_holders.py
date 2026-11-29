from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from typing import Any

import pandas as pd

from src.infra.calendar import normalize_code, statutory_holder_effective_date
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger

log = get_logger("collectors.em_holders")

EM_DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
HOLDER_COLS = (
    "SECURITY_CODE,END_DATE,NOTICE_DATE,UPDATE_DATE,HOLDER_NAME,"
    "HOLDER_TYPE,HOLDER_NEWTYPE,FREE_HOLDNUM_RATIO,HOLDER_RANK,IS_SJKZR,IS_HOLDORG"
)

INST_KEYWORDS = (
    "证券投资基金", "ETF", "指数", "社保", "全国社会保障", "保险", "人寿",
    "养老", "信托", "证券公司", "证券股份", "QFII", "瑞士联合", "摩根",
    "高盛", "美林", "巴克莱", "公募", "资产管理计划", "理财", "汇金", "证金",
)
LOCK_KEYWORDS = (
    "集团", "控股", "投资", "科技", "国资", "国有", "发展", "实业",
    "管理", "有限", "合伙", "中心", "公司", "企业", "回购专用证券账户",
)


def classify_holder(name: str, holder_type: str = "", is_sjkzr: Any = None) -> str:
    """Classify a Top-10 freeholder into 4 economic buckets:
    - inst_active: mutual funds, ETFs, northbound (香港中央结算), insurance, QFII, brokers
    - strategic_locked: controller / SOE / corporate / buyback account (deducted for real free float)
    - private_fund: private securities funds
    - retail_big: individual investors
    """
    n = str(name or "").strip()
    ht = str(holder_type or "").strip()
    if "香港中央结算" in n:
        return "inst_active"
    if "回购专用" in n:
        return "strategic_locked"
    if str(is_sjkzr).strip() in ("1", "True", "true", "是"):
        return "strategic_locked"
    if "私募" in n or "私募" in ht:
        return "private_fund"
    if any(k in n for k in INST_KEYWORDS) or any(k in ht for k in ("基金", "社保", "QFII", "保险", "券商", "信托")):
        return "inst_active"
    if any(k in n for k in LOCK_KEYWORDS) or "一般法人" in ht or "国有" in ht:
        return "strategic_locked"
    if len(n) <= 4 or "自然人" in ht or "个人" in ht:
        return "retail_big"
    return "strategic_locked"


def _fetch_holder_page(end_date: str, page: int, page_size: int = 500) -> tuple[int, list[dict[str, Any]]]:
    s = build_session()
    params = {
        "reportName": "RPT_F10_EH_FREEHOLDERS",
        "columns": HOLDER_COLS,
        "pageNumber": page,
        "pageSize": page_size,
        "sortColumns": "SECURITY_CODE,HOLDER_RANK",
        "sortTypes": "1,1",
        "filter": f"(END_DATE='{end_date}')",
    }
    resp = request_with_retry(s, EM_DATACENTER_URL, params=params, timeout=15)
    j = resp.json()
    if not j.get("success") or not j.get("result"):
        return 0, []
    res = j["result"]
    return int(res.get("pages") or 0), res.get("data") or []


def fetch_quarter_holders_pit(end_date: str, workers: int = 8) -> pd.DataFrame:
    """Fetch ALL Top-10 freeholders for a single report quarter (e.g. '2025-09-30'),
    and aggregate to 1 PIT row per (code, end_date) with strict disclosure-date alignment."""
    total_pages, rows = _fetch_holder_page(end_date, 1, page_size=500)
    if total_pages == 0 or not rows:
        log.warning("No freeholders returned for quarter %s", end_date)
        return pd.DataFrame()

    all_rows = list(rows)
    if total_pages > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_holder_page, end_date, p, 500) for p in range(2, total_pages + 1)]
            for f in as_completed(futs):
                try:
                    _, r = f.result()
                    all_rows.extend(r)
                except Exception as exc:
                    log.warning("Holder page failed for %s: %s", end_date, exc)

    raw = pd.DataFrame(all_rows)
    if raw.empty:
        return pd.DataFrame()

    raw["code"] = raw["SECURITY_CODE"].map(normalize_code)
    raw["ratio"] = pd.to_numeric(raw["FREE_HOLDNUM_RATIO"], errors="coerce").fillna(0.0)
    raw["rank"] = pd.to_numeric(raw.get("HOLDER_RANK"), errors="coerce").fillna(99).astype(int)
    raw["cat"] = [
        classify_holder(n, ht, sj)
        for n, ht, sj in zip(
            raw["HOLDER_NAME"],
            raw.get("HOLDER_TYPE", ""),
            raw.get("IS_SJKZR", ""),
        )
    ]

    # Strict PIT effective_date: prefer NOTICE_DATE, then UPDATE_DATE, else statutory deadline
    notice_s = raw.get("NOTICE_DATE")
    update_s = raw.get("UPDATE_DATE")
    eff_dates = []
    for i in range(len(raw)):
        nd = notice_s.iloc[i] if notice_s is not None else None
        ud = update_s.iloc[i] if update_s is not None else None
        chosen = nd if (pd.notna(nd) and str(nd).strip() != "") else ud
        eff_dates.append(statutory_holder_effective_date(end_date, chosen))
    raw["effective_date"] = eff_dates

    # Aggregate to 1 row per (code, end_date)
    piv = raw.pivot_table(index="code", columns="cat", values="ratio", aggfunc="sum", fill_value=0.0)
    for col in ("strategic_locked", "inst_active", "private_fund", "retail_big"):
        if col not in piv.columns:
            piv[col] = 0.0

    # Earliest/conservative effective_date per stock (take max across top10 rows to be strictly conservative)
    meta = raw.sort_values("rank").groupby("code").agg(
        effective_date=("effective_date", "max"),
        top1_pct=("ratio", "first"),
        top1_holder=("HOLDER_NAME", "first"),
        top10_sum_pct=("ratio", "sum"),
    )

    out = piv[["strategic_locked", "inst_active", "private_fund", "retail_big"]].join(meta).reset_index()
    out = out.rename(
        columns={
            "strategic_locked": "free_float_locked_pct",
            "inst_active": "inst_ratio_pct",
            "private_fund": "private_fund_pct",
            "retail_big": "retail_big_pct",
        }
    )
    out["end_date"] = end_date
    out["free_float_locked_pct"] = out["free_float_locked_pct"].clip(0.0, 95.0)
    cols = [
        "code", "end_date", "effective_date",
        "free_float_locked_pct", "inst_ratio_pct", "private_fund_pct", "retail_big_pct",
        "top1_pct", "top1_holder", "top10_sum_pct",
    ]
    log.info("Aggregated PIT holders %s: %d stocks (from %d rows)", end_date, len(out), len(raw))
    return out[cols].sort_values("code").reset_index(drop=True)
