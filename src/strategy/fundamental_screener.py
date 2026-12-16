from __future__ import annotations

from datetime import datetime
import threading
import time
from typing import Any

import pandas as pd

from src.infra.calendar import detect_board, normalize_code
from src.infra.config import get_parquet_dir
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse
from src.strategy.market_screener import build_safe_industry_mask

log = get_logger("strategy.fundamental_screener")

# Strong cyclical / financial sectors whose single-quarter boom + low PE is a classic long-term value trap!
CYCLICAL_INDUSTRIES = {
    "工业金属", "贵金属", "小金属", "能源金属", "煤炭开采", "石油石化", "油服工程",
    "证券Ⅱ", "多元金融", "银行Ⅱ", "保险Ⅱ", "航运港口", "养殖业", "水泥", "钢铁",
    "普钢", "特钢Ⅱ", "化学原料", "农化制品", "房地产开发", "综合Ⅱ",
}

_CACHE_LOCK = threading.Lock()
_REPORT_CACHE: dict[str, tuple[float, str, pd.DataFrame]] = {}  # key -> (ts, report_date, df)
_CACHE_TTL_SEC = 3600.0


def _candidate_report_dates(now: datetime | None = None) -> list[str]:
    """Generate recent A-share quarterly report dates in descending chronological order."""
    now = now or datetime.now()
    y = now.year
    cands = [
        f"{y}-12-31",
        f"{y}-09-30",
        f"{y}-06-30",
        f"{y}-03-31",
        f"{y - 1}-12-31",
        f"{y - 1}-09-30",
        f"{y - 1}-06-30",
    ]
    today_s = now.strftime("%Y-%m-%d")
    return [d for d in cands if d <= today_s]


def _fetch_latest_full_market_financials() -> tuple[str, pd.DataFrame]:
    """Fetch full-market A-share financial summary from Eastmoney datacenter (cached 1h)."""
    now_ts = time.time()
    with _CACHE_LOCK:
        hit = _REPORT_CACHE.get("latest")
        if hit and (now_ts - hit[0]) < _CACHE_TTL_SEC and not hit[2].empty:
            return hit[1], hit[2]

    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    cols = "SECURITY_CODE,SECURITY_NAME_ABBR,REPORTDATE,BASIC_EPS,TOTAL_OPERATE_INCOME,YSTZ,PARENT_NETPROFIT,SJLTZ,WEIGHTAVG_ROE,XSMLL,BPS"

    with build_session() as s:
        chosen_date = ""
        first_pages = 0
        first_rows: list[dict[str, Any]] = []
        # Find the latest report date with broad disclosure (>= 200 qualified growth stocks)
        for rd in _candidate_report_dates():
            flt = f"(REPORTDATE='{rd}')(WEIGHTAVG_ROE>=6)(YSTZ>0)(SJLTZ>0)"
            try:
                r = request_with_retry(
                    s,
                    url,
                    params={
                        "reportName": "RPT_LICO_FN_CPD",
                        "columns": cols,
                        "filter": flt,
                        "pageNumber": 1,
                        "pageSize": 500,
                        "sortColumns": "WEIGHTAVG_ROE",
                        "sortTypes": "-1",
                    },
                    max_retries=2,
                    timeout=10,
                ).json()
                res = r.get("result") or {}
                cnt = int(res.get("count") or 0)
                if cnt >= 200:
                    chosen_date = rd
                    first_pages = min(int(res.get("pages") or 1), 6)
                    first_rows = list(res.get("data") or [])
                    break
            except Exception as exc:
                log.warning("Probe report_date=%s failed: %s", rd, exc)

        if not chosen_date or not first_rows:
            return "", pd.DataFrame()

        all_rows = list(first_rows)
        flt = f"(REPORTDATE='{chosen_date}')(WEIGHTAVG_ROE>=6)(YSTZ>0)(SJLTZ>0)"
        for pg in range(2, first_pages + 1):
            try:
                r = request_with_retry(
                    s,
                    url,
                    params={
                        "reportName": "RPT_LICO_FN_CPD",
                        "columns": cols,
                        "filter": flt,
                        "pageNumber": pg,
                        "pageSize": 500,
                        "sortColumns": "WEIGHTAVG_ROE",
                        "sortTypes": "-1",
                    },
                    max_retries=2,
                    timeout=10,
                ).json()
                all_rows.extend((r.get("result") or {}).get("data") or [])
            except Exception as exc:
                log.warning("Fetch page %d of %s failed: %s", pg, chosen_date, exc)

    recs = []
    # Annualization multiplier for EPS/ROE depending on quarter (Q1=4, H1=2, Q3=4/3, FY=1)
    q_mult = {"03-31": 4.0, "06-30": 2.0, "09-30": 4.0 / 3.0, "12-31": 1.0}.get(chosen_date[5:], 1.0)
    for row in all_rows:
        code = normalize_code(str(row.get("SECURITY_CODE") or ""))
        if len(code) != 6:
            continue
        name = str(row.get("SECURITY_NAME_ABBR") or "").strip()
        if "ST" in name.upper() or "退" in name:
            continue
        board = detect_board(code)
        roe = float(row.get("WEIGHTAVG_ROE") or 0.0)
        rev_yoy = float(row.get("YSTZ") or 0.0)
        prof_yoy = float(row.get("SJLTZ") or 0.0)
        eps = float(row.get("BASIC_EPS") or 0.0)
        bps = float(row.get("BPS") or 0.0)
        gm = float(row.get("XSMLL") or 0.0) if row.get("XSMLL") is not None else float("nan")
        rev_yi = float(row.get("TOTAL_OPERATE_INCOME") or 0.0) / 1e8
        prof_yi = float(row.get("PARENT_NETPROFIT") or 0.0) / 1e8
        recs.append(
            {
                "code": code,
                "name": name,
                "board": board,
                "report_date": chosen_date,
                "roe_raw": roe,
                "roe_ann": round(roe * q_mult, 2),
                "rev_yoy": round(rev_yoy, 2),
                "profit_yoy": round(prof_yoy, 2),
                "eps_ann": round(eps * q_mult, 4),
                "bps": round(bps, 3),
                "gross_margin": round(gm, 2) if pd.notna(gm) else None,
                "revenue_yi": round(rev_yi, 2),
                "net_profit_yi": round(prof_yi, 2),
            }
        )
    df = pd.DataFrame(recs).drop_duplicates(subset=["code"]).reset_index(drop=True)
    with _CACHE_LOCK:
        _REPORT_CACHE["latest"] = (now_ts, chosen_date, df)
    log.info("Loaded full-market financials (%s): %d growth stocks", chosen_date, len(df))
    return chosen_date, df


def screen_full_market_long_term(
    min_roe_ann: float = 12.0,
    min_rev_yoy: float = 10.0,
    min_profit_yoy: float = 15.0,
    max_pe: float = 35.0,
    min_mktcap_yi: float = 50.0,
    max_mktcap_yi: float = 1000.0,
    industry_keyword: str = "",
    max_one_lot_yuan: float = 0.0,
    main_board_only: bool = True,
    strict_risk_filter: bool = True,
    exclude_cyclical: bool = True,
    min_gross_margin: float = 15.0,
    limit: int = 10,
) -> dict[str, Any]:
    """True full-market A-share fundamental screener (P0-3 hardened: excludes cyclical traps & low-margin distributors,
    enforces real dynamic PE, negative OCF / high-debt / 4Q continuity red-flag filtering).
    """
    report_date, fin_df = _fetch_latest_full_market_financials()
    if fin_df.empty:
        return {"report_date": "", "total_scanned": 0, "matched": 0, "items": [], "error": "拉取全市场财报数据失败"}

    df = fin_df.copy()
    if main_board_only:
        df = df[df["board"].isin(["sh_main", "sz_main"])]
    total_scanned = len(df)

    # Join latest market snapshot (price, mktcap, industry)
    snap_path = get_parquet_dir("daily_bars").parent / "latest_snapshot.parquet"
    if snap_path.exists():
        snap = pd.read_parquet(
            snap_path,
            columns=["code", "close_raw", "pct", "mktcap_total_yi", "mktcap_float_yi", "industry"],
        )
        snap["code"] = snap["code"].astype(str).map(normalize_code)
        df = df.merge(snap, on="code", how="inner")
    else:
        return {"report_date": report_date, "total_scanned": total_scanned, "matched": 0, "items": [], "error": "本地缺少 latest_snapshot.parquet"}

    df["close_raw"] = pd.to_numeric(df["close_raw"], errors="coerce")
    df["mktcap_total_yi"] = pd.to_numeric(df["mktcap_total_yi"], errors="coerce")
    df = df[df["close_raw"] > 0].copy()

    # Preliminary annualized PE & PB (will be replaced by REAL dynamic PE for top candidates!)
    df["pe_est"] = df.apply(lambda r: round(r["close_raw"] / r["eps_ann"], 1) if r["eps_ann"] > 0 else 999.0, axis=1)
    df["pb_est"] = df.apply(lambda r: round(r["close_raw"] / r["bps"], 2) if r["bps"] > 0 else 99.0, axis=1)
    df["one_lot_yuan"] = (df["close_raw"] * 100.0).round(0)
    df["is_cyclical"] = df["industry"].astype(str).isin(CYCLICAL_INDUSTRIES)

    # Apply hard filters (including anti-fake-growth & gross margin floor >=15% to block low-margin distributors!)
    mask = (
        (df["roe_ann"] >= float(min_roe_ann))
        & (df["rev_yoy"] >= float(min_rev_yoy))
        & (df["profit_yoy"] >= float(min_profit_yoy))
        & (df["pe_est"] > 0)
        & (df["pe_est"] <= float(max_pe) * 1.15)  # allow slight buffer before replacing with real dynamic PE
        & (df["mktcap_total_yi"] >= float(min_mktcap_yi))
        & (df["mktcap_total_yi"] <= float(max_mktcap_yi))
        & (df["revenue_yi"] >= 5.0)
        & (df["net_profit_yi"] >= 0.8)
    )
    if exclude_cyclical and not (industry_keyword and industry_keyword.strip()):
        mask &= ~df["is_cyclical"]
    if min_gross_margin and float(min_gross_margin) > 0:
        # Require gross margin >= min_gross_margin (if not cyclical financial)
        gm_s = pd.to_numeric(df["gross_margin"], errors="coerce")
        mask &= gm_s.notna() & (gm_s >= float(min_gross_margin))
    if industry_keyword and industry_keyword.strip():
        mask &= build_safe_industry_mask(df["industry"], industry_keyword)
    if max_one_lot_yuan and float(max_one_lot_yuan) > 0:
        mask &= df["one_lot_yuan"] <= float(max_one_lot_yuan)

    cand = df[mask].copy()
    matched_cnt = len(cand)
    if cand.empty:
        return {"report_date": report_date, "total_scanned": total_scanned, "matched": 0, "vetoed_by_risk": 0, "items": []}

    # Balanced compounder quality score (caps profit spike at +120% & penalizes >200% one-off jumps; does NOT over-reward ultra-low PE cyclical traps!)
    def _score_row(r: pd.Series) -> float:
        s_roe = min(28.0, float(r["roe_ann"])) * 1.4
        s_rev = min(50.0, float(r["rev_yoy"])) * 0.55
        py = float(r["profit_yoy"])
        s_prof = min(100.0, py) * 0.25 - (12.0 if py > 200.0 else 0.0)
        pe_v = float(r["pe_est"])
        # Sweet spot PE 12~25 for steady compounders rather than linear reward for PE=5 cyclical peaks
        s_pe = 18.0 - abs(pe_v - 18.0) * 0.65
        gm = float(r["gross_margin"]) if pd.notna(r.get("gross_margin")) else 20.0
        s_gm = min(55.0, max(0.0, gm)) * 0.35
        return round(s_roe + s_rev + s_prof + s_pe + s_gm, 2)

    cand["score"] = cand.apply(_score_row, axis=1)
    # Inspect a wider pool (up to 24 stocks) so strict 4-pillar risk & real-PE filtering leaves plenty of clean compounders!
    pool_size = max(1, min(20, int(limit)))
    top_cand = cand.sort_values("score", ascending=False).head(min(len(cand), max(pool_size * 3, 18)))

    # Concurrent 4-pillar deep risk screening + REAL dynamic PE lookup (fixes 16%-21% linear-annualized PE underestimate!)
    from concurrent.futures import ThreadPoolExecutor
    from src.collectors.em_fundamentals import fetch_stock_fundamentals, fetch_stock_risk_profile

    top_codes = [str(c) for c in top_cand["code"].tolist()]
    risk_map: dict[str, dict[str, Any]] = {}
    val_map: dict[str, dict[str, Any]] = {}
    if top_codes:
        def _enrich_one(code_k: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
            rk = fetch_stock_risk_profile(code_k)
            fd = fetch_stock_fundamentals(code_k)
            return code_k, rk, (fd.get("valuation") or {})

        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_enrich_one, c) for c in top_codes]
            for fut in futs:
                try:
                    ck, rk, vl = fut.result(timeout=12)
                    risk_map[ck] = rk
                    val_map[ck] = vl
                except Exception:
                    pass

    wh = DuckDBWarehouse()
    items: list[dict[str, Any]] = []
    vetoed_by_risk = 0
    for _, r in top_cand.iterrows():
        c = str(r["code"])
        rk = risk_map.get(c) or {}
        vl = val_map.get(c) or {}
        rflags = list(rk.get("risk_flags") or [])
        est_ctrl_plg = rk.get("est_ctrl_pledge_pct")
        has_hard_red = any("🚨" in f for f in rflags) or (est_ctrl_plg is not None and float(est_ctrl_plg) >= 50.0)
        real_pe = vl.get("pe_dyn") if (vl.get("pe_dyn") is not None and float(vl["pe_dyn"]) > 0) else float(r["pe_est"])
        if real_pe > float(max_pe):
            continue
        if strict_risk_filter:
            if has_hard_red:
                vetoed_by_risk += 1
                continue
            if rk.get("rev_4q_all_positive") is False:
                vetoed_by_risk += 1
                continue

        ma60 = None
        dist_ma60 = None
        gain60 = None
        price_pct_3y = None
        if wh.has_table("daily_bars"):
            b = wh.query(
                "SELECT close_raw, adj_factor FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 750",
                [c],
            )
            if not b.empty:
                af_s = pd.to_numeric(b["adj_factor"], errors="coerce")
                af_s = af_s.where(af_s > 0, 1.0).fillna(1.0)
                cl_s = pd.to_numeric(b["close_raw"], errors="coerce")
                cur_af = float(af_s.iloc[0])
                adj_all = (cl_s * af_s).dropna()
                if len(adj_all) >= 60:
                    cur_adj = float(adj_all.iloc[0])
                    price_pct_3y = round(float((adj_all <= cur_adj).mean() * 100.0), 0)
                if len(b) >= 60 and cl_s.head(60).notna().all():
                    ma60_val = float((cl_s.head(60) * af_s.head(60)).mean() / cur_af)
                    if pd.notna(ma60_val) and ma60_val > 0:
                        ma60 = ma60_val
                        dist_ma60 = round(((float(r["close_raw"]) / ma60) - 1.0) * 100.0, 1)
                    c60 = float(cl_s.iloc[59]) * float(af_s.iloc[59])
                    c0 = float(cl_s.iloc[0]) * cur_af
                    if pd.notna(c60) and pd.notna(c0) and c60 > 0:
                        gain60 = round(((c0 / c60) - 1.0) * 100.0, 1)
        gm_val = r.get("gross_margin")
        clean_gm = round(float(gm_val), 2) if (gm_val is not None and pd.notna(gm_val)) else None
        items.append(
            {
                "code": c,
                "name": str(r["name"]),
                "industry": str(r.get("industry") or "UNKNOWN"),
                "is_cyclical": bool(r.get("is_cyclical")),
                "price": round(float(r["close_raw"]), 2),
                "one_lot_yuan": int(r["one_lot_yuan"]),
                "mktcap_yi": round(float(r["mktcap_total_yi"]), 1),
                "pe_est": round(float(real_pe), 1),
                "pb_est": round(float(vl["pb"]), 2) if (vl.get("pb") is not None and float(vl["pb"]) > 0) else float(r["pb_est"]),
                "roe_raw": float(r["roe_raw"]),
                "roe_ann": float(r["roe_ann"]),
                "rev_yoy": float(r["rev_yoy"]),
                "profit_yoy": float(r["profit_yoy"]),
                "gross_margin": clean_gm,
                "revenue_yi": float(r["revenue_yi"]),
                "net_profit_yi": float(r["net_profit_yi"]),
                "ma60": round(ma60, 2) if (ma60 is not None and pd.notna(ma60) and ma60 > 0) else None,
                "dist_ma60_pct": dist_ma60,
                "gain60_pct": gain60,
                "price_pct_3y": price_pct_3y,
                "koufei_profit_yi": rk.get("koufei_profit_yi"),
                "koufei_yoy_pct": rk.get("koufei_yoy_pct"),
                "debt_ratio_pct": rk.get("debt_ratio_pct"),
                "goodwill_equity_pct": rk.get("goodwill_equity_pct"),
                "cash_to_profit_ratio": rk.get("cash_to_profit_ratio"),
                "pledge_ratio_pct": rk.get("pledge_ratio_pct"),
                "est_ctrl_pledge_pct": rk.get("est_ctrl_pledge_pct"),
                "upcoming_unlocks": rk.get("upcoming_unlocks") or [],
                "rev_4q_all_positive": rk.get("rev_4q_all_positive"),
                "holder_ratio_pct": rk.get("holder_ratio_pct"),
                "risk_flags": rflags,
                "score": float(r["score"]),
            }
        )
        if len(items) >= pool_size:
            break

    return {
        "report_date": report_date,
        "total_scanned": total_scanned,
        "matched": matched_cnt,
        "vetoed_by_risk": vetoed_by_risk,
        "exclude_cyclical": bool(exclude_cyclical),
        "items": items,
    }
