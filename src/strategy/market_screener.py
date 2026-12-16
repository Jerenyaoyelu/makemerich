from __future__ import annotations

from datetime import datetime, timedelta
import re
from typing import Any

import numpy as np
import pandas as pd

from src.features.chip_distribution import compute_chip_distribution
from src.infra.calendar import normalize_code
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse

log = get_logger("strategy.market_screener")

# Shenwan Level-1 / common macro sector -> Level-2 industry keywords stored in warehouse
SW_SECTOR_ALIASES: dict[str, list[str]] = {
    "机械设备": ["专用设备", "通用设备", "工程机械", "自动化设备", "轨交设备", "机械"],
    "机械": ["专用设备", "通用设备", "工程机械", "自动化设备", "轨交设备", "机械"],
    "电力设备": ["电网设备", "光伏设备", "风电设备", "电池", "电机", "电源设备", "电力设备"],
    "新能源": ["光伏设备", "风电设备", "电池", "电网设备", "能源金属", "电源设备"],
    "电子": ["半导体", "元件", "消费电子", "光学光电子", "其他电子", "电子化学品", "电子"],
    "计算机": ["软件开发", "IT服务", "计算机设备", "计算机"],
    "通信": ["通信设备", "通信服务", "通信"],
    "医药": ["化学制药", "中药", "生物制品", "医疗器械", "医疗服务", "医药商业", "医药"],
    "医药生物": ["化学制药", "中药", "生物制品", "医疗器械", "医疗服务", "医药商业", "医药"],
    "汽车": ["乘用车", "商用车", "汽车零部件", "汽车服务", "摩托车", "汽车"],
    "军工": ["军工电子", "航空装备", "航天装备", "航海装备", "地面兵装", "军工"],
    "国防军工": ["军工电子", "航空装备", "航天装备", "航海装备", "地面兵装", "军工"],
    "科技": ["半导体", "元件", "消费电子", "软件开发", "IT服务", "通信设备", "计算机设备", "光学光电子"],
    "制造": ["专用设备", "通用设备", "自动化设备", "汽车零部件", "电网设备", "军工电子", "仪器仪表"],
    "化工": ["化学原料", "化学制品", "化学纤维", "塑料", "橡胶", "农化制品", "非金属材料"],
    "有色": ["工业金属", "贵金属", "小金属", "能源金属", "金属新材料"],
    "有色金属": ["工业金属", "贵金属", "小金属", "能源金属", "金属新材料"],
    "消费": ["白酒", "食品加工", "饮料乳品", "白色家电", "小家电", "厨卫电器", "零售", "旅游", "酒店"],
}


def build_safe_industry_mask(series: pd.Series, keyword: str) -> pd.Series:
    """Safe multi-industry matcher supporting Chinese delimiters ('通信或电子', '科技、制造'), Shenwan L1->L2 expansion,
    and regex-escaping special chars (e.g. 'C++') so invalid regexes NEVER crash!
    """
    kw = (keyword or "").strip()
    if not kw:
        return pd.Series(True, index=series.index)
    raw_tokens = [t.strip() for t in re.split(r"[|｜、，,;/\s]+|或|和|及", kw) if t.strip()]
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if tok in SW_SECTOR_ALIASES:
            expanded.extend(SW_SECTOR_ALIASES[tok])
        else:
            for k_alias, vals in SW_SECTOR_ALIASES.items():
                if tok == k_alias:
                    expanded.extend(vals)
    uniq = list(dict.fromkeys(expanded))
    if not uniq:
        return pd.Series(True, index=series.index)
    pat = "|".join(re.escape(t) for t in uniq)
    return series.astype(str).str.contains(pat, case=False, regex=True, na=False)


def _get_profitable_growth_codes_fast() -> set[str]:
    """Return known profitable Main-Board codes from latest full-market financials cache (graceful empty set on error)."""
    try:
        from src.strategy.fundamental_screener import _fetch_latest_full_market_financials

        _, fdf = _fetch_latest_full_market_financials()
        if not fdf.empty:
            good = fdf[(fdf["net_profit_yi"] > 0.2) & (fdf["roe_ann"] >= 3.0)]
            return set(good["code"].astype(str).tolist())
    except Exception:
        pass
    return set()


def screen_full_market_mainboard(
    mode: str = "intraday_breakout",
    min_pct: float | None = None,
    max_pct: float | None = None,
    min_float_yi: float = 15.0,
    max_float_yi: float = 500.0,
    max_one_lot_yuan: float = 0.0,
    min_ind_lu: int = 0,
    max_gain60_pct: float | None = None,
    max_gain20_pct: float | None = None,
    min_rps120: float | None = None,
    industry_keyword: str = "",
    above_ma20: bool = False,
    limit_up_only: bool = False,
    exclude_limit_up: bool | None = None,
    live_snap: pd.DataFrame | None = None,
    snap_as_of: str = "",
    limit: int = 8,
    now: datetime | None = None,
    enable_risk_gate: bool = True,
) -> dict[str, Any]:
    """Full-market Main-Board (60/00 non-ST) multi-condition dynamic stock screener (P0-2 hardened!).

    Key safeguards:
      - `intraday_breakout`: defaults to actionable non-sealed breakout sweet-spot (+2.5% ~ +8.5%) unless `limit_up_only=True`;
        enforces per-industry diversity cap (<=3/industry), computes `lu_10d` (N-day M-board) & CYQ profit ratio, and vetoes recent negative filings.
      - `oversold_rebound`: enforces real volume shrinkage (`amt/amt5 <= 0.85`), liquidity floor (`turn >= 0.8%`), stabilization (`pct >= 0 & px >= ma5`),
        and filters out loss-making garbage stocks via latest full-market financial cache + negative announcement veto.
      - Intraday volume/turnover projection via U-shaped curve so early-open 09:35-10:00 never kills real small-cap breakouts.
      - Strict NaN exclusion (no `fillna(0.0)` leak of suspended/new stocks) and safe multi-industry regex tokenization.
    """
    wh = DuckDBWarehouse()
    if not wh.has_table("daily_bars"):
        return {"as_of": "", "total_scanned": 0, "matched": 0, "items": [], "error": "本地缺少 daily_bars 表"}

    dates_df = wh.query("SELECT DISTINCT trade_date FROM daily_bars ORDER BY trade_date DESC LIMIT 125")
    if dates_df.empty:
        return {"as_of": "", "total_scanned": 0, "matched": 0, "items": [], "error": "本地日线数仓为空"}
    latest_td = str(dates_df["trade_date"].iloc[0])
    min_td = str(dates_df["trade_date"].iloc[-1])

    hist = wh.query(
        """
        SELECT trade_date, code, name, industry, open_raw, high_raw, low_raw, close_raw, adj_factor,
               amount, turnover, mktcap_float_yi, is_limit_up, streak_days
        FROM daily_bars
        WHERE board IN ('sh_main', 'sz_main')
          AND is_st = 0
          AND trade_date >= ?
          AND close_raw > 0
          AND adj_factor > 0
        ORDER BY code, trade_date
        """,
        [min_td],
    )
    if hist.empty:
        return {"as_of": latest_td, "total_scanned": 0, "matched": 0, "items": []}

    hist["adj_c"] = hist["close_raw"].astype(float) * hist["adj_factor"].astype(float)
    g = hist.groupby("code", sort=False)
    hist["ma5"] = g["adj_c"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    hist["ma20"] = g["adj_c"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    hist["ma60"] = g["adj_c"].transform(lambda s: s.rolling(60, min_periods=40).mean())
    hist["ret_20"] = g["adj_c"].pct_change(20) * 100.0
    hist["ret_60"] = g["adj_c"].pct_change(60) * 100.0
    hist["ret_120"] = g["adj_c"].pct_change(120) * 100.0
    hist["amt5"] = g["amount"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    hist["prev_amt"] = g["amount"].shift(1)
    hist["pct_1d"] = g["adj_c"].pct_change(1) * 100.0
    hist["hi60"] = g["adj_c"].transform(lambda s: s.rolling(60, min_periods=30).max())
    hist["dd60"] = (hist["adj_c"] / hist["hi60"] - 1.0) * 100.0
    hist["lu_10d"] = g["is_limit_up"].transform(lambda s: pd.to_numeric(s, errors="coerce").fillna(0).rolling(10, min_periods=1).sum())

    base_df = hist[hist["trade_date"] == latest_td].copy()
    base_df["ma5_raw"] = base_df["ma5"] / base_df["adj_factor"]
    base_df["ma20_raw"] = base_df["ma20"] / base_df["adj_factor"]
    base_df["ma60_raw"] = base_df["ma60"] / base_df["adj_factor"]
    base_df["rps_120"] = base_df["ret_120"].rank(pct=True) * 100.0

    as_of = latest_td
    now_dt = now or datetime.now()
    today_ymd = now_dt.strftime("%Y-%m-%d")
    is_intraday_proj = False
    is_pre_open_auction = False
    if live_snap is not None and not live_snap.empty:
        ls = live_snap[(live_snap["board"].isin(["sh_main", "sz_main"])) & (live_snap["is_st"].fillna(0).astype(int) == 0)].copy()
        ls["code"] = ls["code"].astype(str).map(normalize_code)
        ls["live_px"] = pd.to_numeric(ls["close_raw"], errors="coerce")
        ls["live_pct"] = pd.to_numeric(ls["pct"], errors="coerce")
        ls["live_amt"] = pd.to_numeric(ls["amount"], errors="coerce").fillna(0.0)
        ls["live_turn"] = pd.to_numeric(ls.get("turnover"), errors="coerce") if "turnover" in ls.columns else np.nan
        ls = ls[ls["live_px"] > 0][["code", "live_px", "live_pct", "live_amt", "live_turn"]]
        merged = base_df.merge(ls, on="code", how="inner")
        merged["cur_px"] = merged["live_px"]
        merged["cur_pct"] = merged["live_pct"]
        raw_amt_yi = merged["live_amt"] / 1e8
        merged["raw_amt_yi"] = raw_amt_yi
        # Prevent post-close 15:01-15:05 self-comparison (1.00x) if daily_bars already contains today!
        prev_amt_col = merged["prev_amt"] if latest_td >= today_ymd else merged["amount"]
        merged["prev_amt_yi"] = pd.to_numeric(prev_amt_col, errors="coerce") / 1e8
        # Project intraday full-day volume & turnover using U-shaped curve so 09:35-10:30 doesn't reject real breakouts!
        from src.bot.live_guardian import estimate_intraday_volume_projection

        proj_unit, mins = estimate_intraday_volume_projection(1.0, now_dt)
        if proj_unit is not None and mins > 0:
            vol_mult = float(proj_unit)
            is_intraday_proj = bool(0 < mins < 240)
        elif now_dt.weekday() < 5 and now_dt.strftime("%H:%M") < "09:30":
            # 09:15-09:29 call auction: project using ~1.5% call-auction share so normal stocks aren't killed by >=0.8亿 floor or mislabeled 全天成交!
            vol_mult = 1.0 / 0.015
            is_intraday_proj = True
            is_pre_open_auction = True
        else:
            vol_mult = 1.0
        merged["cur_amt_yi"] = raw_amt_yi * vol_mult
        merged["cur_turn"] = (merged["live_turn"] * vol_mult).fillna(merged["turnover"])
        merged["cur_is_lu"] = (merged["cur_pct"] >= 9.6).astype(int)
        as_of = snap_as_of or now_dt.strftime("%Y-%m-%d %H:%M")
    else:
        merged = base_df.copy()
        merged["cur_px"] = merged["close_raw"].astype(float)
        merged["cur_pct"] = merged["pct_1d"].fillna(0.0)
        merged["cur_amt_yi"] = merged["amount"].astype(float) / 1e8
        merged["raw_amt_yi"] = merged["cur_amt_yi"]
        merged["prev_amt_yi"] = pd.to_numeric(merged["prev_amt"], errors="coerce") / 1e8
        merged["cur_turn"] = merged["turnover"].fillna(0.0)
        merged["cur_is_lu"] = pd.to_numeric(merged["is_limit_up"], errors="coerce").fillna(0).astype(int)

    # Industry real-time/EOD Main-Board limit-up resonance count
    ind_lu = merged.groupby("industry")["cur_is_lu"].sum().to_dict()
    merged["ind_lu_cnt"] = merged["industry"].map(lambda x: int(ind_lu.get(x, 0)))
    merged["one_lot_yuan"] = (merged["cur_px"] * 100.0).round(0)
    merged["amt5_yi"] = merged["amt5"].astype(float) / 1e8
    merged["vol_ratio_5d"] = np.where(merged["amt5_yi"] > 0.05, merged["cur_amt_yi"] / merged["amt5_yi"], np.nan)
    merged["vol_ratio_1d"] = np.where(merged["prev_amt_yi"] > 0.05, merged["cur_amt_yi"] / merged["prev_amt_yi"], np.nan)
    total_scanned = len(merged)

    # Load recent 15d negative announcement vetoes from local warehouse (fast DuckDB)
    neg_veto_codes: set[str] = set()
    try:
        if wh.has_table("announcements"):
            since_15d = (now_dt - timedelta(days=15)).strftime("%Y-%m-%d")
            na = wh.query(
                "SELECT DISTINCT code FROM announcements WHERE substr(publish_ts, 1, 10) >= ? AND is_neg_veto = 1",
                [since_15d],
            )
            if not na.empty:
                neg_veto_codes = {normalize_code(str(c)) for c in na["code"].tolist()}
    except Exception:
        pass

    # Mode presets (explicit caller args override defaults)
    m = (mode or "intraday_breakout").strip().lower()
    eff_min_pct = min_pct
    eff_max_pct = max_pct
    eff_min_ind_lu = int(min_ind_lu or 0)
    eff_max_gain60 = max_gain60_pct
    eff_max_gain20 = max_gain20_pct
    eff_above_ma20 = bool(above_ma20)
    eff_exclude_lu = exclude_limit_up

    if m == "intraday_breakout":
        if eff_min_pct is None:
            eff_min_pct = 2.5
        if eff_exclude_lu is None and not limit_up_only:
            # Default to actionable non-sealed stocks so users can actually buy!
            eff_exclude_lu = True
        if eff_min_ind_lu <= 0:
            eff_min_ind_lu = 2
        if eff_max_gain60 is None:
            eff_max_gain60 = 40.0
        if eff_max_gain20 is None:
            eff_max_gain20 = 28.0
        eff_above_ma20 = True
    elif m == "oversold_rebound":
        if eff_min_pct is None:
            eff_min_pct = 0.0  # Must show stabilization/rebound (not catching falling knives!)
        if eff_max_pct is None:
            eff_max_pct = 5.5
        if eff_exclude_lu is None:
            eff_exclude_lu = True

    # Core quality + liquidity + non-veto mask (strictly drop NaN history instead of fillna(0)!)
    mask = (
        merged["mktcap_float_yi"].between(float(min_float_yi), float(max_float_yi))
        & (merged["cur_amt_yi"] >= 0.8)
        & (~merged["code"].isin(neg_veto_codes))
        & merged["ma20_raw"].notna()
        & merged["ret_60"].notna()
    )
    if max_one_lot_yuan and float(max_one_lot_yuan) > 0:
        mask &= merged["one_lot_yuan"] <= float(max_one_lot_yuan)
    if eff_min_pct is not None:
        mask &= merged["cur_pct"] >= float(eff_min_pct)
    if eff_max_pct is not None:
        mask &= merged["cur_pct"] <= float(eff_max_pct)
    if eff_min_ind_lu > 0:
        mask &= merged["ind_lu_cnt"] >= eff_min_ind_lu
    if eff_max_gain60 is not None:
        mask &= merged["ret_60"] <= float(eff_max_gain60)
    if eff_max_gain20 is not None:
        mask &= merged["ret_20"].notna() & (merged["ret_20"] <= float(eff_max_gain20))
    if min_rps120 is not None:
        mask &= merged["rps_120"].notna() & (merged["rps_120"] >= float(min_rps120))
    if eff_above_ma20:
        mask &= merged["cur_px"] >= merged["ma20_raw"]
    if limit_up_only:
        mask &= merged["cur_is_lu"] == 1
    elif eff_exclude_lu:
        mask &= merged["cur_is_lu"] == 0
    if m == "oversold_rebound":
        mask &= (
            merged["dd60"].between(-40.0, -14.0)
            & merged["cur_turn"].between(0.8, 5.0)
            & merged["vol_ratio_5d"].notna()
            & (merged["vol_ratio_5d"] <= 0.90)
            & merged["ma5_raw"].notna()
            & (merged["cur_px"] >= merged["ma5_raw"])
        )
        # Filter out loss-making garbage stocks using full-market financial cache!
        prof_codes = _get_profitable_growth_codes_fast()
        if prof_codes:
            mask &= merged["code"].isin(prof_codes)
    if industry_keyword and industry_keyword.strip():
        mask &= build_safe_industry_mask(merged["industry"], industry_keyword)

    def _safe_int(val: Any) -> int:
        num = pd.to_numeric(val, errors="coerce")
        return int(num) if pd.notna(num) else 0

    # Collect top sealed limit-up mainline leaders BEFORE checking cand.empty so 0 unsealed hits NEVER hides sealed leaders!
    # Also retain cross-industry multi-board space dragons (prev_streak >= 1 -> >=2 boards today) even in narrow Shenwan L2 industries!
    lu_watch_cnt = 0
    sealed_lu_leaders: list[dict[str, Any]] = []
    if m == "intraday_breakout" and eff_exclude_lu and not limit_up_only:
        ind_scope_mask = (
            build_safe_industry_mask(merged["industry"], industry_keyword)
            if (industry_keyword and industry_keyword.strip())
            else pd.Series(True, index=merged.index)
        )
        streak_num = pd.to_numeric(merged["streak_days"], errors="coerce").fillna(0)
        lu_all_scope = merged[(merged["cur_is_lu"] == 1) & ind_scope_mask]
        lu_watch_cnt = int(len(lu_all_scope))
        lu_df = merged[
            (merged["cur_is_lu"] == 1)
            & ind_scope_mask
            & (~merged["code"].isin(neg_veto_codes))
            & merged["mktcap_float_yi"].between(float(min_float_yi), float(max_float_yi))
            & ((merged["ind_lu_cnt"] >= max(2, eff_min_ind_lu)) | (streak_num >= 1))
        ].copy()
        if not lu_df.empty:
            lu_df["_streak_sort"] = pd.to_numeric(lu_df["streak_days"], errors="coerce").fillna(0)
            lu_df = lu_df.sort_values(
                ["_streak_sort", "ind_lu_cnt", "cur_amt_yi"],
                ascending=[False, False, False],
            )
            for _, lr in lu_df.head(6).iterrows():
                sealed_lu_leaders.append(
                    {
                        "code": str(lr["code"]),
                        "name": str(lr["name"]),
                        "industry": str(lr.get("industry") or "UNKNOWN"),
                        "ind_lu_cnt": int(lr["ind_lu_cnt"]),
                        "price": round(float(lr["cur_px"]), 2),
                        "pct": round(float(lr["cur_pct"]), 2),
                        "one_lot_yuan": int(lr["one_lot_yuan"]),
                        "prev_streak": _safe_int(lr.get("streak_days")),
                    }
                )

    cand = merged[mask].copy()
    matched_cnt = len(cand)
    if cand.empty:
        return {
            "as_of": as_of,
            "mode": m,
            "total_scanned": total_scanned,
            "matched": 0,
            "sealed_lu_excluded": lu_watch_cnt,
            "sealed_lu_leaders": sealed_lu_leaders,
            "is_intraday_proj": is_intraday_proj,
            "is_pre_open_auction": is_pre_open_auction,
            "items": [],
        }

    # Mode-specific balanced scoring (sweet spot +3%~+7.5%, avoids chasing already-sealed boards or dead zombies)
    if m == "oversold_rebound":
        cand["rank_score"] = (
            (-cand["dd60"]).clip(14, 38) * 1.1
            + (1.0 - cand["vol_ratio_5d"].clip(0.3, 1.0)) * 35.0
            + cand["ind_lu_cnt"].clip(0, 6) * 4.0
            + cand["cur_pct"].clip(0, 5) * 3.0
        )
    else:
        # Sweet spot peak around +4.5%..+6.5% for actionable breakouts; penalize multi-board exhaustion
        sweet_pct = 10.0 - (cand["cur_pct"] - 5.2).abs().clip(0, 6.0) * 1.4
        cand["rank_score"] = (
            cand["ind_lu_cnt"].clip(0, 6) * 4.5
            + sweet_pct * 3.0
            + cand["vol_ratio_5d"].fillna(1.0).clip(0.8, 3.0) * 5.0
            + (35.0 - cand["ret_60"].clip(-25, 35)) * 0.35
            - (cand["lu_10d"].fillna(0) >= 2).astype(float) * 10.0
        )

    cand = cand.sort_values("rank_score", ascending=False)

    # Enforce per-industry diversity cap (<= 3 per industry) when user didn't filter to one specific industry
    max_per_ind = 99 if (industry_keyword and industry_keyword.strip()) else 3
    picked_rows = []
    ind_counts: dict[str, int] = {}
    lim = max(1, min(15, int(limit)))
    # Pre-fetch extra candidates when Unified RiskGate is enabled so RED vetoes still leave clean picks!
    pre_lim = min(24, max(lim * 2, lim + 6)) if enable_risk_gate else lim
    for _, r in cand.iterrows():
        ind_k = str(r.get("industry") or "UNKNOWN")
        if ind_counts.get(ind_k, 0) >= max_per_ind:
            continue
        ind_counts[ind_k] = ind_counts.get(ind_k, 0) + 1
        picked_rows.append(r)
        if len(picked_rows) >= pre_lim:
            break

    risk_map: dict[str, dict[str, Any]] = {}
    if enable_risk_gate and picked_rows:
        try:
            from src.strategy.risk_gate import batch_evaluate_risk_gate

            risk_map = batch_evaluate_risk_gate([str(r["code"]) for r in picked_rows], include_live_ann=True)
        except Exception as rg_exc:
            log.warning("Market screener RiskGate batch failed (%s); marking candidates UNVERIFIED", rg_exc)

    risk_vetoed_samples: list[str] = []
    items: list[dict[str, Any]] = []
    for r in picked_rows:
        c = str(r["code"])
        nm = str(r["name"])
        rg = risk_map.get(c) if enable_risk_gate else None
        if enable_risk_gate:
            if rg is None:
                rg = {
                    "status": "UNVERIFIED",
                    "badge": "⚪接口未核验·禁给🟢",
                    "allow_green": False,
                    "red_reasons": [],
                    "yellow_reasons": [],
                    "one_liner": "排雷：[⚪接口未核验·禁给🟢]",
                }
            if rg.get("status") == "RED":
                why = (rg.get("red_reasons") or ["负面排雷"])[0]
                risk_vetoed_samples.append(f"{c}{nm}({why})")
                continue
        if len(items) >= lim:
            continue
        sub_bars = hist[hist["code"] == c]
        chip = compute_chip_distribution(sub_bars, current_price=float(r["cur_px"]))
        lu10 = _safe_int(r.get("lu_10d"))
        items.append(
            {
                "code": c,
                "name": nm,
                "industry": str(r.get("industry") or "UNKNOWN"),
                "ind_lu_cnt": int(r["ind_lu_cnt"]),
                "price": round(float(r["cur_px"]), 2),
                "pct": round(float(r["cur_pct"]), 2),
                "one_lot_yuan": int(r["one_lot_yuan"]),
                "float_yi": round(float(r["mktcap_float_yi"]), 1),
                "amt_yi": round(float(r["cur_amt_yi"]), 2),
                "raw_amt_yi": round(float(r["raw_amt_yi"]), 2),
                "is_intraday_proj": is_intraday_proj,
                "is_pre_open_auction": is_pre_open_auction,
                "vol_ratio_1d": round(float(r["vol_ratio_1d"]), 2) if pd.notna(r["vol_ratio_1d"]) else None,
                "vol_ratio_5d": round(float(r["vol_ratio_5d"]), 2) if pd.notna(r["vol_ratio_5d"]) else None,
                "turn_pct": round(float(r["cur_turn"]), 2) if pd.notna(r["cur_turn"]) else 0.0,
                "gain60_pct": round(float(r["ret_60"]), 1) if pd.notna(r["ret_60"]) else 0.0,
                "dd60_pct": round(float(r["dd60"]), 1) if pd.notna(r["dd60"]) else 0.0,
                "rps_120": round(float(r["rps_120"]), 1) if pd.notna(r["rps_120"]) else 0.0,
                "ma20": round(float(r["ma20_raw"]), 2) if pd.notna(r["ma20_raw"]) else 0.0,
                "is_lu": int(r["cur_is_lu"]),
                "lu_10d": lu10,
                "profit_ratio_pct": chip.get("profit_ratio_pct"),
                "prev_streak": _safe_int(r.get("streak_days")),
                "score": round(float(r["rank_score"]), 1),
                "risk_status": rg.get("status", "PASS") if rg else "PASS",
                "risk_badge": rg.get("badge", "✅通过") if rg else "✅通过",
                "risk_allow_green": bool(rg.get("allow_green", True)) if rg else True,
                "risk_one_liner": rg.get("one_liner", "") if rg else "",
            }
        )

    return {
        "as_of": as_of,
        "mode": m,
        "total_scanned": total_scanned,
        "matched": matched_cnt,
        "risk_vetoed_cnt": len(risk_vetoed_samples),
        "risk_vetoed_samples": risk_vetoed_samples[:8],
        "sealed_lu_excluded": lu_watch_cnt,
        "sealed_lu_leaders": sealed_lu_leaders,
        "is_intraday_proj": is_intraday_proj,
        "is_pre_open_auction": is_pre_open_auction,
        "items": items,
    }
