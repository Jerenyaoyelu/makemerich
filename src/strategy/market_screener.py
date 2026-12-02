from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.infra.calendar import normalize_code
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse

log = get_logger("strategy.market_screener")


def screen_full_market_mainboard(
    mode: str = "intraday_breakout",
    min_pct: float | None = None,
    max_pct: float | None = None,
    min_float_yi: float = 15.0,
    max_float_yi: float = 500.0,
    max_one_lot_yuan: float = 5000.0,
    min_ind_lu: int = 0,
    max_gain60_pct: float | None = None,
    min_rps120: float | None = None,
    industry_keyword: str = "",
    above_ma20: bool = False,
    limit_up_only: bool = False,
    live_snap: pd.DataFrame | None = None,
    snap_as_of: str = "",
    limit: int = 8,
) -> dict[str, Any]:
    """Full-market Main-Board (60/00 non-ST) multi-condition dynamic stock screener!

    Eliminates the 'fixed small pool' blind spot by scanning ALL ~3,100 Main-Board stocks on demand:
    - During intraday: merges today's live full-market snapshot with local DuckDB history (MA20/MA60/RPS120/60d gain/industry limit-up resonance).
    - After close / closed session: scans latest closed full Main-Board daily_bars.

    Modes:
      - `intraday_breakout`: Strong-resonance sector (>=3 Main-Board limit-ups) + low/mid 60d position + active momentum/first-board breakout
      - `oversold_rebound`: 60d drawdown -15%~-40% + low turnover + stabilizing above/near support
      - `custom`: Free multi-condition filtering with all explicit parameters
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
        SELECT trade_date, code, name, industry, close_raw, adj_factor, amount, turnover, mktcap_float_yi, is_limit_up, streak_days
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
    hist["ma20"] = g["adj_c"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    hist["ma60"] = g["adj_c"].transform(lambda s: s.rolling(60, min_periods=40).mean())
    hist["ret_60"] = g["adj_c"].pct_change(60) * 100.0
    hist["ret_120"] = g["adj_c"].pct_change(120) * 100.0
    hist["amt5"] = g["amount"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    hist["pct_1d"] = g["adj_c"].pct_change(1) * 100.0
    hist["hi60"] = g["adj_c"].transform(lambda s: s.rolling(60, min_periods=30).max())
    hist["dd60"] = (hist["adj_c"] / hist["hi60"] - 1.0) * 100.0

    base_df = hist[hist["trade_date"] == latest_td].copy()
    base_df["ma20_raw"] = base_df["ma20"] / base_df["adj_factor"]
    base_df["ma60_raw"] = base_df["ma60"] / base_df["adj_factor"]
    base_df["rps_120"] = base_df["ret_120"].rank(pct=True) * 100.0

    as_of = latest_td
    if live_snap is not None and not live_snap.empty:
        # Merge today's real-time quote over T-1 history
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
        merged["cur_amt_yi"] = merged["live_amt"] / 1e8
        merged["cur_turn"] = merged["live_turn"].fillna(merged["turnover"])
        merged["cur_is_lu"] = (merged["cur_pct"] >= 9.6).astype(int)
        as_of = snap_as_of or datetime.now().strftime("%Y-%m-%d %H:%M")
    else:
        merged = base_df.copy()
        merged["cur_px"] = merged["close_raw"].astype(float)
        merged["cur_pct"] = merged["pct_1d"].fillna(0.0)
        merged["cur_amt_yi"] = merged["amount"].astype(float) / 1e8
        merged["cur_turn"] = merged["turnover"].fillna(0.0)
        merged["cur_is_lu"] = pd.to_numeric(merged["is_limit_up"], errors="coerce").fillna(0).astype(int)

    # Industry real-time/EOD Main-Board limit-up resonance count
    ind_lu = merged.groupby("industry")["cur_is_lu"].sum().to_dict()
    merged["ind_lu_cnt"] = merged["industry"].map(lambda x: int(ind_lu.get(x, 0)))
    merged["one_lot_yuan"] = (merged["cur_px"] * 100.0).round(0)
    merged["amt5_yi"] = merged["amt5"].astype(float) / 1e8
    total_scanned = len(merged)

    # Apply mode presets (user explicit args override defaults)
    m = (mode or "intraday_breakout").strip().lower()
    eff_min_pct = min_pct
    eff_max_pct = max_pct
    eff_min_ind_lu = int(min_ind_lu or 0)
    eff_max_gain60 = max_gain60_pct
    eff_above_ma20 = bool(above_ma20)

    if m == "intraday_breakout":
        if eff_min_pct is None:
            eff_min_pct = 3.0
        if eff_min_ind_lu <= 0:
            eff_min_ind_lu = 2
        if eff_max_gain60 is None:
            eff_max_gain60 = 45.0
        eff_above_ma20 = True
    elif m == "oversold_rebound":
        if eff_min_pct is None:
            eff_min_pct = -2.0
        if eff_max_pct is None:
            eff_max_pct = 5.0

    mask = (
        merged["mktcap_float_yi"].between(float(min_float_yi), float(max_float_yi))
        & (merged["cur_amt_yi"] >= 0.3)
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
        mask &= merged["ret_60"].fillna(0.0) <= float(eff_max_gain60)
    if min_rps120 is not None:
        mask &= merged["rps_120"].fillna(0.0) >= float(min_rps120)
    if eff_above_ma20:
        mask &= merged["cur_px"] >= merged["ma20_raw"].fillna(0.0)
    if limit_up_only:
        mask &= merged["cur_is_lu"] == 1
    if m == "oversold_rebound":
        mask &= merged["dd60"].between(-42.0, -14.0) & (merged["cur_turn"] <= 5.0)
    if industry_keyword and industry_keyword.strip():
        mask &= merged["industry"].astype(str).str.contains(industry_keyword.strip(), case=False, na=False)

    cand = merged[mask].copy()
    matched_cnt = len(cand)
    if cand.empty:
        return {"as_of": as_of, "mode": m, "total_scanned": total_scanned, "matched": 0, "items": []}

    # Scoring per mode
    if m == "oversold_rebound":
        cand["rank_score"] = (-cand["dd60"]).clip(0, 40) * 1.2 + (5.0 - cand["cur_turn"].clip(0, 5)) * 6.0 + cand["ind_lu_cnt"] * 3.0
    else:
        # Prefer strong sector resonance + healthy low/mid 60d position + active breakout
        cand["rank_score"] = (
            cand["ind_lu_cnt"].clip(0, 10) * 6.0
            + cand["cur_pct"].clip(-5, 10) * 2.5
            + (40.0 - cand["ret_60"].fillna(0.0).clip(-30, 40)) * 0.4
            + (cand["rps_120"].fillna(50.0) * 0.15)
        )

    cand = cand.sort_values("rank_score", ascending=False).head(max(1, min(15, int(limit))))
    items: list[dict[str, Any]] = []
    for _, r in cand.iterrows():
        items.append(
            {
                "code": str(r["code"]),
                "name": str(r["name"]),
                "industry": str(r.get("industry") or "UNKNOWN"),
                "ind_lu_cnt": int(r["ind_lu_cnt"]),
                "price": round(float(r["cur_px"]), 2),
                "pct": round(float(r["cur_pct"]), 2),
                "one_lot_yuan": int(r["one_lot_yuan"]),
                "float_yi": round(float(r["mktcap_float_yi"]), 1),
                "amt_yi": round(float(r["cur_amt_yi"]), 2),
                "turn_pct": round(float(r["cur_turn"]), 2) if pd.notna(r["cur_turn"]) else 0.0,
                "gain60_pct": round(float(r["ret_60"]), 1) if pd.notna(r["ret_60"]) else 0.0,
                "dd60_pct": round(float(r["dd60"]), 1) if pd.notna(r["dd60"]) else 0.0,
                "rps_120": round(float(r["rps_120"]), 1) if pd.notna(r["rps_120"]) else 0.0,
                "ma20": round(float(r["ma20_raw"]), 2) if pd.notna(r["ma20_raw"]) else 0.0,
                "is_lu": int(r["cur_is_lu"]),
                "prev_streak": int(pd.to_numeric(r.get("streak_days"), errors="coerce") or 0),
                "score": round(float(r["rank_score"]), 1),
            }
        )

    return {
        "as_of": as_of,
        "mode": m,
        "total_scanned": total_scanned,
        "matched": matched_cnt,
        "items": items,
    }
