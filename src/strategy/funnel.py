from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from src.infra.config import load_settings


def build_daily_action_card(
    trade_date: str,
    candidates_df: pd.DataFrame,
    regime_row: dict[str, Any],
    cooldown_active: bool = False,
) -> pd.DataFrame:
    """Apply hard vetoes (S0 meltdown, RED reg pressure, NEG announcement, TAIL_FOLLOWER,
    Doubao >=5% seal trap) and truncate to <= 3 Action Card candidates with explicit
    next-day absolute price scripts."""
    cfg = load_settings()
    risk = cfg["risk"]
    auc = cfg["auction"]
    max_n = int(risk["max_daily_candidates"])
    state = str(regime_row.get("state", "S1_NORMAL"))
    t1_cap_total = float(regime_row.get("track1_cap", 0.20))
    t2_cap_total = float(regime_row.get("track2_cap", 0.25))

    if cooldown_active:
        t1_cap_total *= 0.3

    # Hard UI/System lock during S0 Meltdown (Track 1 = 0%)
    if candidates_df.empty:
        return pd.DataFrame()

    df = candidates_df.copy()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Apply hard filters
    keep_rows = []
    for _, r in df.iterrows():
        track = str(r.get("track", "TRACK1_RELAY"))
        reg_status = str(r.get("reg_status", "GREEN"))
        neg_flag = int(r.get("neg_flag", 0))
        raw_role = r.get("role", "SOLO")
        role = "SOLO" if pd.isna(raw_role) or str(raw_role).strip().lower() in ("", "nan", "none") else str(raw_role).strip()
        raw_theme = r.get("main_theme", "独立")
        main_theme = "独立" if pd.isna(raw_theme) or str(raw_theme).strip().lower() in ("", "nan", "none") else str(raw_theme).strip()
        raw_tier = r.get("theme_tier", "单点")
        theme_tier = "单点" if pd.isna(raw_tier) or str(raw_tier).strip().lower() in ("", "nan", "none") else str(raw_tier).strip()
        high_seal_trap = int(r.get("high_seal_trap", 0))
        boards = int(r.get("boards", 1))
        catalyst = str(r.get("catalyst_tag", "NONE"))

        # Hard vetoes
        if neg_flag == 1:
            continue
        if role == "TAIL_FOLLOWER":
            continue
        if reg_status == "RED" and catalyst not in ("L1_CONTROL_CHANGE", "L1_RESTRUCTURE"):
            continue
        if state == "S0_MELTDOWN" and track == "TRACK1_RELAY":
            continue
        if boards == 1 and high_seal_trap == 1:
            # Doubao >=5% seal-ratio adverse-selection trap: never chase next-day open!
            continue

        # Single-stock position cap (hard floor against yizi-down black hole)
        base_cap = (
            float(risk["track1_single_pos_cap"])
            if track == "TRACK1_RELAY"
            else float(risk["track2_single_pos_cap"])
        )
        pos_cap = min(base_cap, t1_cap_total if track == "TRACK1_RELAY" else t2_cap_total)
        if reg_status == "YELLOW" or (reg_status == "RED" and catalyst in ("L1_CONTROL_CHANGE", "L1_RESTRUCTURE")):
            pos_cap *= 0.5
        if pos_cap <= 0.01:
            continue

        # Pre-compute absolute next-day auction price window (zero mental math at 09:25!)
        close_px = float(r.get("close_raw", 0.0))
        is_yizi = int(r.get("is_yizi_up", 0))
        prev_amt_yi = float(r.get("amount", 0.0)) / 1e8
        pit_free = float(r.get("pit_free_yi", 25.0))

        if track == "TRACK1_RELAY":
            if is_yizi == 1:
                o_min_pct, o_max_pct = float(auc["track1_yizi_open_min"]), float(auc["track1_yizi_open_max"])
                a_min_yi = round(pit_free * float(auc["yizi_auc_free_min"]) / 100.0, 2)
                a_max_yi = round(pit_free * float(auc["yizi_auc_free_max"]) / 100.0, 2)
                note = "一字首开严禁水下买;9:30-9:45红盘承接+换手15-35%回封确认;10:30关闸"
            else:
                o_min_pct, o_max_pct = float(auc["track1_turnover_open_min"]), float(auc["track1_turnover_open_max"])
                a_min_yi = round(prev_amt_yi * float(auc["auc_ratio_min"]), 2)
                a_max_yi = round(prev_amt_yi * float(auc["auc_ratio_max"]), 2)
                note = "弱转强/卡位确认;开盘15分回踩不破均线或10:30前换手首封;涨停锁仓,断板破均线走"
        else:
            o_min_pct, o_max_pct = float(auc["track2_open_min"]), float(auc["track2_open_max"])
            a_min_yi = round(prev_amt_yi * float(auc["auc_ratio_min"]), 2)
            a_max_yi = round(prev_amt_yi * float(auc["auc_ratio_max"]), 2)
            note = "主线容量分歧转一致;忌>5.5%加速追高;板块龙头不核按钮方可介入"

        keep_rows.append(
            {
                "trade_date": trade_date,
                "code": r["code"],
                "name": r.get("name", ""),
                "track": track,
                "role": role,
                "stage": f"{boards}板" + ("(一字)" if is_yizi else "(换手)"),
                "main_theme": main_theme,
                "theme_tier": theme_tier,
                "capital_score": float(r.get("capital_score", 0.0)),
                "pit_free_yi": round(pit_free, 2),
                "price_raw": round(close_px, 2),
                "reg_status": reg_status,
                "boards_left": float(r.get("boards_left", 9.9)) if pd.notna(r.get("boards_left")) else 9.9,
                "catalyst_tag": catalyst,
                "neg_flag": 0,
                "open_min_px": round(close_px * (1.0 + o_min_pct / 100.0), 2),
                "open_max_px": round(close_px * (1.0 + o_max_pct / 100.0), 2),
                "auc_amt_min_yi": a_min_yi,
                "auc_amt_max_yi": a_max_yi,
                "pos_cap": round(pos_cap, 3),
                "regime_state": state,
                "action_note": note,
                "created_at": now_str,
            }
        )

    if not keep_rows:
        return pd.DataFrame()

    res = pd.DataFrame(keep_rows)
    # Priority sorting: catalyst + SPACE_LEADER/CAPACITY_CORE + capital_score
    cat_prio = res["catalyst_tag"].map({"L1_CONTROL_CHANGE": 3, "L1_RESTRUCTURE": 3, "L2_EQUITY_TRANSFER": 1}).fillna(0)
    role_prio = res["role"].map({"SPACE_LEADER": 2, "CAPACITY_CORE": 2, "ELASTIC_20CM": 1}).fillna(0)
    # In S3 Capacity Trend, prioritize Track 2; otherwise Track 1 leaders + Track 2 core
    track_prio = (res["track"] == "TRACK2_CAPACITY").astype(int) * (2 if state == "S3_CAPACITY_TREND" else 0)
    res["_rank_score"] = res["capital_score"] + cat_prio * 2.0 + role_prio * 1.5 + track_prio
    res = res.sort_values("_rank_score", ascending=False).drop(columns=["_rank_score"]).head(max_n).reset_index(drop=True)
    return res
