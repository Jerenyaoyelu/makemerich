from __future__ import annotations

from datetime import datetime
import math
from typing import Any

import numpy as np
import pandas as pd

from src.infra.config import load_settings


def build_daily_action_card(
    trade_date: str,
    candidates_df: pd.DataFrame,
    regime_row: dict[str, Any],
    cooldown_active: bool = False,
) -> pd.DataFrame:
    """Apply hard vetoes (S0 meltdown, RED reg pressure, NEG announcement, TAIL_FOLLOWER,
    isolated SOLO without fresh L1 catalyst, Doubao >=5% seal trap) and separate Track 1 / Track 2
    ranking + slot quotas into <= 3 Action Card candidates with exact 09:25 absolute price scripts."""
    cfg = load_settings()
    risk = cfg["risk"]
    auc = cfg["auction"]
    max_n = int(risk["max_daily_candidates"])
    state = str(regime_row.get("state", "S1_NORMAL"))
    t1_cap_total = float(regime_row.get("track1_cap", 0.20))
    t2_cap_total = float(regime_row.get("track2_cap", 0.25))

    if cooldown_active:
        t1_cap_total *= 0.3

    if candidates_df.empty:
        return pd.DataFrame()

    df = candidates_df.copy()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    keep_rows = []
    for _, r in df.iterrows():
        track = str(r.get("track", "TRACK1_RELAY"))
        reg_status = str(r.get("reg_status", "GREEN"))
        neg_flag = int(r.get("neg_flag", 0))
        raw_role = r.get("role", "SOLO")
        role = "SOLO" if pd.isna(raw_role) or str(raw_role).strip().lower() in ("", "nan", "none") else str(raw_role).strip()
        raw_theme = r.get("main_theme", "独立/无主线")
        main_theme = "独立/无主线" if pd.isna(raw_theme) or str(raw_theme).strip().lower() in ("", "nan", "none") else str(raw_theme).strip()
        raw_tier = r.get("theme_tier", "单点")
        theme_tier = "单点" if pd.isna(raw_tier) or str(raw_tier).strip().lower() in ("", "nan", "none") else str(raw_tier).strip()
        theme_cnt = int(r.get("theme_cnt", 1)) if pd.notna(r.get("theme_cnt")) else 1
        ind_lu_cnt = int(r.get("ind_lu_cnt", theme_cnt)) if pd.notna(r.get("ind_lu_cnt")) else theme_cnt
        is_rebound_trap = int(r.get("is_rebound_trap", 0)) if pd.notna(r.get("is_rebound_trap")) else 0
        high_seal_trap = int(r.get("high_seal_trap", 0))
        boards = int(r.get("boards", 1))
        boards_left = float(r.get("boards_left", 9.9)) if pd.notna(r.get("boards_left")) else 9.9
        catalyst = str(r.get("catalyst_tag", "NONE"))
        first_time = str(r.get("first_time") or "15:00:00")
        pit_free = float(r.get("pit_free_yi", 25.0))
        has_fresh_l1 = catalyst in ("L1_CONTROL_CHANGE", "L1_RESTRUCTURE")

        # --- Hard Vetoes ---
        if neg_flag == 1:
            continue
        if role == "TAIL_FOLLOWER":
            continue
        # Block isolated SOLO / non-resonance 1-board stocks (proven major landmine in PIT A/B blind eval!)
        if role == "SOLO" and not (has_fresh_l1 and boards >= 2):
            continue
        if boards == 1 and theme_cnt < 3 and not has_fresh_l1:
            continue
        # Concept-riding weak 1-board guard: if Shenwan industry itself has <= 2 limit-ups AND late seal (>10:00), veto!
        if boards == 1 and ind_lu_cnt <= 2 and first_time > "10:00:00" and not has_fresh_l1:
            continue
        # Extreme climax overheat guard (e.g. fb_cnt >= 80 or zt_prem >= 4%): block ordinary 1-boards without L1 catalyst!
        if state == "S2_CLIMAX_OVERHEAT" and boards == 1 and not has_fresh_l1:
            continue
        # Track 2 Capacity guardrail: never let high-board (5+) regulatory-edge monster stocks masquerade as Track 2 core!
        if track == "TRACK2_CAPACITY" and boards >= 5 and boards_left <= 2.5 and not has_fresh_l1:
            continue
        if reg_status == "RED" and not has_fresh_l1:
            continue
        if state == "S0_MELTDOWN":
            # In S0 Meltdown, Track 1 is locked (0%); Track 2 only permits true CAPACITY_CORE with pit_free >= 35亿!
            if track == "TRACK1_RELAY":
                continue
            if role != "CAPACITY_CORE" or pit_free < 35.0:
                continue
        if boards == 1 and high_seal_trap == 1:
            continue

        # Single-stock position cap
        base_cap = (
            float(risk["track1_single_pos_cap"])
            if track == "TRACK1_RELAY"
            else float(risk["track2_single_pos_cap"])
        )
        pos_cap = min(base_cap, t1_cap_total if track == "TRACK1_RELAY" else t2_cap_total)
        if reg_status == "YELLOW" or boards_left <= 2.5 or (reg_status == "RED" and has_fresh_l1):
            pos_cap *= 0.5
        if pos_cap <= 0.01:
            continue

        # Pre-compute absolute next-day auction price window (ceil open_min_px so tick rounding matches auction_rules!)
        close_px = float(r.get("close_raw", 0.0))
        is_yizi = int(r.get("is_yizi_up", 0))
        prev_amt_yi = float(r.get("amount", 0.0)) / 1e8

        if track == "TRACK1_RELAY":
            if is_yizi == 1:
                o_min_pct, o_max_pct = float(auc["track1_yizi_open_min"]), float(auc["track1_yizi_open_max"])
                a_min_yi = round(max(0.15, pit_free * float(auc["yizi_auc_free_min"]) / 100.0), 2)
                raw_ymax = pit_free * float(auc["yizi_auc_free_max"]) / 100.0
                a_max_yi = round(min(raw_ymax, prev_amt_yi * 1.5) if prev_amt_yi >= 2.0 else min(raw_ymax, pit_free * 0.08), 2)
                note = "一字首开严禁水下买;9:30-9:45红盘承接+换手15-35%回封确认;10:30关闸"
            else:
                o_min_pct, o_max_pct = float(auc["track1_turnover_open_min"]), float(auc["track1_turnover_open_max"])
                a_min_yi = round(max(0.15, prev_amt_yi * float(auc["auc_ratio_min"])), 2)
                a_max_yi = round(max(a_min_yi + 0.10, prev_amt_yi * float(auc["auc_ratio_max"])), 2)
                trap_prefix = "[反抽首板-连板晋级率偏低,侧重次日波段] " if is_rebound_trap == 1 else ""
                note = f"{trap_prefix}弱转强/卡位确认;开盘15分回踩不破均线或10:30前换手首封;涨停锁仓,断板破均线走"
        else:
            o_min_pct, o_max_pct = float(auc["track2_open_min"]), float(auc["track2_open_max"])
            a_min_yi = round(max(0.20, prev_amt_yi * float(auc["auc_ratio_min"])), 2)
            a_max_yi = round(max(a_min_yi + 0.15, prev_amt_yi * float(auc["auc_ratio_max"])), 2)
            note = "主线容量分歧转一致;忌>5.5%加速追高;板块龙头不核按钮方可介入"

        open_min_px = math.ceil(close_px * (1.0 + o_min_pct / 100.0) * 100.0 - 1e-9) / 100.0
        open_max_px = math.floor(close_px * (1.0 + o_max_pct / 100.0) * 100.0 + 1e-9) / 100.0
        if open_max_px < open_min_px:
            open_max_px = open_min_px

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
                "open_min_px": round(open_min_px, 2),
                "open_max_px": round(open_max_px, 2),
                "auc_amt_min_yi": a_min_yi,
                "auc_amt_max_yi": a_max_yi,
                "pos_cap": round(pos_cap, 3),
                "regime_state": state,
                "action_note": note,
                "created_at": now_str,
                # Helper fields for separate Track 1 / Track 2 ranking (dropped before return)
                "_boards": boards,
                "_theme_cnt": theme_cnt,
                "_ind_lu_cnt": ind_lu_cnt,
                "_amt_yi": prev_amt_yi,
                "_first_time": first_time,
                "_is_yizi": is_yizi,
            }
        )

    if not keep_rows:
        return pd.DataFrame()

    res = pd.DataFrame(keep_rows)

    # --- Track-Specific Scoring (Eliminates Track 2 small-cap penalty & rewards true multi-board mainline leaders!) ---
    t1 = res[res["track"] == "TRACK1_RELAY"].copy()
    t2 = res[res["track"] == "TRACK2_CAPACITY"].copy()

    if not t1.empty:
        # In S2 Relay Bull, if >= 2 genuine multi-board mainline stocks exist, prefer them over 1-board stocks
        board_bonus = np.minimum(t1["_boards"] - 1, 4) * 1.4
        theme_bonus = np.where(t1["_theme_cnt"] >= 10, 1.8, np.where(t1["_theme_cnt"] >= 5, 1.0, np.where(t1["_theme_cnt"] >= 3, 0.3, -1.5)))
        ind_bonus = np.where(t1["_ind_lu_cnt"] >= 5, 0.9, np.where(t1["_ind_lu_cnt"] >= 3, 0.4, -0.8))
        role_bonus = t1["role"].map({"SPACE_LEADER": 2.8, "ELASTIC_20CM": 1.2, "MID_ACTIVE": 0.2, "SOLO": -3.0}).fillna(-1.5)
        cat_bonus = t1["catalyst_tag"].map({"L1_CONTROL_CHANGE": 2.5, "L1_RESTRUCTURE": 2.5, "L2_EQUITY_TRANSFER": 0.8}).fillna(0.0)
        yizi_pen = np.where(t1["_is_yizi"] == 1, -1.0, 0.0)
        # Soften small-cap/low-price penalty on boards >= 2 so real 2-6 board leaders aren't crushed!
        cap_term = np.where(t1["_boards"] >= 2, np.clip(t1["capital_score"], -1.5, 4.5) * 0.55, t1["capital_score"] * 0.85)
        t1["_rank_score"] = cap_term + board_bonus + theme_bonus + ind_bonus + role_bonus + cat_bonus + yizi_pen
        t1 = t1.sort_values("_rank_score", ascending=False)

    if not t2.empty:
        # Track 2 Capacity Core scored by mainline breadth + liquidity + leader role + early seal (NOT small-cap capital_score!)
        t2_theme = np.minimum(t2["_theme_cnt"], 40) * 0.10
        t2_liq = np.log1p(t2["_amt_yi"].clip(lower=0.0)) * 0.9
        t2_role = t2["role"].map({"CAPACITY_CORE": 2.5, "SPACE_LEADER": 2.8, "MID_ACTIVE": 0.4}).fillna(0.0)
        t2_board = np.minimum(t2["_boards"] - 1, 4) * 1.3
        t2_early = np.where(t2["_first_time"] <= "11:30:00", 0.8, 0.0)
        t2_cat = t2["catalyst_tag"].map({"L1_CONTROL_CHANGE": 2.0, "L1_RESTRUCTURE": 2.0, "L2_EQUITY_TRANSFER": 0.6}).fillna(0.0)
        t2_yizi_pen = np.where(t2["_is_yizi"] == 1, -1.0, 0.0)
        t2_reg_pen = np.where(t2["boards_left"] <= 2.5, -2.5, 0.0)
        t2["_rank_score"] = t2_theme + t2_liq + t2_role + t2_board + t2_early + t2_cat + t2_yizi_pen + t2_reg_pen
        t2 = t2.sort_values("_rank_score", ascending=False)

    # Dynamic slot quotas (total <= max_n = 3)
    if state == "S0_MELTDOWN":
        q1, q2 = 0, min(1, max_n)
    elif state in ("S3_CAPACITY_TREND", "S2_CLIMAX_OVERHEAT"):
        q1, q2 = 1, max(1, max_n - 1)
    else:
        # S1 / S2: 2 Track 1 mainline leaders + 1 Track 2 capacity core (fill remaining if either side short)
        q1, q2 = min(2, max_n), max(0, max_n - 2)

    picked = pd.concat([t1.head(q1), t2.head(q2)], ignore_index=True)
    if len(picked) < max_n:
        used_codes = set(picked["code"].tolist()) if not picked.empty else set()
        rem_pool = pd.concat([t1[~t1["code"].isin(used_codes)], t2[~t2["code"].isin(used_codes)]], ignore_index=True)
        if not rem_pool.empty:
            rem_pool = rem_pool.sort_values("_rank_score", ascending=False)
            picked = pd.concat([picked, rem_pool.head(max_n - len(picked))], ignore_index=True)

    drop_cols = [c for c in ("_rank_score", "_boards", "_theme_cnt", "_ind_lu_cnt", "_amt_yi", "_first_time", "_is_yizi") if c in picked.columns]
    picked = picked.drop(columns=drop_cols).head(max_n).reset_index(drop=True)
    return picked
