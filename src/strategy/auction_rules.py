from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.infra.config import load_settings


def evaluate_auction_0925(
    trade_date: str,
    watchlist_df: pd.DataFrame,
    quotes_df: pd.DataFrame,
) -> pd.DataFrame:
    """09:25 static auction GO / PASS evaluator.
    Checks:
      1. open_pct within track-specific valid window (rejects unbuyable/overheated >max and nuclear <min)
      2. auction volume ratio (rejects dumping > 0.30 or dead volume < 0.06; uses free-float turnover for prev-yizi)
      3. theme synergy veto: if main_theme leader/peer opens <= -4% (nuclear), PASS followers!
    """
    cfg = load_settings()["auction"]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if watchlist_df.empty or quotes_df.empty:
        return pd.DataFrame()

    m = watchlist_df.merge(quotes_df, on="code", how="inner", suffixes=("", "_q"))
    if m.empty:
        return pd.DataFrame()

    # Check theme nuclear status across all monitored peers
    nuclear_thresh = float(cfg["theme_leader_nuclear_pct"])
    theme_nuclear: dict[str, bool] = {}
    theme_strong_cnt: dict[str, int] = {}
    for th, grp in m.groupby("main_theme"):
        if not th or th in ("独立", "独立/无主线"):
            theme_nuclear[th] = False
            theme_strong_cnt[th] = 0
            continue
        leaders = grp[grp["role"].isin(["SPACE_LEADER", "ELASTIC_20CM"])]
        has_nuc = bool((leaders["open_pct"] <= nuclear_thresh).any()) if not leaders.empty else False
        theme_nuclear[th] = has_nuc
        theme_strong_cnt[th] = int((grp["open_pct"] >= 3.0).sum())

    decisions = []
    # Only output decisions for actionable candidates (not passive peer monitors)
    actionable = m[m["track"].isin(["TRACK1_RELAY", "TRACK2_CAPACITY"])]
    for _, r in actionable.iterrows():
        open_px = float(r.get("open_px", 0.0))
        pre_c = float(r.get("pre_close", r.get("prev_close", 0.0)))
        open_pct = float(r.get("open_pct", float("nan")))
        auc_yi = float(r.get("auc_amt_yi", 0.0))
        prev_amt_yi = float(r.get("prev_amount", 0.0)) / 1e8
        pit_free_yi = float(r.get("pit_free_yi", 25.0))
        is_yizi = int(r.get("is_yizi_prev", 0))
        o_min = float(r.get("open_min_pct", 2.0))
        o_max = float(r.get("open_max_pct", 7.5))
        role_s = str(r.get("role") or "")
        track_s = str(r.get("track") or "")
        # Non-leader 1-board/mid-active turnover stocks gapping >+5.5% are classic high-open traps (e.g. 002331 +7.01% -> -5.8%!)
        if track_s == "TRACK1_RELAY" and is_yizi == 0 and role_s != "SPACE_LEADER":
            o_max = min(o_max, float(cfg.get("track1_mid_open_max", 5.5)))
        th = str(r.get("main_theme", ""))

        auc_ratio = (auc_yi / prev_amt_yi) if prev_amt_yi > 0 else 0.0
        auc_free_pct = (auc_yi / pit_free_yi * 100.0) if pit_free_yi > 0 else 0.0

        reasons = []
        if open_px <= 0 or pd.isna(open_pct):
            reasons.append("停牌/无竞价成交")
        else:
            if open_pct < o_min:
                reasons.append(f"竞价不及预期({open_pct:+.2f}%<{o_min:+.1f}%)")
            elif open_pct > o_max:
                reasons.append(f"一致性高开超限/顶一字({open_pct:+.2f}%>{o_max:+.1f}%)")

            if is_yizi == 1:
                if auc_free_pct < float(cfg["yizi_auc_free_min"]):
                    reasons.append(f"一字首开竞价换手不足({auc_free_pct:.1f}%)")
                elif auc_free_pct > float(cfg["yizi_auc_free_max"]):
                    reasons.append(f"一字首开竞价爆量溃逃({auc_free_pct:.1f}%)")
            else:
                min_abs_yi = float(cfg.get("track1_min_auc_yi", 0.15))
                if track_s == "TRACK1_RELAY" and auc_yi < min_abs_yi:
                    reasons.append(f"竞价绝对额不足({auc_yi:.2f}亿<{min_abs_yi:.2f}亿，虚高易回落)")
                if prev_amt_yi > 0:
                    dump_th = float(cfg["auc_ratio_dump"])
                    min_th = float(cfg["auc_ratio_min"])
                    if auc_ratio > dump_th:
                        reasons.append(f"竞价爆量抢跑出货(量比{auc_ratio:.3f}>{dump_th:.2f})")
                    elif auc_ratio < min_th:
                        reasons.append(f"竞价承接偏弱(量比{auc_ratio:.3f}<{min_th:.2f})")

            if theme_nuclear.get(th, False) and r.get("role") != "SPACE_LEADER":
                reasons.append(f"主题材[{th}]龙头竞价核按钮")

        decision = "GO" if not reasons else "PASS"
        reason_str = (
            f"通过! 竞价{open_pct:+.2f}%, 额{auc_yi:.2f}亿"
            + (f", 题材{th}强开{theme_strong_cnt.get(th,0)}只" if th not in ("", "独立", "独立/无主线") else "")
            if decision == "GO"
            else " | ".join(reasons)
        )
        decisions.append(
            {
                "trade_date": trade_date,
                "code": r["code"],
                "name": r.get("name", ""),
                "track": r.get("track", ""),
                "pre_close": round(pre_c, 2),
                "open_px": round(open_px, 2),
                "open_pct": round(open_pct, 2) if pd.notna(open_pct) else None,
                "auc_amt_yi": round(auc_yi, 4),
                "auc_ratio": round(auc_free_pct / 100.0 if is_yizi else auc_ratio, 4),
                "decision": decision,
                "reason": reason_str,
                "checked_at": now_str,
            }
        )
    return pd.DataFrame(decisions)
