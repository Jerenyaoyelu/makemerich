from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.infra.config import load_settings


def compute_market_regime_history(daily_bars: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal daily 4-state market regime (S0/S1/S2/S3) across all trading dates.
    Input daily_bars: main-board (or full market) bars with:
      trade_date, code, board, is_st, pct, amount, mktcap_float_yi, is_limit_up, is_limit_down, streak_days
    """
    cfg = load_settings()["market_regime"]

    df = daily_bars.copy()
    non_st = df[df["is_st"] == 0].copy()
    main = non_st[non_st["board"].isin(["sh_main", "sz_main"])].sort_values(["code", "trade_date"]).copy()

    # Previous day's state per stock (strictly causal)
    main["prev_lu"] = main.groupby("code")["is_limit_up"].shift(1).fillna(0).astype(int)
    main["prev_streak"] = main.groupby("code")["streak_days"].shift(1).fillna(0).astype(int)
    # First board = limit-up today & 0 limit-ups in prior 10 trading days
    prior10_lu = (
        main.groupby("code")["is_limit_up"]
        .transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
        .fillna(0)
    )
    main["is_first_board"] = ((main["is_limit_up"] == 1) & (prior10_lu == 0)).astype(int)

    # Aggregate daily metrics
    g = main.groupby("trade_date")
    dates = sorted(main["trade_date"].unique())

    # Yesterday's limit-up stocks today's performance
    prev_lu_df = main[main["prev_lu"] == 1]
    zt_prem = prev_lu_df.groupby("trade_date")["pct"].mean()
    nuclear_cnt = prev_lu_df.groupby("trade_date").apply(
        lambda x: int(((x["pct"] <= -7.0) | (x["is_limit_down"] == 1)).sum()),
        include_groups=False,
    )

    # 2-board -> 3-board promotion rate
    prev2 = main[main["prev_streak"] == 2]
    p2_total = prev2.groupby("trade_date").size()
    p2_succ = prev2.groupby("trade_date")["is_limit_up"].sum()

    # High board (5+) broken today
    broken5 = main[(main["prev_streak"] >= 5) & (main["is_limit_up"] == 0)].groupby("trade_date").size()

    # Capacity limit-ups (float >= 40亿 & limit-up or >= 7%)
    cap_zt = main[(main["mktcap_float_yi"] >= 40.0) & (main["is_limit_up"] == 1)].groupby("trade_date").size()

    # Total market amount (trillion RMB, across all non-ST provided)
    mkt_amt = non_st.groupby("trade_date")["amount"].sum() / 1e12
    dt_cnt = non_st.groupby("trade_date")["is_limit_down"].sum()

    reg = pd.DataFrame({"trade_date": dates})
    reg["max_board"] = reg["trade_date"].map(g["streak_days"].max()).fillna(0).astype(int)
    reg["fb_cnt"] = reg["trade_date"].map(g["is_first_board"].sum()).fillna(0).astype(int)
    reg["zt_prem_close"] = reg["trade_date"].map(zt_prem).fillna(0.0).round(2)
    reg["nuclear_cnt"] = reg["trade_date"].map(nuclear_cnt).fillna(0).astype(int)
    reg["dt_cnt"] = reg["trade_date"].map(dt_cnt).fillna(0).astype(int)
    reg["mkt_amt_tril"] = reg["trade_date"].map(mkt_amt).fillna(0.0).round(3)
    reg["cap_zt_cnt"] = reg["trade_date"].map(cap_zt).fillna(0).astype(int)

    p2_t = reg["trade_date"].map(p2_total).fillna(0)
    p2_s = reg["trade_date"].map(p2_succ).fillna(0)
    # Rolling 3-day 2->3 promotion rate
    reg["promo_2to3"] = (p2_s.rolling(3, min_periods=1).sum() / p2_t.rolling(3, min_periods=1).sum().replace(0, np.nan)).fillna(0.20).round(4)

    b5 = reg["trade_date"].map(broken5).fillna(0)
    reg["prev3_high_dead"] = b5.rolling(3, min_periods=1).sum().astype(int)
    reg["amt_ma20"] = reg["mkt_amt_tril"].rolling(20, min_periods=5).mean().fillna(reg["mkt_amt_tril"])

    # Height drop 2 consecutive days
    h_drop = (reg["max_board"] < reg["max_board"].shift(1)).astype(int)
    h_drop2 = ((h_drop == 1) & (h_drop.shift(1) == 1)).astype(int)
    # Multi-day climax exhaustion (audit proved Day-1 fb>=80 is bull ignition +1.00% net; only 2+ days exhaustion crashes!)
    climax_fb = int(cfg.get("s2_climax_fb_cnt", 80))
    climax_prem = float(cfg.get("s2_climax_zt_prem", 4.0))
    climax_promo = float(cfg.get("s2_climax_promo_max", 0.40))
    fb_high_3d = (reg["fb_cnt"] >= climax_fb).astype(int).rolling(3, min_periods=1).sum()
    prem_high_2d = (reg["zt_prem_close"] >= climax_prem).astype(int).rolling(2, min_periods=1).sum()

    states = []
    t1_caps = []
    t2_caps = []
    reasons = []
    for i, r in reg.iterrows():
        cond_s0_a = r["nuclear_cnt"] >= cfg["s0_nuclear_cnt"] and r["zt_prem_close"] <= cfg["s0_zt_prem_close"]
        cond_s0_b = r["dt_cnt"] >= cfg["s0_dt_cnt"]
        cond_s0_c = bool(h_drop2.iloc[i] == 1 and r["promo_2to3"] < cfg["s0_promo_2to3_low"])
        if cond_s0_a or cond_s0_b or cond_s0_c:
            st = "S0_MELTDOWN"
            t1, t2 = 0.0, 0.10
            why = f"核按钮={r['nuclear_cnt']},昨涨停溢价={r['zt_prem_close']}%,跌停={r['dt_cnt']},2进3={r['promo_2to3']*100:.1f}%"
        elif (
            r["max_board"] >= cfg["s2_min_max_board"]
            and r["promo_2to3"] >= cfg["s2_min_promo_2to3"]
            and r["zt_prem_close"] >= cfg["s2_min_zt_prem"]
            and r["nuclear_cnt"] <= 2
        ):
            # Trigger S2_CLIMAX_OVERHEAT ONLY on multi-day exhaustion (never single-day V-bottom ignition!)
            is_climax = (int(fb_high_3d.iloc[i]) >= 2) or (
                int(prem_high_2d.iloc[i]) >= 2 and r["promo_2to3"] < climax_promo
            )
            if is_climax:
                st = "S2_CLIMAX_OVERHEAT"
                t1, t2 = 0.15, 0.20
                why = (
                    f"连续高潮透支防强分歧: 高标={r['max_board']}板,首板={r['fb_cnt']}家(近3日{int(fb_high_3d.iloc[i])}次高潮),"
                    f"溢价=+{r['zt_prem_close']}%,2进3={r['promo_2to3']*100:.1f}%"
                )
            else:
                st = "S2_RELAY_BULL"
                t1, t2 = 0.45, 0.30
                why = f"高标={r['max_board']}板,2进3={r['promo_2to3']*100:.1f}%,溢价=+{r['zt_prem_close']}%"
        elif (
            (r["mkt_amt_tril"] >= cfg["s3_min_amt_tril"] or r["mkt_amt_tril"] >= r["amt_ma20"] * 1.2)
            and r["max_board"] <= cfg["s3_max_board_cap"]
            and r["cap_zt_cnt"] >= cfg["s3_min_cap_zt_cnt"]
        ):
            st = "S3_CAPACITY_TREND"
            t1, t2 = 0.10, 0.55
            why = f"放量={r['mkt_amt_tril']:.2f}万亿,高度压制={r['max_board']}板,容量涨停={r['cap_zt_cnt']}"
        elif r["nuclear_cnt"] <= 2 and r["zt_prem_close"] > -0.5 and (
            r["fb_cnt"] <= cfg["s1_ice_fb_cnt"] or r["prev3_high_dead"] >= 1
        ):
            st = "S1_ICE_SWITCH"
            t1, t2 = 0.25, 0.20
            why = f"冰点/切换: 首板={r['fb_cnt']}家,近3日老龙断板={r['prev3_high_dead']}"
        else:
            st = "S1_NORMAL"
            t1, t2 = 0.20, 0.25
            why = f"常态震荡: 首板={r['fb_cnt']}家,最高={r['max_board']}板,2进3={r['promo_2to3']*100:.1f}%"
        states.append(st)
        t1_caps.append(t1)
        t2_caps.append(t2)
        reasons.append(why)

    reg["state"] = states
    reg["track1_cap"] = t1_caps
    reg["track2_cap"] = t2_caps
    reg["cooldown_active"] = 0
    reg["reason"] = reasons
    return reg


def check_personal_cooldown(recent_pnls: list[float], recent_zt_prems: list[float]) -> bool:
    """Personal strategy decay self-circuit-breaker:
    Trigger if last 10 trades winrate < 25% OR last 3 consecutive trades <= -5%;
    unlock only if last 2 days zt_prem_close > 0."""
    cfg = load_settings()["market_regime"]
    if len(recent_pnls) < 3:
        return False
    consec_bad = all(p <= cfg["cooldown_loss_thresh"] for p in recent_pnls[-cfg["cooldown_consec_losses"] :])
    winrate_bad = False
    if len(recent_pnls) >= cfg["cooldown_window_trades"]:
        w = recent_pnls[-cfg["cooldown_window_trades"] :]
        winrate_bad = (sum(1 for x in w if x > 0) / len(w)) < cfg["cooldown_min_winrate"]
    if not (consec_bad or winrate_bad):
        return False
    # Check unlock condition
    if len(recent_zt_prems) >= 2 and recent_zt_prems[-1] > 0 and recent_zt_prems[-2] > 0:
        return False
    return True
