from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.simulator import BacktestConfig, run_path_dependent_backtest
from src.backtest.stats import evaluate_strategy_admission
from src.collectors.em_announcements import classify_announcement_title
from src.collectors.em_holders import classify_holder
from src.features.capital_score import compute_pure_pit_capital_score
from src.features.reg_pressure import compute_reg_pressure_series
from src.features.theme_cluster import cluster_daily_themes, extract_atomic_concepts
from src.infra.calendar import (
    detect_board,
    limit_down_price,
    limit_up_price,
    map_publish_ts_to_trade_date,
    statutory_holder_effective_date,
)
from src.infra.notifier import format_auction_card_markdown, format_evening_card_markdown
from src.strategy.auction_rules import evaluate_auction_0925
from src.strategy.exit_engine import evaluate_live_position_exit
from src.strategy.funnel import build_daily_action_card


def test_pit_announcement_and_holder_dates():
    tdates = ["2025-11-10", "2025-11-11", "2025-11-12"]
    # Before 09:25 -> same day
    assert map_publish_ts_to_trade_date("2025-11-10 08:30:00", tdates) == "2025-11-10"
    assert map_publish_ts_to_trade_date("2025-11-10 09:25:00", tdates) == "2025-11-10"
    # After 09:25 (evening announcement) -> strictly next trading day (ZERO look-ahead!)
    assert map_publish_ts_to_trade_date("2025-11-10 19:30:00", tdates) == "2025-11-11"
    # Statutory fallback when notice_date missing
    assert statutory_holder_effective_date("2024-12-31", None) == "2025-05-01"
    assert statutory_holder_effective_date("2025-09-30", "2025-10-28") == "2025-10-28"
    # Reject invalid notice_date earlier than end_date
    assert statutory_holder_effective_date("2025-09-30", "2025-08-01") == "2025-11-01"


def test_holder_and_announcement_classification():
    assert classify_holder("香港中央结算有限公司") == "inst_active"
    assert classify_holder("易方达沪深300ETF证券投资基金") == "inst_active"
    assert classify_holder("某集团有限公司", is_sjkzr=1) == "strategic_locked"
    assert classify_holder("张伟") == "retail_big"

    cat, noise, neg = classify_announcement_title("关于筹划重大资产重组暨控股权变更的预案")
    assert cat == "L1_CONTROL_CHANGE" and noise == 0 and neg == 0

    cat2, noise2, neg2 = classify_announcement_title("关于控股股东减持股份及股价严重异常波动澄清公告")
    assert neg2 == 1


def test_reg_pressure_10d_100_redline():
    # Construct 20 trading days: 10 flat days then 10 consecutive 10% limit-ups
    dates = [f"2025-11-{d:02d}" for d in range(1, 21)]
    prices = [10.0] * 10
    for _ in range(10):
        prices.append(round(prices[-1] * 1.10, 2))
    pcts = [0.0] + [(prices[i] / prices[i - 1] - 1.0) * 100.0 for i in range(1, len(prices))]
    df = pd.DataFrame(
        {
            "trade_date": dates,
            "board": ["sz_main"] * len(dates),
            "close_raw": prices,
            "adj_factor": [1.0] * len(dates),
            "pct": pcts,
            "is_st": [0] * len(dates),
        }
    )
    idx_map = {"sz_main": pd.Series([2000.0] * len(dates), index=dates)}
    res = compute_reg_pressure_series(df, idx_map)
    # After 7 consecutive boards (index 16 -> +94.87% in 7 days), boards_left must be <= 1 -> RED!
    assert res.iloc[16]["reg_status"] == "RED"
    assert res.iloc[16]["boards_left"] <= 1.0
    # At 2 boards (index 11), plenty of headroom -> GREEN!
    assert res.iloc[11]["reg_status"] == "GREEN"
    assert res.iloc[11]["boards_left"] >= 4.0


def test_simulator_yizi_up_skip_and_yizi_down_carryover():
    # Case A: T+1 is yizi-up -> MUST BE SKIPPED!
    # Case B: T+1 openable, T+2 hits yizi-down -> CANNOT SELL on T+2, MUST CARRY OVER to T+3 open!
    dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"]
    bars_a = pd.DataFrame(
        {
            "trade_date": dates,
            "code": ["000001"] * 5,
            "board": ["sz_main"] * 5,
            "is_st": [0] * 5,
            "open_raw": [10.0, 11.0, 12.1, 12.1, 12.1],
            "high_raw": [10.0, 11.0, 12.1, 12.1, 12.1],
            "low_raw": [9.5, 11.0, 12.1, 12.1, 12.1],
            "close_raw": [10.0, 11.0, 12.1, 12.1, 12.1],
            "pre_close_raw": [9.09, 10.0, 11.0, 12.1, 12.1],
            "adj_factor": [1.0] * 5,
            "is_limit_up": [1, 1, 1, 0, 0],
            "is_limit_down": [0, 0, 0, 0, 0],
            "is_yizi_up": [0, 1, 1, 0, 0],  # T+1 (Jan 3) is yizi-up!
            "is_yizi_down": [0, 0, 0, 0, 0],
        }
    )
    sig_a = pd.DataFrame([{"trade_date": "2025-01-02", "code": "000001"}])
    res_a = run_path_dependent_backtest(sig_a, bars_a, BacktestConfig(entry_mode="T1_OPEN", exit_mode="BREAK_NEXT_OPEN"))
    assert res_a.empty, "Yizi-up on T+1 MUST be skipped as unbuyable"

    # Case B: T+1 openable (buys @ 10.50, breaks limit-up), T+2 is yizi-down (@ 9.00), T+3 opens @ 8.50 -> must sell on T+3!
    bars_b = pd.DataFrame(
        {
            "trade_date": dates,
            "code": ["000002"] * 5,
            "board": ["sz_main"] * 5,
            "is_st": [0] * 5,
            "open_raw": [9.8, 10.5, 9.0, 8.5, 8.5],
            "high_raw": [10.0, 10.8, 9.0, 8.7, 8.7],
            "low_raw": [9.5, 9.9, 9.0, 8.2, 8.2],
            "close_raw": [10.0, 10.0, 9.0, 8.5, 8.5],
            "pre_close_raw": [9.09, 10.0, 10.0, 9.0, 8.5],
            "adj_factor": [1.0] * 5,
            "is_limit_up": [1, 0, 0, 0, 0],
            "is_limit_down": [0, 0, 1, 0, 0],
            "is_yizi_up": [0, 0, 0, 0, 0],
            "is_yizi_down": [0, 0, 1, 0, 0],  # T+2 (Jan 6) locked yizi-down!
        }
    )
    sig_b = pd.DataFrame([{"trade_date": "2025-01-02", "code": "000002"}])
    res_b = run_path_dependent_backtest(sig_b, bars_b, BacktestConfig(entry_mode="T1_OPEN", exit_mode="BREAK_NEXT_OPEN"))
    assert len(res_b) == 1
    assert res_b.iloc[0]["exit_date"] == "2025-01-07", "Must carry over past yizi-down day!"
    assert res_b.iloc[0]["yizi_down_locked_days"] == 1
    assert res_b.iloc[0]["gross_ret"] == pytest.approx(8.5 / 10.5 - 1.0, abs=1e-4)
    assert res_b.iloc[0]["net_ret"] < res_b.iloc[0]["gross_ret"]


def test_capital_score_cleans_zero_cap_and_flags_doubao_trap():
    df = pd.DataFrame(
        [
            {"code": "000001", "close_raw": 6.0, "mktcap_float_yi": 0.0, "gain60_pre": 0.0, "pre5_gain": 0.0, "amt5_yi": 1.0, "amt60_yi": 1.0, "fb_cnt": 12, "month": 11, "seal_ratio": 0.01},
            {"code": "000002", "close_raw": 6.0, "mktcap_float_yi": 20.0, "gain60_pre": 0.05, "pre5_gain": 0.05, "amt5_yi": 2.0, "amt60_yi": 1.0, "fb_cnt": 12, "month": 11, "seal_ratio": 0.06},
        ]
    )
    scored = compute_pure_pit_capital_score(df, use_pit_holders=False)
    # Zero cap dirty stock must be heavily penalized, never rewarded!
    assert scored.iloc[0]["capital_score"] < scored.iloc[1]["capital_score"]
    # Doubao >= 5% seal ratio must be flagged as high_seal_trap
    assert scored.iloc[1]["high_seal_trap"] == 1


def test_theme_cluster_and_action_card_hard_vetoes():
    pool = pd.DataFrame(
        [
            {"code": "000001", "name": "龙一", "board": "sz_main", "high_days": "3天3板", "first_time": "09:31:00", "order_amount": 1e8, "raw_reason": "华为鸿蒙+低价股"},
            {"code": "000002", "name": "中军", "board": "sz_main", "high_days": "2天2板", "first_time": "10:15:00", "order_amount": 8e7, "raw_reason": "华为昇腾+算力"},
            {"code": "000003", "name": "杂毛", "board": "sz_main", "high_days": "首板", "first_time": "14:35:00", "order_amount": 1e7, "raw_reason": "华为海思"},
        ]
    )
    clustered, summary = cluster_daily_themes(pool, float_map={"000001": 15.0, "000002": 50.0, "000003": 20.0})
    assert set(clustered["main_theme"]) == {"华为链"}
    roles = clustered.set_index("code")["role"].to_dict()
    assert roles["000001"] == "SPACE_LEADER"
    assert roles["000002"] == "CAPACITY_CORE"
    assert roles["000003"] == "TAIL_FOLLOWER"

    # S0 Meltdown must block Track 1 completely
    cands = pd.DataFrame(
        [
            {"code": "000001", "name": "龙一", "track": "TRACK1_RELAY", "role": "SPACE_LEADER", "boards": 3, "is_yizi_up": 0, "close_raw": 10.0, "amount": 5e8, "pit_free_yi": 15.0, "capital_score": 6.0, "reg_status": "GREEN", "boards_left": 4.0, "neg_flag": 0, "high_seal_trap": 0, "catalyst_tag": "NONE"},
        ]
    )
    card_s0 = build_daily_action_card("2025-11-10", cands, {"state": "S0_MELTDOWN", "track1_cap": 0.0, "track2_cap": 0.10})
    assert card_s0.empty


def test_auction_theme_nuclear_veto_and_exit_limit_lock():
    wl = pd.DataFrame(
        [
            {"code": "000001", "name": "龙头", "role": "SPACE_LEADER", "track": "PEER_MONITOR", "prev_close": 10.0, "prev_amount": 5e8, "pit_free_yi": 20.0, "main_theme": "华为链", "is_yizi_prev": 0, "open_min_pct": 2.0, "open_max_pct": 7.5},
            {"code": "000002", "name": "中军", "role": "CAPACITY_CORE", "track": "TRACK2_CAPACITY", "prev_close": 20.0, "prev_amount": 10e8, "pit_free_yi": 50.0, "main_theme": "华为链", "is_yizi_prev": 0, "open_min_pct": -1.5, "open_max_pct": 5.5},
        ]
    )
    quotes = pd.DataFrame(
        [
            {"code": "000001", "open_px": 9.4, "pre_close": 10.0, "open_pct": -6.0, "auc_amt_yi": 0.5},
            {"code": "000002", "open_px": 20.6, "pre_close": 20.0, "open_pct": 3.0, "auc_amt_yi": 1.0},
        ]
    )
    dec = evaluate_auction_0925("2025-11-11", wl, quotes)
    assert dec.iloc[0]["decision"] == "PASS"
    assert "核按钮" in dec.iloc[0]["reason"]

    adv = evaluate_live_position_exit(
        {"code": "000001", "track": "TRACK1_RELAY", "entry_price": 10.0},
        {"close_raw": 12.1, "is_limit_up": 1, "is_limit_down": 0},
    )
    assert adv.action == "LOCK_LIMIT_UP"


def test_feishu_card_formatters():
    t1, c1, m1 = format_evening_card_markdown(
        "2026-11-27",
        {"state": "S0_MELTDOWN", "reason": "核按钮", "max_board": 3, "fb_cnt": 10, "promo_2to3": 0.1, "zt_prem_close": -3.0, "nuclear_cnt": 6},
        pd.DataFrame(),
        lhb_cnt=50,
        vetoed_cnt=1,
        dashboard_url="https://stock.example.com",
    )
    assert c1 == "red" and "S0 退潮熔断锁死" in m1 and "https://stock.example.com" in m1

    dec_df = pd.DataFrame([{"code": "002651", "name": "利君股份", "track": "TRACK1_RELAY", "open_px": 10.0, "open_pct": 4.2, "auc_amt_yi": 0.9, "decision": "GO", "reason": "通过"}])
    t2, c2, m2 = format_auction_card_markdown("2026-11-30", dec_df, 0.12)
    assert c2 == "green" and "GO=1" in t2 and "09:30–10:30" in m2


def test_feishu_ai_bot_router_and_code_resolver():
    from src.bot.feishu_ai_bot import route_and_answer
    from src.bot.quant_tools import resolve_stock_code_from_text

    code, is_inv = resolve_stock_code_from_text("@_user_1 帮我分析 002651 异动")
    assert code == "002651" and not is_inv
    inv_code, is_inv2 = resolve_stock_code_from_text("分析 999999")
    assert inv_code == "999999" and is_inv2
    t_inv, m_inv = route_and_answer("分析 999999")
    assert "未查到股票代码" in t_inv and "999999" in m_inv
    title, md = route_and_answer("@_user_1 帮助")
    assert "能力菜单" in title and "查看记忆" in md


def test_v2_1_strategy_upgrades_and_reversal_and_alerts(tmp_path, monkeypatch):
    from datetime import datetime
    from src.bot.live_guardian import run_guardian_tick
    from src.features.market_regime import compute_market_regime_history
    from src.infra.storage import OpsDB
    from src.strategy.reversal_scanner import scan_reversal_candidates

    # 1. Regulatory work letter MUST trigger hard negative veto
    _, _, neg_wl = classify_announcement_title("关于上海克来机电自动化工程股份有限公司有关股价波动事项的监管工作函")
    assert neg_wl == 1

    # 2. Climax overheat blocks ordinary 1-boards & Track 2 blocks high-board regulatory-edge stocks
    cands = pd.DataFrame(
        [
            {"code": "002331", "name": "反抽首板", "track": "TRACK1_RELAY", "role": "MID_ACTIVE", "boards": 1, "is_yizi_up": 0, "close_raw": 6.44, "amount": 1.1e8, "pit_free_yi": 18.0, "capital_score": 5.1, "reg_status": "GREEN", "boards_left": 7.9, "neg_flag": 0, "high_seal_trap": 0, "catalyst_tag": "NONE", "theme_cnt": 20, "ind_lu_cnt": 20, "first_time": "10:05:00"},
            {"code": "603960", "name": "高标假中军", "track": "TRACK2_CAPACITY", "role": "SPACE_LEADER", "boards": 6, "is_yizi_up": 0, "close_raw": 22.51, "amount": 15e8, "pit_free_yi": 38.5, "capital_score": -3.2, "reg_status": "GREEN", "boards_left": 2.1, "neg_flag": 0, "high_seal_trap": 0, "catalyst_tag": "NONE", "theme_cnt": 50, "ind_lu_cnt": 10, "first_time": "09:40:00"},
        ]
    )
    card_climax = build_daily_action_card("2026-11-27", cands, {"state": "S2_CLIMAX_OVERHEAT", "track1_cap": 0.15, "track2_cap": 0.20})
    assert card_climax.empty, "Climax overheat must block ordinary 1-board and Track 2 must block 6-board <=2.5 boards_left"

    # 3. Rebound-from-sharp-drop overhead trap penalty
    cap_df = pd.DataFrame(
        [
            {"code": "000001", "close_raw": 6.44, "high_10d": 6.90, "mktcap_float_yi": 20.0, "gain60_pre": -0.05, "pre5_gain": -0.10, "amt5_yi": 1.0, "amt60_yi": 1.0, "fb_cnt": 20, "month": 11},
            {"code": "000002", "close_raw": 6.44, "high_10d": 6.30, "mktcap_float_yi": 20.0, "gain60_pre": -0.05, "pre5_gain": 0.01, "amt5_yi": 1.0, "amt60_yi": 1.0, "fb_cnt": 20, "month": 11},
        ]
    )
    sc = compute_pure_pit_capital_score(cap_df, use_pit_holders=False)
    assert sc.iloc[0]["is_rebound_trap"] == 1
    assert sc.iloc[1]["is_rebound_trap"] == 0
    assert sc.iloc[0]["capital_score"] < sc.iloc[1]["capital_score"]

    # 4. Track 3 Panic-Reversal Scanner (H6 + PIT inst<1% + px<=25, 8-year 25k verified):
    #    - Must trigger on market panic + 60d active stock sharp 5d drop (RSI6<=18) + PIT inst<1% + px<=25
    #    - Must reject high-institution (>=1%) or unaffordable (>25元) stocks & return EMPTY on bull day!
    dates = pd.bdate_range("2026-08-03", periods=65).strftime("%Y-%m-%d").tolist()
    px = list(np.linspace(10.0, 13.5, 59)) + [13.0, 12.6, 12.2, 11.8, 11.55, 11.35]
    rows_panic = []
    for i, (d, c) in enumerate(zip(dates, px)):
        prev_c = px[i - 1] if i > 0 else c
        pct_i = round((c / prev_c - 1.0) * 100.0, 2)
        rows_panic.append(
            {
                "trade_date": d,
                "code": "600888",
                "name": "冰点低机构测试",
                "board": "sh_main",
                "is_st": 0,
                "industry": "半导体",
                "open_raw": round(prev_c, 2),
                "high_raw": round(max(prev_c, c) * 1.01, 2),
                "low_raw": round(min(prev_c, c) * 0.99, 2),
                "close_raw": round(c, 2),
                "adj_factor": 1.0,
                "pct": pct_i,
                "amount": 2.2e8,
                "turnover": 3.5,
                "mktcap_float_yi": 85.0,
                "is_limit_up": 0,
                "is_limit_down": 0,
                "is_yizi_up": 0,
                "is_yizi_down": 0,
                "streak_days": 0,
            }
        )
    h_low_inst = pd.DataFrame([{"code": "600888", "free_float_locked_pct": 30.0, "inst_ratio_pct": 0.4}])
    h_hi_inst = pd.DataFrame([{"code": "600888", "free_float_locked_pct": 30.0, "inst_ratio_pct": 5.2}])
    rev_panic = scan_reversal_candidates(dates[-1], pd.DataFrame(rows_panic), holders_df=h_low_inst, enrich_live_apis=False)
    assert len(rev_panic) == 1
    assert rev_panic.iloc[0]["code"] == "600888"
    assert "H6" in rev_panic.iloc[0]["pattern_tag"]
    # High-institution stock MUST be filtered out by PIT inst<1% gate
    rev_hi_inst = scan_reversal_candidates(dates[-1], pd.DataFrame(rows_panic), holders_df=h_hi_inst, enrich_live_apis=False)
    assert rev_hi_inst.empty
    # Bull day -> MUST return 0 candidates!
    rows_bull = list(rows_panic)
    for k in range(4):
        rows_bull.append({**rows_panic[-1], "code": f"60090{k}", "pct": 3.5})
    rev_bull = scan_reversal_candidates(dates[-1], pd.DataFrame(rows_bull), holders_df=h_low_inst, enrich_live_apis=False)
    assert rev_bull.empty, "Must return 0 reversal candidates on non-panic bull day!"

    # 4b. Track 3 exit engine must NOT whipsaw out on MA5 or -7%
    adv_t3 = evaluate_live_position_exit(
        {"code": "600888", "track": "TRACK3_REVERSAL", "entry_price": 11.35, "entry_date": datetime.now().strftime("%Y-%m-%d")},
        {"close_raw": 10.60, "is_limit_up": 0, "is_limit_down": 0},
        ma5=12.00,
    )
    assert adv_t3.action == "HOLD_SWING"

    # 5. Custom price alerts + multi-alert severity priority + holiday guard + explicit LTE take-profit
    from src.bot import live_guardian as lg

    db = OpsDB(db_path=tmp_path / "ops_test.db")
    aid_lo = db.add_price_alert("000063", 26.67, direction="LTE", alert_type="STOP_LOSS", action_text="破26.67减200股", name="中兴通讯")
    aid_hi = db.add_price_alert("000063", 28.60, direction="GTE", alert_type="TAKE_PROFIT", action_text="到28.60减100股", name="中兴通讯")
    sent_cards = []
    lg._SENT_ALERTS.clear()
    lg._RAN_SLOTS.clear()
    monkeypatch.setattr("src.bot.live_guardian.send_feishu_card", lambda t, m, header_color="blue": sent_cards.append((t, m, header_color)) or True)
    monkeypatch.setattr(
        "src.bot.live_guardian.fetch_auction_batch",
        lambda codes: pd.DataFrame([{"code": "000063", "name": "中兴通讯", "last_px": 28.75, "open_px": 28.30, "pre_close": 28.18, "open_pct": 0.43, "auc_amt_yi": 5.0}]),
    )
    trig = run_guardian_tick(ops=db, now=datetime(2026, 12, 1, 10, 5, 0))
    assert any(x["key"] == f"CUSTOM_ALERT_{aid_hi}" for x in trig)
    assert not any(x["key"] == f"CUSTOM_ALERT_{aid_lo}" for x in trig)
    still_active = db.list_price_alerts(active_only=True)
    assert list(still_active["alert_id"]) == [aid_lo]
    # Holiday guard must block weekday holiday execution
    monkeypatch.setattr("src.bot.live_guardian.is_today_a_share_trading_day", lambda now=None: False)
    assert lg.run_scheduler_tick(now=datetime(2026, 10, 1, 9, 27, 0), ops=db) == []
    # Explicit LTE + TAKE_PROFIT must stay LTE (trailing stop)
    from src.bot import quant_tools as qt

    monkeypatch.setattr(qt, "OpsDB", lambda: db)
    res_al = qt.execute_tool_call(
        "manage_portfolio_and_watchlist",
        {"action": "add_price_alert", "stock": "000063", "trigger_px": 27.50, "direction": "LTE", "alert_type": "TAKE_PROFIT", "note": "移动止盈"},
    )
    assert "≤" in res_al and "27.50" in res_al


def test_multiplicative_corporate_action_adjustment():
    from src.collectors.em_corporate_actions import recompute_stock_multiplicative_adjustment

    # 1. BYD-style 10派39.74送8转12 split + normal days (zero drift!)
    df_byd = pd.DataFrame(
        [
            {"trade_date": "2025-07-28", "code": "002594", "board": "sz_main", "is_st": 0, "open_raw": 337.93, "high_raw": 339.10, "low_raw": 335.53, "close_raw": 337.00, "pre_close_raw": 337.93, "pct": -0.28, "vol": 10000.0},
            {"trade_date": "2025-07-29", "code": "002594", "board": "sz_main", "is_st": 0, "open_raw": 112.01, "high_raw": 112.50, "low_raw": 109.77, "close_raw": 111.42, "pre_close_raw": 337.00, "pct": -66.94, "vol": 30000.0},
            {"trade_date": "2025-07-30", "code": "002594", "board": "sz_main", "is_st": 0, "open_raw": 108.05, "high_raw": 111.16, "low_raw": 107.12, "close_raw": 108.70, "pre_close_raw": 111.42, "pct": -2.44, "vol": 40000.0},
        ]
    )
    acts_byd = [{"ex_date": "2025-07-29", "cash_div_per_share": 3.974, "bonus_ratio_per_share": 2.0, "allot_ratio_per_share": 0.0, "allot_price": 0.0}]
    cl_byd = recompute_stock_multiplicative_adjustment(df_byd, actions=acts_byd, anchor_latest_one=True)
    assert cl_byd.loc[1, "pre_close_raw"] == 111.01
    assert cl_byd.loc[1, "pct"] == 0.37
    # Exact mathematical consistency between adj_close return and pct, and zero drift on non-XD days
    adj_c = cl_byd["close_raw"] * cl_byd["adj_factor"]
    assert abs((adj_c.iloc[1] / adj_c.iloc[0] - 1.0) * 100.0 - cl_byd.loc[1, "pct"]) < 0.01
    assert cl_byd.loc[1, "adj_factor"] == cl_byd.loc[2, "adj_factor"] == 1.0

    # 2. Ex-rights day limit-up recovery (001388 style: 10派5送4.8 -> pre_close_xr=22.49, close=24.74 -> +10.00% limit-up!)
    df_xt = pd.DataFrame(
        [
            {"trade_date": "2026-07-16", "code": "001388", "board": "sz_main", "is_st": 0, "open_raw": 34.01, "high_raw": 35.68, "low_raw": 32.11, "close_raw": 33.78, "pre_close_raw": 35.68, "pct": -5.33, "vol": 10000.0},
            {"trade_date": "2026-07-17", "code": "001388", "board": "sz_main", "is_st": 0, "open_raw": 20.90, "high_raw": 24.74, "low_raw": 20.90, "close_raw": 24.74, "pre_close_raw": 33.78, "pct": -26.76, "vol": 20000.0},
        ]
    )
    acts_xt = [{"ex_date": "2026-07-17", "cash_div_per_share": 0.5, "bonus_ratio_per_share": 0.48, "allot_ratio_per_share": 0.0, "allot_price": 0.0}]
    cl_xt = recompute_stock_multiplicative_adjustment(df_xt, actions=acts_xt, anchor_latest_one=True)
    assert cl_xt.loc[1, "pre_close_raw"] == 22.49
    assert cl_xt.loc[1, "pct"] == 10.00
    assert cl_xt.loc[1, "is_limit_up"] == 1
    assert cl_xt.loc[1, "streak_days"] == 1

    # 3. Rights issue (配股) ex-rights formula (000049 style)
    df_rg = pd.DataFrame(
        [
            {"trade_date": "2023-11-29", "code": "000049", "board": "sz_main", "is_st": 0, "open_raw": 30.81, "high_raw": 31.60, "low_raw": 30.50, "close_raw": 31.54, "pre_close_raw": 30.68, "pct": 2.80, "vol": 10000.0},
            {"trade_date": "2023-12-08", "code": "000049", "board": "sz_main", "is_st": 0, "open_raw": 29.99, "high_raw": 29.99, "low_raw": 27.35, "close_raw": 27.35, "pre_close_raw": 31.54, "pct": -13.28, "vol": 20000.0},
        ]
    )
    acts_rg = [{"ex_date": "2023-12-08", "cash_div_per_share": 0.0, "bonus_ratio_per_share": 0.0, "allot_ratio_per_share": 85251672 / 299386862, "allot_price": 21.16}]
    cl_rg = recompute_stock_multiplicative_adjustment(df_rg, actions=acts_rg, anchor_latest_one=True)
    assert cl_rg.loc[1, "pre_close_raw"] == 29.24
    assert cl_rg.loc[1, "pct"] == -6.46

