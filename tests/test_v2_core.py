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
