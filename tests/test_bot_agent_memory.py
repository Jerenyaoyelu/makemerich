from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from src.bot.knowledge_base import query_stock_knowledge
from src.bot.memory_manager import (
    build_memory_prompt_block,
    compute_effective_score,
    ensure_seed_memories,
    is_ephemeral_market_fact,
    manual_add_memory,
    manual_forget_memory,
    run_memory_consolidation,
)
from src.bot.quant_tools import TOOL_SCHEMAS, execute_tool_call
from src.collectors.em_fundamentals import classify_lhb_seat
from src.infra.storage import OpsDB


def test_memory_ephemeral_filter_and_decay_and_ttl(tmp_path: Path):
    db = OpsDB(db_path=tmp_path / "test_ops.db")
    ensure_seed_memories(db)

    # Seed profile must exist and never decay (includes both style & Main-Board permission rule)
    prefs = db.list_active_memories(category="USER_PREF")
    assert len(prefs) == 2
    joined = " ".join(prefs["content"].tolist())
    assert "短线" in joined and "长线" in joined and "沪深主板" in joined

    # Ephemeral market snapshots MUST be blocked
    assert is_ephemeral_market_fact("今天皖通科技3连板涨停") is True
    assert is_ephemeral_market_fact("昨日两市成交额2万亿") is True
    assert is_ephemeral_market_fact("记住：我总资金15万，单票不超12%，严禁追高开>5%") is False

    # Decay ordering: USER_PREF (0 decay) > TRADE_LESSON (180d half-life) > STOCK_THESIS (15d half-life)
    now = datetime(2026, 11, 29, 12, 0, 0)
    old_ts = (now - timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
    s_pref = compute_effective_score("USER_PREF", 0.8, old_ts, 0, now=now)
    s_lesson = compute_effective_score("TRADE_LESSON", 0.8, old_ts, 0, now=now)
    s_thesis = compute_effective_score("STOCK_THESIS", 0.8, old_ts, 0, now=now)
    assert s_pref > s_lesson > s_thesis

    # Expired STOCK_THESIS must be excluded from prompt block & archived by consolidation
    expired_date = (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d")
    valid_date = (datetime.now() + timedelta(days=15)).strftime("%Y-%m-%d")
    db.add_memory_item("STOCK_THESIS", "过期旧逻辑测试", entity_code="000063", salience=0.9, valid_until=expired_date)
    db.add_memory_item("STOCK_THESIS", "中兴通讯算力服务器招标跟踪", entity_code="000063", salience=0.9, valid_until=valid_date)

    block = build_memory_prompt_block(user_query="中兴通讯怎么样", mentioned_codes=["000063"], ops=db)
    assert "中兴通讯算力服务器招标跟踪" in block
    assert "过期旧逻辑测试" not in block

    res = run_memory_consolidation(ops=db)
    assert res["expired"] == 1


def test_manual_memory_and_watchlist_crud(tmp_path: Path):
    db = OpsDB(db_path=tmp_path / "test_ops2.db")
    mid, msg = manual_add_memory("记住：我总资金12万，单票最多1.5万", ops=db)
    assert mid > 0 and "12万" in msg

    del_msg = manual_forget_memory(f"忘掉 {mid}", ops=db)
    assert f"#{mid}" in del_msg
    assert db.list_active_memories().empty

    db.upsert_watchlist("000063", name="中兴通讯", bucket="LONG", note="长线算力底仓观察")
    db.upsert_watchlist("002331", name="皖通科技", bucket="SHORT", note="短线情绪观察")
    wl = db.list_watchlist()
    assert len(wl) == 2
    db.remove_watchlist("002331")
    assert len(db.list_watchlist()) == 1


def test_lhb_classifier_and_knowledge_base_and_tool_schemas():
    assert "机构" in classify_lhb_seat("机构专用")
    assert "拉萨" in classify_lhb_seat("东方财富证券股份有限公司拉萨团结路第二证券营业部")
    assert "量化" in classify_lhb_seat("华鑫证券有限责任公司上海分公司")
    assert "北向" in classify_lhb_seat("深股通专用")

    kb1 = query_stock_knowledge("集合竞价和严重异动规则")
    assert "09:20–09:25" in kb1 and "100%" in kb1
    kb2 = query_stock_knowledge("长线估值排雷和红线")
    assert "商誉" in kb2 and "估值" in kb2
    kb3 = query_stock_knowledge("封单比5%陷阱与潜龙分")
    assert "0.735" in kb3

    assert len(TOOL_SCHEMAS) == 17
    names = {t["function"]["name"] for t in TOOL_SCHEMAS}
    assert {
        "get_market_regime_and_breadth",
        "get_action_card",
        "get_reversal_candidates",
        "get_second_wave_pool",
        "get_rps_trend_candidates",
        "screen_long_term_stocks",
        "screen_full_market_stocks",
        "get_stock_xray",
        "compare_stocks",
        "get_stock_fundamentals",
        "get_capital_flow_and_lhb",
        "get_sector_rotation_and_leaders",
        "search_financial_news",
        "manage_portfolio_and_watchlist",
        "query_stock_knowledge",
        "get_crisis_stock_monitor",
        "run_ic_committee",
    } == names

    # Safe unknown tool handling
    assert "未知工具" in execute_tool_call("non_existent_tool", {})

    # Feishu Card JSON 2.0 markdown formatting & footer split
    from src.infra.notifier import build_feishu_card_v2

    card = build_feishu_card_v2(
        "测试标题",
        "##一、标题\n|A|B|\n|---|---|\n|1|2|\n\n---\n*🤖 模型：`deepseek-v4-1-flash-261017`*",
    )
    assert card["schema"] == "2.0"
    assert card["body"]["elements"][0]["tag"] == "markdown"
    assert "## 一、标题" in card["body"]["elements"][0]["content"]
    assert any(e["tag"] == "hr" for e in card["body"]["elements"])

    # Exit engine TRACK1_SIM & LONG_CORE isolation
    from src.strategy.exit_engine import evaluate_live_position_exit

    adv_sim = evaluate_live_position_exit(
        {"code": "002331", "track": "TRACK1_SIM", "entry_price": 6.50},
        {"close_raw": 6.60, "is_limit_up": 0, "is_limit_down": 0},
        ma5=6.30,
    )
    assert adv_sim.action == "SELL_INTRADAY_WEAK"

    adv_long = evaluate_live_position_exit(
        {"code": "000063", "track": "LONG_CORE", "entry_price": 27.00},
        {"close_raw": 25.00, "is_limit_up": 0, "is_limit_down": 0},
        ma5=26.50,
    )
    assert adv_long.action == "HOLD_LONG"


def test_fast_auction_check_and_catchup_and_guardian_window(tmp_path: Path, monkeypatch):
    from datetime import datetime as dt

    from src.bot import quant_tools as qt
    from src.bot.live_guardian import _in_guardian_window
    from src.bot.quant_tools import fast_premarket_auction_check
    from src.jobs.catchup_sync import detect_missing_trade_dates

    # Fast deterministic pre-market auction check (<100ms) using isolated OpsDB signal
    sig_db = OpsDB(db_path=tmp_path / "sig_ops.db")
    sig_db.execute(
        """
        INSERT INTO daily_signals (
            trade_date, code, name, track, role, stage, main_theme, capital_score, price_raw,
            open_min_px, open_max_px, auc_amt_min_yi, auc_amt_max_yi, created_at
        ) VALUES ('2026-11-27', '002651', '利君股份', 'TRACK1_RELAY', 'SPACE_LEADER', '4板(换手)', '军工航空', 6.5, 6.45, 6.60, 6.85, 0.12, 0.60, '2026-11-27 16:00:00')
        """
    )
    monkeypatch.setattr(qt, "OpsDB", lambda: sig_db)
    t_go, m_go = fast_premarket_auction_check("002651", 6.72, 0.14)
    assert "002651" in t_go and "GO" in m_go
    t_pass, m_pass = fast_premarket_auction_check("002651", 7.05, 0.14)
    assert "PASS" in m_pass and "买入止损" not in m_pass
    t_bad, m_bad = fast_premarket_auction_check("002651", 15.00, 0.14)
    assert "异常" in m_bad or "核对" in m_bad or "涨停板" in m_bad

    # Guardian window check (full A-share trading hours: 09:25-11:32 & 13:00-14:58 weekdays)
    assert _in_guardian_window(dt(2026, 11, 30, 9, 45))[0] is True  # Monday 09:45
    assert _in_guardian_window(dt(2026, 11, 30, 11, 15))[0] is True  # Monday 11:15 (morning session active!)
    assert _in_guardian_window(dt(2026, 11, 30, 12, 15))[0] is False  # Monday 12:15 (lunch break)
    assert _in_guardian_window(dt(2026, 11, 30, 13, 30))[0] is True  # Monday 13:30 (afternoon session active!)
    assert _in_guardian_window(dt(2026, 11, 30, 14, 48))[0] is True  # Monday 14:48
    assert _in_guardian_window(dt(2026, 11, 29, 9, 45))[0] is False  # Sunday

    # Gap detection works cleanly on local warehouse
    gap = detect_missing_trade_dates(lookback_days=5, refresh_index=False)
    assert gap["latest_index_date"] != ""
    assert gap["latest_bars_date"] != ""


def test_prediction_auto_grading_and_time_machine_sampling(tmp_path: Path):
    from src.bot.prediction_tracker import format_prediction_scorecard_markdown, grade_pending_predictions
    from src.eval.pit_time_machine import select_stratified_eval_dates

    # Test auto-grading against a known historical trade_date in local daily_bars
    db = OpsDB(db_path=tmp_path / "pred_ops.db")
    db.execute(
        """
        INSERT INTO bot_predictions (chat_id, pred_date, code, name, verdict, confidence, base_price, rationale, model, created_at)
        VALUES ('c1', '2026-10-15', '000063', '中兴通讯', 'BULL', 0.8, 30.0, '测试样本', 'test', '2026-10-15 16:00:00')
        """
    )
    res = grade_pending_predictions(ops=db)
    assert res["graded"] == 1
    row = db.query_df("SELECT * FROM bot_predictions WHERE code = '000063'").iloc[0]
    assert row["t1_buyable"] in (0, 1)
    assert row["ret_t3"] is not None and row["ret_t5"] is not None
    md = format_prediction_scorecard_markdown(ops=db)
    assert "000063" in md and "看多关注" in md

    # Test stratified historical date selection
    dates = select_stratified_eval_dates(n_dates=12, seed=42)
    assert len(dates) == 12
    assert len({d["trade_date"] for d in dates}) == 12

    # Test natural imperative post-close command matcher (accepts clear imperatives, blocks questions!)
    from src.bot.feishu_ai_bot import _is_postclose_command

    assert _is_postclose_command("立刻跑盘后") is True
    assert _is_postclose_command("重新跑一下潜龙股筛选") is True
    assert _is_postclose_command("帮我重跑一下潜龙") is True
    assert _is_postclose_command("请帮我重跑一下潜龙") is True
    assert _is_postclose_command("盘后更新了没有？") is False
    assert _is_postclose_command("为什么重跑潜龙筛选没变") is False
    assert _is_postclose_command("可以重新跑一下潜龙吗") is False


def test_audit_regressions_bot_and_funnel(tmp_path: Path, monkeypatch):
    """Regression suite for P0/P1 findings from the 3-agent stress audit."""
    import pandas as pd

    from src.bot import quant_tools as qt
    from src.bot.feishu_ai_bot import (
        FeishuAIBotRunner,
        _DSML_LEAK_RE,
        _FAST_AUCTION_RE,
        _choose_card_title,
    )
    from src.collectors.em_announcements import classify_announcement_title
    from src.features.theme_cluster import cluster_daily_themes
    from src.strategy.funnel import build_daily_action_card

    # 1) P0-1: Double-bar DSML tag detection
    assert _DSML_LEAK_RE.search("<｜｜DSML｜｜ calls> foo") is not None
    assert _DSML_LEAK_RE.search("<｜DSML｜invoke name='get_stock_xray'>") is not None
    assert _DSML_LEAK_RE.search("正常中文分析结论") is None

    # 2) P0-2: Partial update_position via execute_tool_call MUST preserve track/account_type/pos_pct!
    test_db = OpsDB(db_path=tmp_path / "port_ops.db")
    monkeypatch.setattr(qt, "OpsDB", lambda: test_db)
    monkeypatch.setattr(qt, "_resolve_single_stock", lambda s: ("000063", "中兴通讯", False))

    r_open = qt.execute_tool_call(
        "manage_portfolio_and_watchlist",
        {
            "action": "open_position",
            "stock": "000063",
            "track": "LONG_CORE",
            "price": 28.64,
            "shares": 400,
            "pos_pct": 44,  # integer percent auto-normalized to 0.44
            "note": "长线底仓初始建仓",
        },
    )
    assert "LONG_CORE" in r_open and "44%" in r_open
    row0 = test_db.query_df("SELECT * FROM positions WHERE code = '000063'").iloc[0]
    assert row0["track"] == "LONG_CORE"
    assert row0["account_type"] == "LONG_CORE"
    assert abs(float(row0["pos_pct"]) - 0.44) < 1e-6
    assert row0["review_note"] == "长线底仓初始建仓"

    # Partial update: ONLY shares provided -> preserves track/account_type & recalculates pos_pct accurately!
    r_upd = qt.execute_tool_call(
        "manage_portfolio_and_watchlist",
        {"action": "update_position", "stock": "000063", "shares": 500},
    )
    assert "LONG_CORE" in r_upd and "500" in r_upd
    row1 = test_db.query_df("SELECT * FROM positions WHERE code = '000063'").iloc[0]
    assert row1["track"] == "LONG_CORE"
    assert row1["account_type"] == "LONG_CORE"
    assert int(row1["shares"]) == 500
    assert abs(float(row1["pos_pct"]) - round(500 * 28.64 / 25000.0, 4)) < 1e-4
    # Note-only partial update preserves pos_pct unchanged
    r_upd2 = qt.execute_tool_call(
        "manage_portfolio_and_watchlist",
        {"action": "update_position", "stock": "000063", "note": "仅更新纪律备注"},
    )
    assert "LONG_CORE" in r_upd2
    row2 = test_db.query_df("SELECT * FROM positions WHERE code = '000063'").iloc[0]
    assert abs(float(row2["pos_pct"]) - float(row1["pos_pct"])) < 1e-6

    # 3) Fast auction regex supports 万 / 万元 and shares fast-path detection
    m = _FAST_AUCTION_RE.match("竞价 002331 6.72 1400万")
    assert m is not None and m.group(1) == "002331" and m.group(4) == "万"
    assert FeishuAIBotRunner._is_instant_local_command(None, "竞价 002331 6.72 1400万") is True

    # Card title prioritizes stock diagnosis over portfolio keywords
    assert "诊断" in _choose_card_title(["manage_portfolio_and_watchlist", "get_stock_xray"], "中兴通讯400股现在值得加仓吗")

    # 4) Announcement noise exclusion & serious negative veto
    from src.collectors.em_announcements import SERIOUS_NEG_PATTERN

    pos_lvl, is_noise, is_neg = classify_announcement_title("关于收购报告书之2026年第三季度持续督导意见")
    assert pos_lvl == "NONE" and is_noise == 1 and is_neg == 0
    pos_lvl2, is_noise2, is_neg2 = classify_announcement_title("关于筹划公司控制权拟发生变更的停牌公告")
    assert pos_lvl2 == "L1_CONTROL_CHANGE" and is_noise2 == 0 and is_neg2 == 0
    _, _, is_neg3 = classify_announcement_title("关于收到中国证监会立案告知书暨退市风险提示公告")
    assert is_neg3 == 1 and SERIOUS_NEG_PATTERN.search("关于收到中国证监会立案告知书暨退市风险提示公告") is not None

    # 5) Theme clustering: no fake 1-board SPACE_LEADER; isolated theme_cnt <= 2 becomes SOLO
    pool = pd.DataFrame(
        [
            {"code": "002651", "name": "利君股份", "board": "main", "raw_reason": "航空航天+工业母机", "high_days": "4天4板", "order_amount": 3e8, "first_time": "09:30:00", "amount": 5e8},
            {"code": "002001", "name": "航天甲", "board": "main", "raw_reason": "航空航天", "high_days": "2天2板", "order_amount": 1e8, "first_time": "09:35:00", "amount": 3e8},
            {"code": "002002", "name": "航天乙", "board": "main", "raw_reason": "航空航天", "high_days": "首板", "order_amount": 1e8, "first_time": "09:40:00", "amount": 3e8},
            {"code": "002003", "name": "航天丙", "board": "main", "raw_reason": "航空航天", "high_days": "首板", "order_amount": 1e8, "first_time": "09:45:00", "amount": 3e8},
            {"code": "600999", "name": "孤狼股", "board": "main", "raw_reason": "三季报增长+冷门小众", "high_days": "首板", "order_amount": 1e8, "first_time": "10:00:00", "amount": 2e8},
        ]
    )
    clustered, _ = cluster_daily_themes(pool, float_map={"002651": 60.0, "600999": 15.0})
    r_dragon = clustered[clustered["code"] == "002651"].iloc[0]
    r_solo = clustered[clustered["code"] == "600999"].iloc[0]
    assert r_dragon["role"] == "SPACE_LEADER" and int(r_dragon["theme_cnt"]) >= 4
    assert r_solo["role"] == "SOLO"

    # 6) Funnel hard-vetoes isolated 1-board SOLO and selects true mainline SPACE_LEADER
    cands_df = pd.DataFrame(
        [
            {
                "code": "600999",
                "name": "孤狼股",
                "track": "TRACK1_RELAY",
                "role": "SOLO",
                "boards": 1,
                "theme_cnt": 1,
                "theme_tier": "SOLO",
                "capital_score": 8.0,
                "pit_free_yi": 15.0,
                "neg_flag": 0,
                "reg_status": "GREEN",
                "boards_left": 5.0,
                "close_raw": 10.0,
                "amount": 2e8,
                "catalyst_tag": "NONE",
                "main_theme": "冷门小众",
            },
            {
                "code": "002651",
                "name": "利君股份",
                "track": "TRACK1_RELAY",
                "role": "SPACE_LEADER",
                "boards": 4,
                "theme_cnt": 5,
                "theme_tier": "MAINLINE",
                "capital_score": 4.0,
                "pit_free_yi": 60.0,
                "neg_flag": 0,
                "reg_status": "GREEN",
                "boards_left": 4.0,
                "close_raw": 12.0,
                "amount": 6e8,
                "catalyst_tag": "NONE",
                "main_theme": "军工航空",
            },
        ]
    )
    card_df = build_daily_action_card(
        "2026-11-27",
        cands_df,
        {"state": "S2_ACCELERATE", "track1_cap": 0.30, "track2_cap": 0.30},
    )
    assert list(card_df["code"]) == ["002651"]


def test_intraday_freshness_dual_track_and_parquet_guard(tmp_path, monkeypatch):
    """Regression tests for BUG-1201-A/B (intraday freshness & live sector limit-ups) and indices.parquet corruption guard."""
    import pandas as pd
    import pytest

    from src.bot import quant_tools as qt
    from src.infra.storage import write_parquet_atomic

    # 1) write_parquet_atomic must refuse 0-column empty DataFrames so existing parquet is never corrupted
    target_pq = tmp_path / "indices.parquet"
    with pytest.raises(ValueError, match="schema-less"):
        write_parquet_atomic(pd.DataFrame(), target_pq)
    assert not target_pq.exists()

    # 2) Intraday real-time Shenwan industry limit-up stats & Track B meltdown sentiment
    mock_rows = [
        {"code": "000063", "name": "中兴通讯", "board": "sz_main", "is_st": 0, "industry": "通信设备", "close_raw": 27.80, "pre_close_raw": 28.18, "pct": -1.35, "amount": 5e8},
        {"code": "002001", "name": "通信甲", "board": "sz_main", "is_st": 0, "industry": "通信设备", "close_raw": 11.00, "pre_close_raw": 10.00, "pct": 10.00, "amount": 3e8},
        {"code": "600001", "name": "通信乙", "board": "sh_main", "is_st": 0, "industry": "通信设备", "close_raw": 22.00, "pre_close_raw": 20.00, "pct": 10.00, "amount": 2e8},
        {"code": "300001", "name": "通信创", "board": "gem", "is_st": 0, "industry": "通信设备", "close_raw": 12.00, "pre_close_raw": 10.00, "pct": 20.00, "amount": 4e8},
        {"code": "002999", "name": "ST通信", "board": "sz_main", "is_st": 1, "industry": "通信设备", "close_raw": 5.25, "pre_close_raw": 5.00, "pct": 5.00, "amount": 1e7},
    ]
    # Add 3800 declining stocks to trigger Track B meltdown warning
    for i in range(100, 3905):
        mock_rows.append(
            {
                "code": f"60{i:04d}",
                "name": f"跌股{i}",
                "board": "sh_main",
                "is_st": 0,
                "industry": "半导体",
                "close_raw": 9.80,
                "pre_close_raw": 10.00,
                "pct": -2.00,
                "amount": 1e7,
            }
        )
    mock_snap = pd.DataFrame(mock_rows)
    stats = qt._compute_snapshot_breadth_and_industries(mock_snap)
    assert stats["lu_main_non_st"] == 2  # ST excluded, gem excluded
    assert stats["lu_all"] == 3  # 2 main + 1 gem, ST excluded
    assert "盘中退潮" in stats["intraday_sentiment"]
    comm_row = stats["ind_lu_df"][stats["ind_lu_df"]["industry"] == "通信设备"].iloc[0]
    assert int(comm_row["lu_main_cnt"]) == 2
    assert int(comm_row["lu_all_cnt"]) == 3

    # 3) Intraday get_sector_rotation_and_leaders_context shows live Shenwan count (2) & fences T-1 as intraday_available=false
    monkeypatch.setattr(qt, "_is_trading_hours", lambda now=None: True)
    monkeypatch.setattr(qt, "_get_live_session_meta", lambda now=None: (True, "INTRADAY", "盘中交易", False))
    monkeypatch.setattr(
        qt,
        "_get_live_market_snapshot_bundle",
        lambda latest_td=None, force_fresh=False: (mock_snap, "2026-12-01 10:02:00", "INTRADAY", False),
    )
    monkeypatch.setattr(qt, "_get_live_ths_intraday_pool", lambda td: (pd.DataFrame(), ""))
    sec_out = qt.get_sector_rotation_and_leaders_context(theme_keyword="通信")
    assert "session_status=INTRADAY" in sec_out
    assert "今日盘中主板实时涨停 **2** 家" in sec_out
    assert "申万行业" in sec_out

    # 4) Intraday get_capital_flow_and_lhb_context flags T-1 capital flow & LHB as intraday_available=false
    monkeypatch.setattr(qt, "_resolve_single_stock", lambda s: ("000063", "中兴通讯", False))
    monkeypatch.setattr(
        qt,
        "fetch_capital_flow",
        lambda c, days=5: {
            "code": c,
            "sum_main_yi": 1.46,
            "sum_super_yi": 1.90,
            "days": [{"date": "2026-11-30", "close": 28.18, "pct": 3.03, "main_yi": 1.87, "main_ratio_pct": 6.1, "super_yi": 1.49}],
        },
    )
    monkeypatch.setattr(
        qt,
        "fetch_stock_lhb_seats",
        lambda c: {
            "code": c,
            "latest_date": "2026-11-30",
            "buys": [{"tag": "🐉知名游资", "dept": "测试营业部", "buy_wan": 1000, "sell_wan": 0, "net_wan": 1000}],
            "sells": [],
            "seat_summary": "常规游资/营业部博弈格局",
        },
    )
    flow_out = qt.get_capital_flow_and_lhb_context("000063")
    assert "session_status=INTRADAY" in flow_out
    assert "intraday_available=false" in flow_out
    assert "不含今日盘中分单" in flow_out
    assert "仅盘后18:00+公布" in flow_out


def test_midday_live_snapshot_short_swing_and_feishu_post_parser(monkeypatch):
    """Regression tests for 2026-12-02 audit fixes: midday live snapshot, SHORT_SWING exit, and Feishu post images."""
    from datetime import datetime
    from src.bot.feishu_ai_bot import FeishuAIBotRunner
    from src.bot.quant_tools import _get_live_session_meta, _is_trading_hours
    from src.strategy.exit_engine import evaluate_live_position_exit

    monkeypatch.setattr("src.bot.live_guardian.is_today_a_share_trading_day", lambda now=None: True)
    assert _is_trading_hours(datetime(2026, 12, 2, 11, 42)) is True
    is_l, st, _, early = _get_live_session_meta(datetime(2026, 12, 2, 11, 42))
    assert is_l and st == "MIDDAY_BREAK" and not early
    is_l2, st2, _, early2 = _get_live_session_meta(datetime(2026, 12, 2, 9, 27))
    assert is_l2 and st2 == "INTRADAY" and early2 is True

    adv = evaluate_live_position_exit(
        {"code": "601138", "track": "SHORT_SWING", "entry_price": 44.77, "entry_date": "2026-12-02"},
        {"close_raw": 44.46, "is_limit_up": 0, "is_limit_down": 0},
        now=datetime(2026, 12, 3, 14, 0, 0),
    )
    assert adv.action == "HOLD_SHORT_SWING"

    txt, imgs = FeishuAIBotRunner._extract_post_text_and_images(
        {
            "title": "盘口截图",
            "content": [[{"tag": "text", "text": "看看工业富联"}, {"tag": "img", "image_key": "img_abc"}]],
        }
    )
    assert "看看工业富联" in txt and imgs == ["img_abc"]

    # P1-3 & P2-5: non-dict content, empty zh_cn fallback to en_us, and inline space preservation
    assert FeishuAIBotRunner._extract_post_text_and_images(None) == ("", [])
    assert FeishuAIBotRunner._extract_post_text_and_images(["bad"]) == ("", [])
    txt2, imgs2 = FeishuAIBotRunner._extract_post_text_and_images(
        {
            "zh_cn": {},
            "en_us": {
                "title": "Check",
                "content": [[{"tag": "text", "text": "PE "}, {"tag": "text", "text": "15.2"}, {"tag": "img", "image_key": "k2"}]],
            },
        }
    )
    assert "PE 15.2" in txt2 and imgs2 == ["k2"]

    # P2-2: sender-isolated image cache & consume-once semantics
    FeishuAIBotRunner._cache_recent_image("chat_test", "user_A", "m1", "k_a1")
    FeishuAIBotRunner._cache_recent_image("chat_test", "user_B", "m2", "k_b1")
    assert FeishuAIBotRunner._pop_recent_images("chat_test", "user_A") == [("m1", "k_a1")]
    assert FeishuAIBotRunner._pop_recent_images("chat_test", "user_A") == []  # consumed once!
    assert FeishuAIBotRunner._pop_recent_images("chat_test", "user_B") == [("m2", "k_b1")]


def test_p1_second_wave_auction_guard_and_nan_safety(monkeypatch):
    """Regression tests for P1-1 (09:26 call auction must NOT false-trigger READY_WATCH) & P1-2 (NaN safety)."""
    from datetime import datetime
    import numpy as np
    import pandas as pd
    from src.strategy import second_wave as sw

    dates = ["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02"]
    bars = pd.DataFrame(
        {
            "trade_date": dates,
            "name": ["测试妖股"] * 7,
            "open_raw": [10, 11, 12, 13, 13.5, 13.0, 13.2],
            "high_raw": [11, 12.1, 13.3, 14.6, 14.2, 13.6, 13.8],
            "low_raw": [9.8, 10.9, 11.9, 12.9, 12.8, 12.5, 12.9],
            "close_raw": [11.0, 12.1, 13.31, 14.64, 13.2, 13.0, 13.5],
            "adj_factor": [1.0, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0],
            "amount": [5e8, 6e8, 8e8, 30e8, 28e8, 25e8, 24e8],
            "turnover": [10.0] * 7,
            "is_limit_up": [1, 1, 1, 1, 0, np.nan, 0],
            "streak_days": [1, 2, 3, 4, 0, np.nan, 0],
            "industry": ["电子"] * 7,
        }
    )

    class _FakeWH:
        def has_table(self, name):
            return name == "daily_bars"

        def query(self, sql, params=None):
            return bars.copy()

    class _FakeOps:
        def list_watchlist(self):
            return pd.DataFrame([{"code": "002242", "name": "测试妖股", "bucket": "SHORT", "note": "轨四二波池"}])

    import src.collectors.auction_quote as aq

    monkeypatch.setattr(
        aq,
        "fetch_auction_batch",
        lambda codes: pd.DataFrame([{"code": "002242", "last_px": 13.7, "pre_close": 13.5, "auc_amt_yi": 0.45}]),
    )
    items = sw.evaluate_second_wave_pool(
        ops=_FakeOps(),
        wh=_FakeWH(),
        include_live_quotes=True,
        auto_discover=False,
        now=datetime(2026, 12, 3, 9, 26),
    )
    assert len(items) == 1
    assert items[0]["stage_code"] == "WINDOW_WAIT"
    assert items[0]["shrink_pct"] > 50.0  # uses prior-day full turnover (24/30=80%), NOT 0.45/30=1.5%!


def test_cyq_chip_distribution_and_track5_exit_and_buy_critic_trigger():
    """Unit tests for CYQ chip distribution, TRACK5_QUIET_TREND exit rule, and Bear Critic trigger regex."""
    import pandas as pd
    from src.bot.feishu_ai_bot import _BUY_DECISION_RE
    from src.features.chip_distribution import compute_chip_distribution
    from src.strategy.exit_engine import evaluate_live_position_exit

    bars = pd.DataFrame(
        {
            "high_raw": [10.5 + 0.1 * i for i in range(30)],
            "low_raw": [9.8 + 0.1 * i for i in range(30)],
            "close_raw": [10.1 + 0.1 * i for i in range(30)],
            "adj_factor": [1.0] * 30,
            "turnover": [2.5] * 30,
        }
    )
    chip = compute_chip_distribution(bars, current_price=12.8)
    assert 0.0 <= chip["profit_ratio_pct"] <= 100.0
    assert chip["avg_cost"] > 0 and chip["cost_90_low"] <= chip["cost_90_high"]

    adv_hold = evaluate_live_position_exit(
        {"code": "000598", "track": "TRACK5_QUIET_TREND", "entry_price": 7.38, "entry_date": "2026-12-02"},
        {"close_raw": 6.75, "is_limit_up": 0, "is_limit_down": 0},  # -8.5% still holds under 7-year -10% wide stop!
    )
    assert adv_hold.action == "HOLD_QUIET_TREND"
    adv_stop = evaluate_live_position_exit(
        {"code": "000598", "track": "TRACK5_QUIET_TREND", "entry_price": 7.38, "entry_date": "2026-12-02"},
        {"close_raw": 6.60, "is_limit_up": 0, "is_limit_down": 0},  # -10.57% triggers -10% hard stop!
    )
    assert adv_stop.action == "SELL_STOP_LOSS"

    assert _BUY_DECISION_RE.search("拓维信息明天能不能买一手？") is not None
    assert _BUY_DECISION_RE.search("帮我看看今天大盘情绪") is None


def test_uat_p0_p1_p2_regression_suite(tmp_path, monkeypatch):
    """Comprehensive regression tests for all 5 P0 + 4 P1 + 1 P2 fixes from the 5+1 multi-persona UAT."""
    from datetime import datetime
    import pandas as pd

    from src.bot.feishu_ai_bot import _BUY_DECISION_RE, route_and_answer
    from src.bot.live_guardian import compute_account_cash_summary
    from src.bot.quant_tools import get_non_mainboard_warning
    from src.infra.storage import OpsDB
    from src.strategy.market_screener import build_safe_industry_mask
    from src.strategy import second_wave as sw

    # 1) P0-1: second_wave must exclude limit-down lockup crash from healthy shrink AND veto negative announcements
    dates = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02"]
    crash_bars = pd.DataFrame(
        {
            "trade_date": dates,
            "name": ["克来测试"] * 8,
            "board": ["sh_main"] * 8,
            "open_raw": [10, 11, 12, 13, 14.5, 13.0, 11.7, 12.2],
            "high_raw": [11, 12.1, 13.3, 14.6, 15.0, 13.1, 11.9, 13.4],
            "low_raw": [9.8, 10.9, 11.9, 12.9, 13.2, 11.88, 11.5, 12.0],
            "close_raw": [11.0, 12.1, 13.31, 14.64, 13.20, 11.88, 11.80, 13.05],
            "adj_factor": [1.0] * 8,
            "pct": [10.0, 10.0, 10.0, 10.0, -9.84, -10.00, -0.67, 10.59],
            "amount": [5e8, 6e8, 8e8, 20e8, 18e8, 1.5e8, 12e8, 22e8],  # T+2 limit-down 1.5e8 is FAKE shrink!
            "turnover": [10.0] * 8,
            "is_limit_up": [1, 1, 1, 1, 0, 0, 0, 0],
            "streak_days": [1, 2, 3, 4, 0, 0, 0, 0],
            "industry": ["专用设备"] * 8,
        }
    )

    class _FakeWHCrash:
        def has_table(self, name):
            return name in ("daily_bars", "announcements")

        def query(self, sql, params=None):
            if "FROM announcements" in sql:
                return pd.DataFrame([{"code": "603960", "publish_ts": "2026-11-26 18:00:00", "title": "关于股票交易异常波动的监管工作函"}])
            if "GROUP BY industry" in sql:
                return pd.DataFrame([{"industry": "专用设备", "cnt": 3}])
            return crash_bars.copy()

    class _FakeOpsCrash:
        def list_watchlist(self):
            return pd.DataFrame([{"code": "603960", "name": "克来测试", "bucket": "SHORT", "note": "轨四二波池"}])

    res_veto = sw.evaluate_second_wave_pool(
        ops=_FakeOpsCrash(),
        wh=_FakeWHCrash(),
        include_live_quotes=False,
        auto_discover=False,
        now=datetime(2026, 12, 2, 20, 0),
    )
    assert len(res_veto) == 1
    assert res_veto[0]["stage_code"] == "VETOED"  # Negative regulatory inquiry vetoes immediately!
    assert res_veto[0]["min_recent_shrink_pct"] >= 50.0  # Limit-down 1.5e8 MUST NOT count as 7.5% shrink!

    # 2) P1-1: build_safe_industry_mask handles multi-industry OR delimiters, L1 aliases, and regex metacharacters
    s_ind = pd.Series(["通信设备", "通信服务", "半导体", "消费电子", "航运港口", "商业银行"])
    m_multi = build_safe_industry_mask(s_ind, "通信或电子")
    assert list(m_multi) == [True, True, True, True, False, False]
    m_meta = build_safe_industry_mask(s_ind, "C++(test)[bad")
    assert int(m_meta.sum()) == 0  # Zero crash on invalid regex chars!

    # 3) P0-5: Unified cash & in-flight remaining short-term budget accounting
    ops_tmp = OpsDB(tmp_path / "ops_budget.db")
    ops_tmp.execute(
        "INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at) "
        "VALUES ('000063', '中兴通讯', 'LONG_CORE', 'LONG_CORE', '2026-11-20', 28.64, 400, 0.44, 'OPEN', '2026-12-02 10:00:00')"
    )
    ops_tmp.execute(
        "INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at) "
        "VALUES ('601138', '工业富联', 'SHORT_SWING', 'LIVE_SHORT', '2026-12-02', 44.77, 100, 0.18, 'OPEN', '2026-12-02 10:00:00')"
    )
    ops_tmp.execute(
        "INSERT INTO regime_history (trade_date, state, track1_cap, track2_cap) VALUES ('2026-12-02', 'S1_ICE_SWITCH', 0.25, 0.20)"
    )
    ci = compute_account_cash_summary(ops_tmp)
    assert round(ci["avail_cash_yuan"]) == 9067
    assert round(ci["remaining_short_budget_yuan"]) == 1773
    assert round(ci["released_short_budget_yuan"]) == 6250

    # 4) P0-4: Broadened _BUY_DECISION_RE catches previously missed buy/add-on/screen phrasings
    for phrase in [
        "这票能直接买吗",
        "工业富联低开43.70能不能补一手做T",
        "全市场帮我扫启动票",
        "九阳股份明天抢跑赌二波",
        "中兴通讯适合长线底仓加仓吗",
    ]:
        assert _BUY_DECISION_RE.search(phrase) is not None, f"Failed to match: {phrase}"

    # 5) P1-3: Non-Main-Board (300/688/BSE) hard permission intercept fires instantly without LLM
    assert "创业板" in get_non_mainboard_warning("300308")
    assert "科创板" in get_non_mainboard_warning("688981")
    assert get_non_mainboard_warning("000063") == ""
    monkeypatch.setattr("src.bot.feishu_ai_bot.resolve_stock_code_from_text", lambda t: ("300308", False))
    title, md = route_and_answer(
        "300308 中际旭创明天能直接买一手吗？",
        persist_history=False,
        run_bg_memory=False,
    )
    assert "权限硬拦截" in title
    assert "❌" in md and "创业板" in md


def test_20261203_live_audit_optimizations(tmp_path, monkeypatch):
    """Regression tests for all 2026-12-03 live trading audit fixes."""
    import pandas as pd

    from src.bot import quant_tools as qt
    from src.bot.memory_manager import build_memory_prompt_block
    from src.infra.storage import OpsDB
    from src.strategy.auction_rules import evaluate_auction_0925

    ops_tmp = OpsDB(tmp_path / "ops_1203.db")
    monkeypatch.setattr(qt, "OpsDB", lambda: ops_tmp)
    monkeypatch.setattr(qt, "_resolve_single_stock", lambda s: (s if s.isdigit() else "600540", "测试股", False))

    # 1) open_position auto-computes pos_pct from shares * price / 25000 when pos_pct omitted
    out_open = qt.manage_portfolio_and_watchlist_context(
        action="open_position",
        stock="600540",
        price=4.13,
        shares=1100,
        track="SHORT_SWING",
        account_type="LIVE_SHORT",
    )
    assert "18%" in out_open
    pos_row = ops_tmp.query_df("SELECT pos_pct FROM positions WHERE code = '600540' AND status = 'OPEN'").iloc[0]
    assert abs(float(pos_row["pos_pct"]) - 0.1817) < 0.002

    # 2) update_price_alert atomically edits an alert without deleting it
    aid = ops_tmp.add_price_alert("000063", 28.60, "GTE", "TAKE_PROFIT", "旧备注", name="中兴通讯")
    out_upd = qt.manage_portfolio_and_watchlist_context(
        action="update_price_alert",
        alert_id=aid,
        alert_type="REDUCE",
        note="压力位减100股(非回本止盈)",
    )
    assert "原子更新" in out_upd
    al_after = ops_tmp.query_df("SELECT alert_type, trigger_px, action_text, status FROM price_alerts WHERE alert_id = ?", (aid,)).iloc[0]
    assert al_after["alert_type"] == "REDUCE" and abs(float(al_after["trigger_px"]) - 28.60) < 1e-6
    assert "压力位减100股" in al_after["action_text"] and al_after["status"] == "ACTIVE"

    # 3) reduce_position reports broker diluted cost
    qt.manage_portfolio_and_watchlist_context(
        action="open_position", stock="000063", price=28.64, shares=400, track="LONG_CORE", account_type="LONG_CORE"
    )
    out_red = qt.manage_portfolio_and_watchlist_context(
        action="reduce_position", stock="000063", price=27.72, shares=200, note="减半"
    )
    assert "29.560" in out_red and "摊薄成本" in out_red

    # 4) close_position auto-archives STOCK_THESIS memories AND deletes orphan holding alerts
    ops_tmp.add_price_alert("600540", 3.96, "LTE", "STOP_LOSS", "止损", name="测试股")
    ops_tmp.execute(
        "INSERT INTO bot_memory_items (chat_id, category, entity_code, content, salience, status, source, created_at, updated_at) "
        "VALUES ('c1', 'STOCK_THESIS', '600540', '持仓新增：600540 测试', 0.8, 'active', 'position_sync', '2026-12-03 10:00:00', '2026-12-03 10:00:00')"
    )
    out_close = qt.manage_portfolio_and_watchlist_context(action="close_position", stock="600540", price=4.09, note="平仓")
    assert "已自动归档旧持仓记忆" in out_close and "已自动清理该股旧持仓提醒" in out_close
    assert ops_tmp.query_df("SELECT * FROM price_alerts WHERE code = '600540' AND status = 'ACTIVE'").empty
    assert ops_tmp.query_df("SELECT * FROM bot_memory_items WHERE entity_code = '600540' AND status = 'active'").empty

    # 5) build_memory_prompt_block also suppresses any lingering position_sync memory for closed codes
    ops_tmp.execute(
        "INSERT INTO bot_memory_items (chat_id, category, entity_code, content, salience, status, source, created_at, updated_at) "
        "VALUES ('c1', 'STOCK_THESIS', '601138', '持仓改轨同步：601138 工业富联 明日竞价<=43.88走', 0.85, 'active', 'position_sync', '2026-12-02 20:00:00', '2026-12-02 20:00:00')"
    )
    mem_blk = build_memory_prompt_block(user_query="下午还能买什么", mentioned_codes=[], ops=ops_tmp)
    assert "601138" not in mem_blk

    # 6) Pre-open empty snapshot must NOT raise KeyError('lu_all_cnt')
    empty_snap = pd.DataFrame(columns=["code", "name", "board", "is_st", "industry", "close_raw", "pre_close_raw", "pct", "amount"])
    st = qt._compute_snapshot_breadth_and_industries(empty_snap)
    assert st["valid_cnt"] == 0 and "lu_all_cnt" in st["ind_lu_df"].columns

    # 7) Tightened 09:25 auction rules reject 002331-style 1-board +7.01% / 0.12亿 thin high-open trap
    wl_df = pd.DataFrame(
        [
            {
                "code": "002331",
                "name": "皖通科技",
                "role": "MID_ACTIVE",
                "track": "TRACK1_RELAY",
                "prev_close": 7.13,
                "prev_amount": 1.30e8,
                "pit_free_yi": 20.4,
                "main_theme": "华为链",
                "is_yizi_prev": 0,
                "open_min_pct": 2.0,
                "open_max_pct": 7.5,
            },
            {
                "code": "600579",
                "name": "健康首板",
                "role": "MID_ACTIVE",
                "track": "TRACK1_RELAY",
                "prev_close": 7.00,
                "prev_amount": 2.00e8,
                "pit_free_yi": 18.0,
                "main_theme": "华为链",
                "is_yizi_prev": 0,
                "open_min_pct": 2.0,
                "open_max_pct": 7.5,
            },
        ]
    )
    q_df = pd.DataFrame(
        [
            {"code": "002331", "open_px": 7.63, "pre_close": 7.13, "open_pct": 7.01, "auc_amt_yi": 0.1208},
            {"code": "600579", "open_px": 7.28, "pre_close": 7.00, "open_pct": 4.00, "auc_amt_yi": 0.22},
        ]
    )
    dec = evaluate_auction_0925("2026-12-03", wl_df, q_df).set_index("code")
    assert dec.loc["002331", "decision"] == "PASS"
    assert "高开超限" in dec.loc["002331", "reason"] and "绝对额不足" in dec.loc["002331", "reason"]
    assert dec.loc["600579", "decision"] == "GO"
