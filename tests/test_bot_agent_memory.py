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

    assert len(TOOL_SCHEMAS) == 10
    names = {t["function"]["name"] for t in TOOL_SCHEMAS}
    assert {
        "get_market_regime_and_breadth",
        "get_action_card",
        "get_stock_xray",
        "compare_stocks",
        "get_stock_fundamentals",
        "get_capital_flow_and_lhb",
        "get_sector_rotation_and_leaders",
        "search_financial_news",
        "manage_portfolio_and_watchlist",
        "query_stock_knowledge",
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


def test_fast_auction_check_and_catchup_and_guardian_window():
    from datetime import datetime as dt

    from src.bot.live_guardian import _in_guardian_window
    from src.bot.quant_tools import fast_premarket_auction_check
    from src.jobs.catchup_sync import detect_missing_trade_dates

    # Fast deterministic pre-market auction check (<100ms)
    t_go, m_go = fast_premarket_auction_check("002331", 6.72, 0.14)
    assert "002331" in t_go and "GO" in m_go
    t_pass, m_pass = fast_premarket_auction_check("002331", 7.05, 0.14)
    assert "PASS" in m_pass

    # Guardian window check
    assert _in_guardian_window(dt(2026, 11, 30, 9, 45))[0] is True  # Monday 09:45
    assert _in_guardian_window(dt(2026, 11, 30, 11, 15))[0] is False  # Monday 11:15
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
    assert _is_postclose_command("盘后更新了没有？") is False
    assert _is_postclose_command("为什么重跑潜龙筛选没变") is False
    assert _is_postclose_command("可以重新跑一下潜龙吗") is False
