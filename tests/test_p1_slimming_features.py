from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.bot import crisis_monitor as cm
from src.bot import feishu_ai_bot as bot
from src.bot import live_guardian as lg
from src.bot import quant_tools as qt
from src.infra.config import load_settings
from src.infra.storage import OpsDB


def test_p1_decoupled_morning_combined_card_and_crisis_milestone_dedup(tmp_path: Path, monkeypatch):
    """P1-1: Single 09:26 morning card merges 09:25 auction decisions + holdings + crisis seal; crisis_monitor skips 09:25/11:30/14:40 spam."""
    ops = OpsDB(tmp_path / "ops_morning.db")
    today = "2026-12-19"
    ops.execute(
        """
        INSERT INTO auction_decisions (trade_date, code, name, track, open_px, open_pct, auc_amt_yi, auc_ratio, decision, reason, checked_at)
        VALUES (?, '601086', '国芳集团', 'TRACK5_QUIET_TREND', 10.20, 1.5, 0.35, 0.08, 'GO', '竞价量价健康', '2026-12-19 09:25:16')
        """,
        (today,),
    )
    cm.enable_crisis_target("002015", name="协鑫能科", ops=ops)
    fake_ob = {
        "002015": {
            "code": "002015",
            "name": "协鑫能科",
            "last_px": 9.10,
            "pre_close": 10.11,
            "open_px": 9.10,
            "high_px": 9.10,
            "low_px": 9.10,
            "pct": -9.99,
            "vol_lots": 10000,
            "amount_yi": 0.91,
            "turnover_pct": 0.5,
            "limit_up_px": 11.12,
            "limit_down_px": 9.10,
            "vwap_px": 9.10,
            "bids": [(0.0, 0)] * 5,
            "asks": [(9.10, 200000)] + [(0.0, 0)] * 4,
            "quote_ts": "20261219092530",
        }
    }
    monkeypatch.setattr(cm, "fetch_orderbook_l1", lambda codes: fake_ob)
    monkeypatch.setattr(cm, "fetch_hk_quotes", lambda codes: {})

    title, color, md = lg.build_morning_combined_card(ops=ops, now=datetime(2026, 12, 19, 9, 26, 30))
    assert "09:26 早盘作战总卡" in title
    assert color == "red"  # sealed limit-down crisis target elevates card color
    assert "601086" in md and "GO" in md
    assert "002015" in md and "跌停封死" in md

    # Verify crisis_monitor no longer emits redundant 09:25 / 11:30 / 14:40 milestone cards!
    sent: list[str] = []
    cm._INTRADAY_STATE.clear()
    cm._LAST_ANN_POLL_TS = 1e12
    cm._LAST_NEWS_POLL_TS = 1e12
    with patch.object(cm, "send_feishu_card", side_effect=lambda t, m, header_color="blue": sent.append(t) or True):
        for hh, mm in ((9, 26), (11, 31), (14, 42)):
            evs = cm.run_crisis_monitor_tick(now=datetime(2026, 12, 18, hh, mm, 0), ops=ops)
            assert not any(tag in e for e in evs for tag in ("AUCTION_0925", "MIDDAY_1130", "PRECLOSE_1440"))
    assert sent == []


def test_p1_generic_crisis_commands_and_no_hardcoded_002015_seed(tmp_path: Path, monkeypatch):
    """P1-2: Empty DB has zero hardcoded crisis targets; /crisis_on, /crisis_off & plain-Chinese triggers work generically."""
    ops = OpsDB(tmp_path / "ops_crisis_gen.db")
    monkeypatch.setattr(qt, "OpsDB", lambda: ops)
    monkeypatch.setattr(bot, "OpsDB", lambda: ops)
    monkeypatch.setattr(qt, "_resolve_single_stock", lambda s: ("000063", "中兴通讯", False))

    assert cm.get_crisis_targets(ops) == {}
    t_empty, _, md_empty = cm.build_crisis_status_report("", ops=ops, include_news=False)
    assert "无启用中" in t_empty and "/crisis_on" in md_empty

    t_on, md_on = bot.route_and_answer("盯紧 000063", persist_history=False, run_bg_memory=False)
    assert "已开启" in t_on and "000063" in md_on
    assert "000063" in cm.get_crisis_targets(ops)

    t_off, md_off = bot.route_and_answer("/crisis_off 000063", persist_history=False, run_bg_memory=False)
    assert "已关闭" in t_off and "000063" in md_off
    assert cm.get_crisis_targets(ops)["000063"]["enabled"] is False


def test_p1_dynamic_tool_schema_pruning_and_strategy_focus_config():
    """P1-3 & P1-4: Intent-based schema pruning sends 5-9 focused tools per turn while keeping 17 flat tools intact; settings.yaml encodes primary focus."""
    assert len(qt.TOOL_SCHEMAS) == 17

    s_port = bot._select_tool_schemas_for_query("查一下我当前持仓和可用现金")
    n_port = {t["function"]["name"] for t in s_port}
    assert 4 <= len(s_port) <= 8
    assert "manage_portfolio_and_watchlist" in n_port

    s_crisis = bot._select_tool_schemas_for_query("002015 跌停封单和港股 03800 最新情况")
    n_crisis = {t["function"]["name"] for t in s_crisis}
    assert 4 <= len(s_crisis) <= 10
    assert "get_crisis_stock_monitor" in n_crisis

    s_ic = bot._select_tool_schemas_for_query("投委会查一下历史研报")
    n_ic = {t["function"]["name"] for t in s_ic}
    assert 4 <= len(s_ic) <= 8
    assert "run_ic_committee" in n_ic

    s_screen = bot._select_tool_schemas_for_query("轨五稳健波段和长线成长股今天有什么机会")
    n_screen = {t["function"]["name"] for t in s_screen}
    assert 6 <= len(s_screen) <= 9
    assert {"get_rps_trend_candidates", "screen_long_term_stocks", "get_reversal_candidates"}.issubset(n_screen)

    # Strategy focus config check
    cfg = load_settings()
    sf = cfg.get("strategy_focus") or {}
    assert sf.get("primary_tracks") == ["TRACK5_QUIET_TREND", "TRACK3_REVERSAL", "LONG_CORE"]
    assert set(sf.get("sentiment_gauge_only_tracks") or []) == {"TRACK1_RELAY", "TRACK2_CAPACITY", "TRACK4_SECOND_WAVE"}
    assert (sf.get("ic_routing") or {}).get("short_mid") == "RISKGATE_PLUS_L1"


def test_redteam_hotfix_all_5_findings(tmp_path: Path, monkeypatch):
    """Regression coverage for all 5 findings from the 4-agent post-P0/P1 re-audit."""
    from src.ic import data_verifier as dv
    from src.ic import debate_engine as de
    from src.ic import fact_builder as fb
    from src.infra.storage import DuckDBWarehouse

    # 1) Hotfix #1: L2 run_ic_debate (pit_mode=False) MUST call fetch_stock_web_intelligence(allow_external=True)!
    ops = OpsDB(tmp_path / "ops_hf.db")
    wh = DuckDBWarehouse(base_dir=tmp_path / "empty_pq")
    web_called: list[bool] = []

    def _fake_web(*args, **kwargs):
        web_called.append(bool(kwargs.get("allow_external")))
        return {"provider": "tavily", "external_ok": True, "degraded_reason": "", "items": []}

    with patch.object(fb, "fetch_stock_web_intelligence", side_effect=_fake_web), \
         patch.object(dv, "fetch_orderbook_l1", return_value={}), \
         patch.object(dv, "fetch_stock_announcements", return_value=None), \
         patch.object(dv, "fetch_stock_fundamentals", return_value={}), \
         patch.object(dv, "fetch_stock_risk_profile", return_value={}), \
         patch.object(dv, "evaluate_stock_risk_gate", return_value={"status": "UNVERIFIED", "red_reasons": [], "yellow_reasons": []}):
        res_l2 = de.run_ic_debate("000063", pit_mode=False, ops=ops, wh=wh)
    assert web_called == [True]
    assert res_l2["final_rating"] == "DATA_BLOCKED"

    # 2) Hotfix #2: Track 5 & Track 3 default to LIVE_SHORT (never SIM_SHORT) and auto-lock default stop-loss!
    monkeypatch.setattr(qt, "OpsDB", lambda: ops)
    monkeypatch.setattr(qt, "_resolve_single_stock", lambda s: ("601086", "国芳集团", False))
    msg_t5 = qt.manage_portfolio_and_watchlist_context(action="open_position", stock="601086", price=10.0, shares=700, track="TRACK5_QUIET_TREND")
    assert "LIVE_SHORT" in msg_t5 and "买前止损已自动落锁" in msg_t5
    monkeypatch.setattr(qt, "_resolve_single_stock", lambda s: ("600540", "新赛股份", False))
    msg_t3 = qt.manage_portfolio_and_watchlist_context(action="open_position", stock="600540", price=5.0, shares=1000, track="TRACK3_REVERSAL")
    assert "LIVE_SHORT" in msg_t3 and "买前止损已自动落锁" in msg_t3

    # 3) Hotfix #3: All 4 spoken tilt phrases blocked; risk-check NOT blocked; optional space in 盯紧/快排雷 works!
    ops_tilt = OpsDB(tmp_path / "ops_tilt.db")
    ops_tilt.set_setting("account_total_yuan", "28825")
    ops_tilt.execute(
        "INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at) "
        "VALUES ('002015', '协鑫能科', 'SHORT_SWING', 'LIVE_SHORT', '2026-12-15', 11.75, 2400, 0.978, 'OPEN', '2026-12-15 10:00:00')"
    )
    monkeypatch.setattr(bot, "fetch_auction_batch", lambda codes: pd.DataFrame([{"code": "002015", "last_px": 9.10, "open_px": 9.10, "pre_close": 10.11}]))
    for phrase in ("拉低一下均价", "把002015成本摊一下", "跌到9块了我要抄底买1000股"):
        assert bot._check_anti_tilt_hard_gates(phrase, [], ops=ops_tilt) is not None, f"Missed tilt phrase: {phrase}"
    assert bot._check_anti_tilt_hard_gates("帮我查一下 002015 排雷", ["002015"], ops=ops_tilt) is None

    # Daily lock blocks "今天亏麻了给我推个涨停板回血"
    ops_tilt.set_setting(lg.DAILY_LOCK_SETTINGS_KEY, '{"date": "2026-12-19", "reason": "日回撤超2%"}')
    assert bot._check_anti_tilt_hard_gates("今天亏麻了给我推个涨停板回血", [], ops=ops_tilt, now=datetime(2026, 12, 19, 10, 30)) is not None
    assert bot._CRISIS_ON_RE.match("盯紧002015") is not None
    assert bot._IC_L1_NATURAL_RE.match("快排雷000063") is not None

    # 4) Hotfix #4: 09:26:15 morning card waits for auction_0925; retries if send returns False!
    ops_r = OpsDB(tmp_path / "ops_race.db")
    lg._RAN_SLOTS.discard(("2026-12-15", "holdings_open"))
    lg._SLOT_FAIL_COUNTS.pop(("2026-12-15", "holdings_open"), None)
    lg._SLOT_LAST_FAIL_TS.pop(("2026-12-15", "holdings_open"), None)
    try:
        with patch("src.bot.live_guardian.is_today_a_share_trading_day", return_value=True), \
             patch("src.bot.live_guardian._job_already_ran_today", return_value=False), \
             patch("src.bot.live_guardian.send_morning_combined_card", return_value=True) as mock_m:
            # At 09:26:30 with auction_0925 NOT done yet -> MUST wait!
            ran_wait = lg.run_scheduler_tick(now=datetime(2026, 12, 15, 9, 26, 30), ops=ops_r)
            assert "holdings_open" not in ran_wait
            assert mock_m.call_count == 0

        # Once auction_0925 is done: False return must NOT mark slot done (triggers retry!)
        with patch("src.bot.live_guardian.is_today_a_share_trading_day", return_value=True), \
             patch("src.bot.live_guardian._job_already_ran_today", return_value=True), \
             patch("src.bot.live_guardian.send_morning_combined_card", return_value=False):
            ran_f = lg.run_scheduler_tick(now=datetime(2026, 12, 15, 9, 26, 40), ops=ops_r)
            assert "holdings_open" not in ran_f
            assert lg._SLOT_FAIL_COUNTS.get(("2026-12-15", "holdings_open")) == 1
    finally:
        lg._RAN_SLOTS.discard(("2026-12-15", "holdings_open"))
        lg._SLOT_FAIL_COUNTS.pop(("2026-12-15", "holdings_open"), None)
        lg._SLOT_LAST_FAIL_TS.pop(("2026-12-15", "holdings_open"), None)

    # 5) Hotfix #5: Dynamic schema union + Track-5 guardian exemption + L2 inflight dedup lock
    n_combo = {t["function"]["name"] for t in bot._select_tool_schemas_for_query("持仓中兴和国芳对比基本面")}
    assert {"manage_portfolio_and_watchlist", "compare_stocks", "get_stock_fundamentals"}.issubset(n_combo)
    n_mkt = {t["function"]["name"] for t in bot._select_tool_schemas_for_query("今天市场怎么看")}
    assert {"get_market_regime_and_breadth", "get_sector_rotation_and_leaders"}.issubset(n_mkt)

    # L2 inflight dedup lock returns friendly in-progress card immediately
    with bot._IC_INFLIGHT_LOCK:
        bot._IC_INFLIGHT_CODES.add("000063")
    try:
        t_dup, m_dup = bot.route_and_answer("/ic 000063", persist_history=False, run_bg_memory=False)
        assert "正在深度调研" in t_dup and "勿重复触发" in m_dup
    finally:
        with bot._IC_INFLIGHT_LOCK:
            bot._IC_INFLIGHT_CODES.discard("000063")
