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
    assert 4 <= len(s_crisis) <= 8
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
