from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.bot.feishu_ai_bot import _LEADING_TS_PREFIX_RE, _PORTFOLIO_PREFETCH_RE
from src.bot.live_guardian import estimate_intraday_volume_projection, run_guardian_tick
from src.bot.memory_manager import get_working_memory_context
from src.bot.quant_tools import get_positions_context, manage_portfolio_and_watchlist_context
from src.infra.storage import OpsDB
from src.strategy.exit_engine import evaluate_live_position_exit
from src.strategy.second_wave import evaluate_second_wave_pool


def test_u_curve_early_open_projection_and_track4_no_false_shrink(tmp_path: Path):
    """At 09:30:14 (14s after open), volume projection must NOT divide by an 0.08 floor
    and Track-4 MUST NOT emit false-positive READY_WATCH shrink alerts before 09:45!
    """
    t_open14 = datetime(2026, 12, 9, 9, 30, 14)
    proj, mins = estimate_intraday_volume_projection(0.40, t_open14)
    assert mins == 1
    assert proj is not None and proj > 15.0  # ~21亿 instead of old buggy 5.0亿!

    # Mid-morning 10:30:00 keeps exact empirical 0.42 fraction
    proj_mid, mins_mid = estimate_intraday_volume_projection(1.20, datetime(2026, 12, 9, 10, 30, 0))
    assert mins_mid == 60
    assert proj_mid == round(1.20 / 0.42, 2)

    # Track-4 at 09:30:16 with high prior-day volume (no T-1 shrink) MUST stay WINDOW_WAIT, never READY_WATCH!
    db = OpsDB(db_path=tmp_path / "ops_sw.db")
    db.upsert_watchlist("002242", "九阳股份", "SHORT", "轨四二波观察")

    dates = [f"2026-11-{d:02d}" for d in range(18, 29)] + [f"2026-12-0{d}" for d in range(1, 9)]
    n = len(dates)
    closes = [20.0 + i * 0.5 for i in range(n - 7)] + [38.0, 39.5, 37.0, 36.8, 37.1, 36.9, 37.3]
    is_lu = [0] * (n - 7) + [1, 0, 0, 0, 0, 0, 0]
    streaks = [0] * (n - 7) + [4, 0, 0, 0, 0, 0, 0]
    amounts = [15e8] * (n - 7) + [50e8, 45e8, 36e8, 34e8, 33e8, 32e8, 32e8]  # never shrunk <=35%!
    bars = pd.DataFrame(
        {
            "trade_date": dates,
            "code": ["002242"] * n,
            "name": ["九阳股份"] * n,
            "board": ["sz_main"] * n,
            "is_st": [0] * n,
            "open_raw": closes,
            "high_raw": [c * 1.01 for c in closes],
            "low_raw": [c * 0.99 for c in closes],
            "close_raw": closes,
            "adj_factor": [1.0] * n,
            "amount": amounts,
            "turnover": [12.0] * n,
            "is_limit_up": is_lu,
            "streak_days": streaks,
            "industry": ["小家电"] * n,
        }
    )

    class _FakeWH:
        def has_table(self, name: str) -> bool:
            return name == "daily_bars"

        def query(self, sql: str, params=None):
            if "FROM daily_bars" in sql and "WHERE code = ?" in sql:
                return bars.copy()
            return pd.DataFrame()

    fake_live = pd.DataFrame(
        [{"code": "002242", "name": "九阳股份", "last_px": 37.60, "pre_close": 37.30, "auc_amt_yi": 0.20}]
    )
    with patch("src.strategy.second_wave.DuckDBWarehouse", return_value=_FakeWH()), patch(
        "src.collectors.auction_quote.fetch_auction_batch", return_value=fake_live
    ):
        items = evaluate_second_wave_pool(ops=db, include_live_quotes=True, auto_discover=False, now=t_open14)
    assert len(items) == 1
    assert items[0]["stage_code"] == "WINDOW_WAIT"
    assert "早盘量能未稳" in items[0]["stage_label"]


def test_exit_engine_short_swing_day4_underwater_consistent():
    """Day 4 underwater SHORT_SWING (or day 3 shrinking underwater) MUST NOT flip back to REVIEW_TIME_WINDOW."""
    pos = {"code": "600595", "track": "SHORT_SWING", "entry_date": "2026-12-03", "entry_price": 4.65}
    wed_now = datetime(2026, 12, 9, 11, 11, 0)

    # Day 4 (Thu 12-03 -> Wed 12-09 = 4 trading days), underwater at 4.62 with vwap=4.62, ma5=4.60, vol_ratio=0.65
    adv_d4 = evaluate_live_position_exit(
        pos,
        {"close_raw": 4.62, "is_limit_up": 0, "is_limit_down": 0},
        ma5=4.60,
        vwap=4.62,
        vol_ratio=0.65,
        now=wed_now,
    )
    assert adv_d4.action == "SELL_TIME_STOP"

    # Day 3 underwater + shrinking volume (<0.8x) -> SELL_TIME_STOP
    tue_now = datetime(2026, 12, 8, 11, 11, 0)
    adv_d3_shrink = evaluate_live_position_exit(
        pos,
        {"close_raw": 4.62, "is_limit_up": 0, "is_limit_down": 0},
        ma5=4.60,
        vwap=4.62,
        vol_ratio=0.65,
        now=tue_now,
    )
    assert adv_d3_shrink.action == "SELL_TIME_STOP"

    # Day 4 profitable -> still gets objective REVIEW_TIME_WINDOW
    adv_d4_green = evaluate_live_position_exit(
        pos,
        {"close_raw": 4.70, "is_limit_up": 0, "is_limit_down": 0},
        ma5=4.60,
        vwap=4.68,
        vol_ratio=1.10,
        now=wed_now,
    )
    assert adv_d4_green.action == "REVIEW_TIME_WINDOW"


def test_get_positions_context_uses_live_quotes_and_separates_closed_today(tmp_path: Path):
    """During intraday, get_positions_context MUST use live prices (matching holdings_brief)
    and list today's CLOSED exits separately so LLM never confuses OPEN vs SOLD stocks.
    """
    db = OpsDB(db_path=tmp_path / "ops_pos.db")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('600595', '中孚实业', 'SHORT_SWING', 'LIVE_SHORT', '2026-12-03', 4.65, 1000, 0.186, 'OPEN', '2026-12-03 10:00:00')
        """
    )
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, exit_date, exit_price, pnl_pct, updated_at)
        VALUES ('002651', '利君股份', 'SHORT_SWING', 'LIVE_SHORT', '2026-12-08', 7.36, 600, 0.177, 'CLOSED', '2026-12-09', 7.18, -2.45, '2026-12-09 10:46:37')
        """
    )

    t1_bars = pd.DataFrame(
        {
            "trade_date": ["2026-12-08", "2026-12-07", "2026-12-04", "2026-12-03", "2026-12-02"],
            "close_raw": [4.67, 4.55, 4.58, 4.62, 4.60],
            "adj_factor": [1.0] * 5,
            "amount": [2.45e8] * 5,
            "is_limit_up": [0] * 5,
            "is_limit_down": [0] * 5,
        }
    )

    class _FakeWH:
        def has_table(self, name: str) -> bool:
            return name == "daily_bars"

        def query(self, sql: str, params=None):
            return t1_bars.copy()

    fake_live = pd.DataFrame(
        [
            {
                "code": "600595",
                "name": "中孚实业",
                "last_px": 4.62,
                "open_px": 4.65,
                "pre_close": 4.67,
                "vwap": 4.62,
                "auc_amt_yi": 0.85,
            }
        ]
    )
    now_dt = datetime(2026, 12, 9, 11, 11, 0)
    with patch("src.bot.quant_tools.DuckDBWarehouse", return_value=_FakeWH()), patch(
        "src.bot.quant_tools.fetch_auction_batch", return_value=fake_live
    ):
        txt = get_positions_context(ops=db, now=now_dt)

    assert "实时11:11现价4.62" in txt
    assert "SELL_TIME_STOP" in txt
    assert "浮盈+0.4%" not in txt  # stale T-1 close +0.4% must NOT appear!
    assert "今日已平仓流水" in txt
    assert "002651利君股份" in txt


def test_update_position_surfaces_t1_split_and_stale_alerts(tmp_path: Path):
    """Adding shares to an existing pre-today position MUST surface T+1 split & all active alerts."""
    db = OpsDB(db_path=tmp_path / "ops_upd.db")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('600540', '新赛股份', 'SHORT_SWING', 'LIVE_SHORT', '2026-12-03', 4.255, 600, 0.102, 'OPEN', '2026-12-08 09:32:00')
        """
    )
    db.add_price_alert("600540", 4.42, "GTE", "REDUCE", "旧600股减300股提醒", name="新赛股份")

    with patch("src.bot.quant_tools.OpsDB", return_value=db), patch(
        "src.bot.quant_tools._resolve_single_stock", return_value=("600540", "新赛股份", False)
    ):
        res = manage_portfolio_and_watchlist_context(
            action="update_position",
            stock="600540",
            shares=1600,
            price=4.064,
            track="SHORT_SWING",
            account_type="LIVE_SHORT",
            note="3.95补仓1000股",
        )
    assert "T+1仓位拆分" in res
    assert "老仓 600 股" in res
    assert "今日新增 1000 股" in res
    assert "活跃提醒需核对同步" in res
    assert "4.42" in res


def test_guardian_short_swing_drop4_wording_consistent(tmp_path: Path):
    """SHORT_SWING -4% alert must NOT claim mechanical limit-up 5-min cut rule."""
    db = OpsDB(db_path=tmp_path / "ops_g.db")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('002651', '利君股份', 'SHORT_SWING', 'LIVE_SHORT', '2026-12-08', 7.36, 600, 0.177, 'OPEN', '2026-12-08 10:23:00')
        """
    )
    db.add_price_alert("002651", 7.01, "LTE", "STOP_LOSS", "破7.01止损", name="利君股份")

    sent_cards: list[tuple[str, str, str]] = []

    def _capture(title, md, header_color="blue"):
        sent_cards.append((title, md, header_color))
        return True

    fake_q = pd.DataFrame(
        [{"code": "002651", "name": "利君股份", "last_px": 7.20, "high_px": 7.35, "pre_close": 7.53, "auc_amt_yi": 1.20}]
    )
    with patch("src.bot.live_guardian.fetch_auction_batch", return_value=fake_q), patch(
        "src.bot.live_guardian.send_feishu_card", side_effect=_capture
    ), patch("src.bot.live_guardian._format_intraday_drop_vol_note", return_value=("\n- 放量高危", "【放量高危】")), patch(
        "src.strategy.second_wave.evaluate_second_wave_pool", return_value=[]
    ):
        run_guardian_tick(ops=db, now=datetime(2026, 12, 9, 9, 42, 0))

    assert len(sent_cards) == 1
    title, md, color = sent_cards[0]
    assert "短线波段放量急跌预警【放量高危】" in title
    assert "7.01元" in md
    assert "5 分钟内无法快速翻红" not in md
    assert color == "red"


def test_working_memory_no_same_day_assistant_prefix_and_sanitizer(tmp_path: Path):
    """Same-day assistant turns must NOT carry [今日 HH:MM] prefix, and sanitizer strips leaked prefixes."""
    db = OpsDB(db_path=tmp_path / "ops_mem2.db")
    chat_id = "test_chat_same_day"
    today = datetime.now().strftime("%Y-%m-%d")
    db.execute(
        "INSERT INTO bot_chat_history (chat_id, role, content, tool_context, model, created_at) VALUES (?,?,?,?,?,?)",
        (chat_id, "user", "今日操作", "", "test", f"{today} 09:36:00"),
    )
    db.execute(
        "INSERT INTO bot_chat_history (chat_id, role, content, tool_context, model, created_at) VALUES (?,?,?,?,?,?)",
        (chat_id, "assistant", "## 今日操作\n先卖新赛", "", "test", f"{today} 09:36:50"),
    )
    _, recent = get_working_memory_context(chat_id, keep_recent_msgs=8, ops=db)
    assert recent[0]["content"].startswith("[今日 09:36] ")
    assert not recent[1]["content"].startswith("[今日 ")
    assert recent[1]["content"].startswith("## 今日操作")

    assert _LEADING_TS_PREFIX_RE.sub("", "[今日 14:05] ## 结论：没有卖错").strip() == "## 结论：没有卖错"
    assert _PORTFOLIO_PREFETCH_RE.search("利君股份是不是卖错了？") is not None

    from src.bot.feishu_ai_bot import _choose_card_title

    assert _choose_card_title(["manage_portfolio_and_watchlist", "get_rps_trend_candidates", "get_action_card"], "明天怎么操作？") == "📋 持仓与当日操作计划"
