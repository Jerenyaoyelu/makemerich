from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.bot.feishu_ai_bot import _is_catchup_command, _is_postclose_command
from src.bot.live_guardian import _job_already_ran_today
from src.bot.memory_manager import get_working_memory_context
from src.bot.prediction_tracker import _validate_and_fix_code_name
from src.bot.quant_tools import get_capital_flow_and_lhb_context, get_market_clock_banner
from src.collectors import em_kline
from src.features.chip_distribution import compute_chip_distribution
from src.infra.storage import OpsDB
from src.strategy.exit_engine import count_trading_days_held, evaluate_live_position_exit


def test_scheduler_job_dedup_checks_trade_date_not_started_at(tmp_path: Path):
    """Morning catch-up running yesterday's post_close (started_at=today, trade_date=yesterday)
    must NEVER trick the scheduler into skipping today's 15:35 post_close!
    """
    db = OpsDB(db_path=tmp_path / "ops_sched.db")
    db.execute(
        """
        INSERT INTO job_runs (run_id, job_name, trade_date, started_at, finished_at, status, degraded, rows_written, message)
        VALUES (?,?,?,?,?,?,?,?,?)
        """,
        (
            "post_close_20261208_085102",
            "post_close",
            "2026-12-07",
            "2026-12-08 08:51:02",
            "2026-12-08 08:51:18",
            "OK",
            0,
            2,
            "catchup yesterday",
        ),
    )
    assert _job_already_ran_today(db, "post_close", "2026-12-07") is True
    assert _job_already_ran_today(db, "post_close", "2026-12-08") is False


def test_cyq_no_fake_support_peak_when_deeply_trapped():
    """When 95% of chips are overhead (monotonic left slope), support_peak_px must be None rather than
    jumping randomly at the ref_px truncation boundary (7.36 -> 7.01 -> 7.48 bug).
    """
    n = 60
    closes = np.concatenate([np.linspace(8.5, 10.2, 45), np.linspace(10.0, 7.36, 15)])
    bars = pd.DataFrame(
        {
            "trade_date": [f"2026-09-{i+1:02d}" for i in range(n)],
            "high_raw": closes * 1.03,
            "low_raw": closes * 0.97,
            "close_raw": closes,
            "adj_factor": np.ones(n),
            "turnover": np.full(n, 8.0),
        }
    )
    c1 = compute_chip_distribution(bars, current_price=7.37)
    c2 = compute_chip_distribution(bars, current_price=7.35)
    assert c1["profit_ratio_pct"] < 8.0
    assert c1["support_peak_px"] is None
    assert c2["support_peak_px"] is None

    # Conversely, a stock with a genuine bottom accumulation peak well below ref_px must detect it
    closes2 = np.concatenate([np.full(40, 5.0), np.linspace(5.1, 7.2, 20)])
    bars2 = pd.DataFrame(
        {
            "trade_date": [f"2026-09-{i+1:02d}" for i in range(n)],
            "high_raw": closes2 * 1.02,
            "low_raw": closes2 * 0.98,
            "close_raw": closes2,
            "adj_factor": np.ones(n),
            "turnover": np.full(n, 3.0),
        }
    )
    c3 = compute_chip_distribution(bars2, current_price=7.10)
    assert c3["profit_ratio_pct"] > 50.0
    assert c3["support_peak_px"] is not None
    assert 4.8 <= c3["support_peak_px"] <= 5.5


def test_prediction_tracker_code_name_validation():
    code_to_name = {"002543": "万和电气", "003040": "楚天龙", "601138": "工业富联"}
    name_to_code = {v: k for k, v in code_to_name.items()}

    # Economy LLM hallucinated 002543 for 楚天龙 -> must auto-correct to 003040!
    fixed = _validate_and_fix_code_name("002543", "楚天龙", code_to_name, name_to_code)
    assert fixed == ("003040", "楚天龙")

    # Completely unknown name paired with mismatched code -> must reject!
    rejected = _validate_and_fix_code_name("002543", "不存在的公司", code_to_name, name_to_code)
    assert rejected is None

    # Matching code + name -> accepted cleanly
    ok = _validate_and_fix_code_name("601138", "工业富联", code_to_name, name_to_code)
    assert ok == ("601138", "工业富联")


def test_working_memory_includes_cross_day_timestamps(tmp_path: Path):
    db = OpsDB(db_path=tmp_path / "ops_mem.db")
    chat_id = "test_chat_ts"
    db.execute(
        "INSERT INTO bot_chat_history (chat_id, role, content, tool_context, model, created_at) VALUES (?,?,?,?,?,?)",
        (chat_id, "user", "中孚清仓吗", "", "test", "2026-12-04 14:46:00"),
    )
    db.execute(
        "INSERT INTO bot_chat_history (chat_id, role, content, tool_context, model, created_at) VALUES (?,?,?,?,?,?)",
        (chat_id, "assistant", "14:46实时4.48跌破止损线", "", "test", "2026-12-04 14:46:49"),
    )
    _, recent = get_working_memory_context(chat_id, keep_recent_msgs=8, ops=db)
    assert len(recent) == 2
    assert "往日历史 2026-12-04 14:46" in recent[0]["content"]
    assert "非今日" in recent[1]["content"]


def test_colloquial_postclose_and_yesterday_catchup_routing():
    assert _is_postclose_command("跑一下盘后数据") is True
    assert _is_postclose_command("盘后数据跑一下") is True
    assert _is_postclose_command("帮我跑下盘后") is True
    assert _is_postclose_command("今天盘后能跑吗？") is False

    assert _is_catchup_command("昨天的盘后数据跑一下") is True
    assert _is_catchup_command("补跑昨天盘后") is True
    assert _is_catchup_command("补齐数据") is True
    assert _is_catchup_command("昨天的盘后数据为什么没跑？") is False


def test_exit_engine_short_swing_trading_days_and_profit_aware():
    # Entry Thu 2026-12-03, evaluated Tue 2026-12-08 14:30 -> 3 trading days (Fri, Mon, Tue), NOT 5 calendar days
    tue_now = datetime(2026, 12, 8, 14, 30, 0)
    pos = {"code": "600595", "track": "SHORT_SWING", "entry_date": "2026-12-03", "entry_price": 4.65}

    # Turning profitable / above VWAP & MA5 -> REVIEW_TIME_WINDOW (do not mechanically force-sell!)
    adv_strong = evaluate_live_position_exit(
        pos,
        {"close_raw": 4.67, "is_limit_up": 0, "is_limit_down": 0},
        ma5=4.63,
        vwap=4.63,
        now=tue_now,
    )
    assert adv_strong.action == "REVIEW_TIME_WINDOW"

    # Still underwater and below VWAP/MA5 -> SELL_TIME_STOP
    adv_weak = evaluate_live_position_exit(
        pos,
        {"close_raw": 4.54, "is_limit_up": 0, "is_limit_down": 0},
        ma5=4.63,
        vwap=4.56,
        now=tue_now,
    )
    assert adv_weak.action == "SELL_TIME_STOP"

    # Entry Fri 2026-12-04 -> on Tue 2026-12-08 only 2 trading days -> HOLD_SHORT_SWING
    pos_fri = {"code": "600595", "track": "SHORT_SWING", "entry_date": "2026-12-04", "entry_price": 4.65}
    assert count_trading_days_held("2026-12-04", now=tue_now) == 2
    adv_fri = evaluate_live_position_exit(
        pos_fri,
        {"close_raw": 4.60, "is_limit_up": 0, "is_limit_down": 0},
        ma5=4.63,
        vwap=4.62,
        now=tue_now,
    )
    assert adv_fri.action == "HOLD_SHORT_SWING"


def test_clock_banner_and_sina_capital_flow_warning():
    banner = get_market_clock_banner(latest_trade_date="2026-12-08")
    assert "未来5日日历对照" in banner
    assert "周" in banner

    fake_flow = {
        "code": "601138",
        "source": "sina_fallback",
        "sum_main_yi": 3.04,
        "sum_super_yi": 1.58,
        "days": [
            {"date": "2026-12-07", "close": 38.21, "pct": -7.46, "main_yi": 3.04, "main_ratio_pct": 4.4, "super_yi": 1.58}
        ],
    }
    with patch("src.bot.quant_tools.fetch_capital_flow", return_value=fake_flow), patch(
        "src.bot.quant_tools.fetch_stock_lhb_seats", return_value={"latest_date": "", "buys": [], "sells": []}
    ):
        txt = get_capital_flow_and_lhb_context("601138")
    assert "数据源降级警示" in txt
    assert "新浪财经 Level-1" in txt


def test_em_kline_circuit_breaker():
    em_kline._record_em_kline_success()
    assert em_kline._is_em_kline_in_cooldown() is False
    em_kline._record_em_kline_failure()
    em_kline._record_em_kline_failure()
    assert em_kline._is_em_kline_in_cooldown() is False
    _, cd = em_kline._record_em_kline_failure()
    assert cd >= 300.0
    assert em_kline._is_em_kline_in_cooldown() is True
    em_kline._record_em_kline_success()
    assert em_kline._is_em_kline_in_cooldown() is False
