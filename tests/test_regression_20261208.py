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

    # Degraded or '0 limit-ups' poison run for today must NOT block retry!
    db.execute(
        """
        INSERT INTO job_runs (run_id, job_name, trade_date, started_at, finished_at, status, degraded, rows_written, message)
        VALUES (?,?,?,?,?,?,?,?,?)
        """,
        ("post_close_deg", "post_close", "2026-12-08", "2026-12-08 15:35:01", "2026-12-08 15:35:10", "OK", 1, 0, "degraded"),
    )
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

    # Flat-price stock must yield 100% profit at ref_px == price (no bins=80 rounding 0% bug)
    flat_bars = pd.DataFrame(
        {
            "trade_date": [f"2026-09-{i+1:02d}" for i in range(20)],
            "high_raw": np.full(20, 10.0),
            "low_raw": np.full(20, 10.0),
            "close_raw": np.full(20, 10.0),
            "adj_factor": np.ones(20),
            "turnover": np.full(20, 2.0),
        }
    )
    c_flat = compute_chip_distribution(flat_bars, current_price=10.0)
    assert c_flat["profit_ratio_pct"] == 100.0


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

    # NFKC full-width vs half-width A suffix (京东方Ａ vs 京东方A) must auto-correct cleanly!
    code_to_name_fw = {"000725": "京东方Ａ", "002543": "万和电气"}
    name_to_code_fw = {"京东方Ａ": "000725", "京东方A": "000725", "万和电气": "002543"}
    assert _validate_and_fix_code_name("002543", "京东方A", code_to_name_fw, name_to_code_fw) == ("000725", "京东方Ａ")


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
    assert _is_postclose_command("把今天盘后数据跑一下") is True
    assert _is_postclose_command("今天盘后能跑吗？") is False
    # Red-team fuzz: questions & past-tense MUST NOT trigger write jobs!
    assert _is_postclose_command("跑盘后需要多久") is False
    assert _is_postclose_command("跑盘后要几分钟") is False
    assert _is_postclose_command("跑盘后大概几点") is False

    assert _is_catchup_command("昨天的盘后数据跑一下") is True
    assert _is_catchup_command("补跑昨天盘后") is True
    assert _is_catchup_command("帮我补跑昨天盘后") is True
    assert _is_catchup_command("把昨天日线补一下") is True
    assert _is_catchup_command("补齐数据") is True
    assert _is_catchup_command("昨天的盘后数据为什么没跑？") is False
    assert _is_catchup_command("昨天盘后补完了没") is False
    assert _is_catchup_command("昨天盘后更新完了") is False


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

    # IEEE-754 exact -5.0% stop-loss boundary (3.00 -> 2.85, 6.00 -> 5.70, 7.00 -> 6.65) MUST trigger SELL_STOP_LOSS!
    for ep, cp in ((3.00, 2.85), (6.00, 5.70), (7.00, 6.65)):
        adv_sl = evaluate_live_position_exit(
            {"code": "600595", "track": "SHORT_SWING", "entry_date": "2026-12-08", "entry_price": ep},
            {"close_raw": cp, "is_limit_up": 0, "is_limit_down": 0},
            now=tue_now,
        )
        assert adv_sl.action == "SELL_STOP_LOSS"

    # Pre-09:25 next morning and National Day weekday holiday MUST NOT overcount trading days!
    assert count_trading_days_held("2026-12-08", now=datetime(2026, 12, 9, 9, 0, 0)) == 0
    assert count_trading_days_held("2026-09-30", now=datetime(2026, 10, 1, 10, 0, 0)) == 0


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


def test_catchup_sync_fail_closed_on_empty_kline_batch():
    """Total upstream outage returning empty DataFrame MUST still populate incomplete_bars (never bypass Fail-Closed!)."""
    from src.jobs import catchup_sync as cs

    fake_gap = {
        "latest_index_date": "2026-12-08",
        "latest_bars_date": "2026-12-04",
        "missing_bars": ["2026-12-07"],
        "missing_pool": [],
        "missing_lhb": [],
    }
    fake_meta = pd.DataFrame(
        {"code": ["600595"], "name": ["中孚实业"], "board": ["sh_main"], "is_st": [0], "industry": ["工业金属"], "close_raw": [4.5], "mktcap_float_yi": [180.0]}
    )
    with patch.object(cs, "detect_missing_trade_dates", return_value=fake_gap), patch.object(
        cs, "fetch_kline_batch", return_value=pd.DataFrame()
    ), patch("pandas.read_parquet", return_value=fake_meta):
        res = cs.run_catchup_sync(lookback_days=5, refresh_index=False)
    assert res["healed_bars_rows"] == 0
    assert any("2026-12-07" in x for x in res["incomplete_bars"])


def test_intraday_drop_volume_ratio_classification_and_distilled_knowledge():
    from src.bot.knowledge_base import query_stock_knowledge
    from src.bot.live_guardian import _format_intraday_drop_vol_note

    # At 10:30 (60 elapsed mins, U-curve frac=0.42), prev_amt=2.0亿:
    # cur_amt=1.20亿 -> proj=2.86亿 -> vr=1.43x >= 1.30x -> 放量杀跌高危!
    t_mid = datetime(2026, 12, 8, 10, 30, 0)
    note_hi, tag_hi = _format_intraday_drop_vol_note("600595", 1.20, "2026-12-08", t_mid, prev_amt_yi_override=2.0)
    assert tag_hi == "【放量高危】"
    assert "放量杀跌高危" in note_hi and "PF=0.68" in note_hi

    # cur_amt=0.40亿 -> proj=0.95亿 -> vr=0.48x <= 0.60x -> 极度缩量急跌 (never relaxes hard stop!)
    note_lo, tag_lo = _format_intraday_drop_vol_note("600595", 0.40, "2026-12-08", t_mid, prev_amt_yi_override=2.0)
    assert tag_lo == ""
    assert "极度缩量急跌" in note_lo and "硬止损" in note_lo

    # Verify distilled Douyin 7-year empirical lessons are retrievable from knowledge base
    kb_emp = query_stock_knowledge("二板断板 阴线踩中枢 急跌放量 支小摊")
    assert "证伪黑名单" in kb_emp or "PF=0.68" in kb_emp
    kb_play = query_stock_knowledge("急跌放量 一进二 买不到第一顺位 晚间复盘三件套")
    assert "急跌放量立马撤" in kb_play and "晚间复盘三件套" in kb_play


def test_four_system_optimizations_battlefield_resonance_calibration(tmp_path: Path):
    from src.bot.prediction_tracker import compute_prediction_calibration, format_prediction_calibration_oneliner
    from src.bot.quant_tools import get_action_card_and_auction_context, get_daily_primary_battlefield

    # 1) Single-track primary battlefield router
    assert "轨三" in get_daily_primary_battlefield("S0_MELTDOWN")
    assert "轨五" in get_daily_primary_battlefield("S1_ICE_SWITCH")
    assert "轨一/轨二" in get_daily_primary_battlefield("S2_RELAY_BULL")

    # 2) Action card dual-scope resonance: 603112 in 人形机器人[19家|5-2-1] must NOT be mislabeled as 孤立单点!
    card_txt = get_action_card_and_auction_context()
    assert "今日唯一主战场" in card_txt
    if "603112" in card_txt:
        assert "概念主线强共振" in card_txt

    # 3) Prediction calibration auto-alerts when 10 recent verdicts have 0 BULL (overly conservative)
    db = OpsDB(db_path=tmp_path / "ops_cal.db")
    for i in range(9):
        db.execute(
            """
            INSERT INTO bot_predictions (chat_id, pred_date, code, name, verdict, confidence, base_price, rationale, model, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            ("c1", "2026-12-08", f"60000{i}", f"测试{i}", "AVOID", 0.85, 10.0, "test", "m", "2026-12-08 10:00:00"),
        )
    cal = compute_prediction_calibration(ops=db)
    assert cal["recent_bull"] == 0 and "进攻端过严预警" in cal["alert"]
    one = format_prediction_calibration_oneliner(ops=db)
    assert "AI实盘校准" in one and "进攻端过严预警" in one



    em_kline._record_em_kline_failure()
    em_kline._record_em_kline_failure()
    assert em_kline._is_em_kline_in_cooldown() is False
    _, cd = em_kline._record_em_kline_failure()
    assert cd >= 300.0
    assert em_kline._is_em_kline_in_cooldown() is True
    em_kline._record_em_kline_success()
    assert em_kline._is_em_kline_in_cooldown() is False


def test_catchup_sync_fail_closed_on_empty_kline_batch():
    """Total upstream outage returning empty DataFrame MUST still populate incomplete_bars (never bypass Fail-Closed!)."""
    from src.jobs import catchup_sync as cs

    fake_gap = {
        "latest_index_date": "2026-12-08",
        "latest_bars_date": "2026-12-04",
        "missing_bars": ["2026-12-07"],
        "missing_pool": [],
        "missing_lhb": [],
    }
    fake_meta = pd.DataFrame(
        {"code": ["600595"], "name": ["中孚实业"], "board": ["sh_main"], "is_st": [0], "industry": ["工业金属"], "close_raw": [4.5], "mktcap_float_yi": [180.0]}
    )
    with patch.object(cs, "detect_missing_trade_dates", return_value=fake_gap), patch.object(
        cs, "fetch_kline_batch", return_value=pd.DataFrame()
    ), patch("pandas.read_parquet", return_value=fake_meta):
        res = cs.run_catchup_sync(lookback_days=5, refresh_index=False)
    assert res["healed_bars_rows"] == 0
    assert any("2026-12-07" in x for x in res["incomplete_bars"])


def test_intraday_drop_volume_ratio_classification_and_distilled_knowledge():
    from src.bot.knowledge_base import query_stock_knowledge
    from src.bot.live_guardian import _format_intraday_drop_vol_note

    # At 10:30 (60 elapsed mins, U-curve frac=0.42), prev_amt=2.0亿:
    # cur_amt=1.20亿 -> proj=2.86亿 -> vr=1.43x >= 1.30x -> 放量杀跌高危!
    t_mid = datetime(2026, 12, 8, 10, 30, 0)
    note_hi, tag_hi = _format_intraday_drop_vol_note("600595", 1.20, "2026-12-08", t_mid, prev_amt_yi_override=2.0)
    assert tag_hi == "【放量高危】"
    assert "放量杀跌高危" in note_hi and "PF=0.68" in note_hi

    # cur_amt=0.40亿 -> proj=0.95亿 -> vr=0.48x <= 0.60x -> 极度缩量急跌 (never relaxes hard stop!)
    note_lo, tag_lo = _format_intraday_drop_vol_note("600595", 0.40, "2026-12-08", t_mid, prev_amt_yi_override=2.0)
    assert tag_lo == ""
    assert "极度缩量急跌" in note_lo and "硬止损" in note_lo

    # Verify distilled Douyin 7-year empirical lessons are retrievable from knowledge base
    kb_emp = query_stock_knowledge("二板断板 阴线踩中枢 急跌放量 支小摊")
    assert "证伪黑名单" in kb_emp or "PF=0.68" in kb_emp
    kb_play = query_stock_knowledge("急跌放量 一进二 买不到第一顺位 晚间复盘三件套")
    assert "急跌放量立马撤" in kb_play and "晚间复盘三件套" in kb_play


def test_four_system_optimizations_battlefield_resonance_calibration(tmp_path: Path):
    from src.bot.prediction_tracker import compute_prediction_calibration, format_prediction_calibration_oneliner
    from src.bot.quant_tools import get_action_card_and_auction_context, get_daily_primary_battlefield

    # 1) Single-track primary battlefield router
    assert "轨三" in get_daily_primary_battlefield("S0_MELTDOWN")
    assert "轨五" in get_daily_primary_battlefield("S1_ICE_SWITCH")
    assert "轨一/轨二" in get_daily_primary_battlefield("S2_RELAY_BULL")

    # 2) Action card dual-scope resonance: 603112 in 人形机器人[19家|5-2-1] must NOT be mislabeled as 孤立单点!
    card_txt = get_action_card_and_auction_context()
    assert "今日唯一主战场" in card_txt
    if "603112" in card_txt:
        assert "概念主线强共振" in card_txt

    # 3) Prediction calibration auto-alerts when 10 recent verdicts have 0 BULL (overly conservative)
    db = OpsDB(db_path=tmp_path / "ops_cal.db")
    for i in range(9):
        db.execute(
            """
            INSERT INTO bot_predictions (chat_id, pred_date, code, name, verdict, confidence, base_price, rationale, model, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            ("c1", "2026-12-08", f"60000{i}", f"测试{i}", "AVOID", 0.85, 10.0, "test", "m", "2026-12-08 10:00:00"),
        )
    cal = compute_prediction_calibration(ops=db)
    assert cal["recent_bull"] == 0 and "进攻端过严预警" in cal["alert"]
    one = format_prediction_calibration_oneliner(ops=db)
    assert "AI实盘校准" in one and "进攻端过严预警" in one



