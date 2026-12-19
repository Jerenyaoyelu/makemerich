from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.bot import feishu_ai_bot as bot
from src.bot import live_guardian as lg
from src.bot import quant_tools as qt
from src.ic import data_verifier as dv
from src.ic import debate_engine as de
from src.ic import fact_builder as fb
from src.ic import grader as gr
from src.ic import personas as ps
from src.infra import storage as st_mod
from src.infra.storage import DuckDBWarehouse, OpsDB


def test_parquet_concurrent_writes_are_thread_safe(tmp_path: Path, monkeypatch):
    """P0-B2: Concurrent write_partitioned_by_year calls on same table must not lose rows."""
    monkeypatch.setattr(st_mod, "get_parquet_dir", lambda table="": tmp_path / table)

    def _worker(idx: int) -> None:
        df = pd.DataFrame(
            [
                {
                    "ann_id": f"ANN_{idx}_{j}",
                    "effective_trade_date": "2026-12-19",
                    "code": "002015",
                    "title": f"测试公告_{idx}_{j}",
                }
                for j in range(5)
            ]
        )
        st_mod.write_partitioned_by_year(df, "announcements", date_col="effective_trade_date", dedup_keys=["ann_id"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_worker, range(12)))

    out_pq = tmp_path / "announcements" / "year=2026.parquet"
    assert out_pq.exists()
    merged = pd.read_parquet(out_pq)
    assert len(merged) == 60


def test_app_main_registers_ic_page():
    """P0-B1: Streamlit navigation must include pages/6_AI投委会深度研判.py."""
    src = Path(r"d:\repos\makemerich\app\main.py").read_text(encoding="utf-8")
    assert "pages/6_AI投委会深度研判.py" in src


def test_anti_tilt_gate1_blocks_averaging_down_and_respects_long_core_rules(tmp_path: Path, monkeypatch):
    """P0-B6 Gate 1: Hard-block averaging down on losing or >=30% short/mid holdings before LLM."""
    db = OpsDB(db_path=tmp_path / "ops_gate1.db")
    db.set_setting("account_total_yuan", "28825")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('002015', '协鑫能科', 'SHORT_SWING', 'LIVE_SHORT', '2026-12-15', 11.75, 2400, 0.978, 'OPEN', '2026-12-15 10:00:00')
        """
    )
    fake_q = pd.DataFrame([{"code": "002015", "last_px": 10.11, "open_px": 10.11, "pre_close": 11.23}])
    monkeypatch.setattr(bot, "fetch_auction_batch", lambda codes: fake_q)

    hit = bot._check_anti_tilt_hard_gates("协鑫能科跌停了能不能补仓一手拉低成本", ["002015"], ops=db, now=datetime(2026, 12, 19, 10, 0))
    assert hit is not None
    assert "防上头硬拦截" in hit[0] and "严禁补仓" in hit[1]

    # Pure sell question or bookkeeping must NOT be blocked
    assert bot._check_anti_tilt_hard_gates("协鑫能科明天跌停怎么卖？", ["002015"], ops=db) is None
    assert bot._check_anti_tilt_hard_gates("帮我记录平仓 002015 卖了 1000股", ["002015"], ops=db) is None

    # LONG_CORE exception: blocked when <14 days, allowed when >=14 days AND <40%
    db2 = OpsDB(db_path=tmp_path / "ops_long.db")
    db2.set_setting("account_total_yuan", "30000")
    db2.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('000063', '中兴通讯', 'LONG_CORE', 'LONG_CORE', '2026-12-10', 30.00, 300, 0.30, 'OPEN', '2026-12-10 10:00:00')
        """
    )
    monkeypatch.setattr(bot, "fetch_auction_batch", lambda codes: pd.DataFrame([{"code": "000063", "last_px": 29.0, "open_px": 29.0, "pre_close": 29.5}]))
    hit_early = bot._check_anti_tilt_hard_gates("中兴通讯长线能不能加仓100股", ["000063"], ops=db2, now=datetime(2026, 12, 18, 10, 0))
    assert hit_early is not None and "冷却期" in hit_early[1]
    hit_ok = bot._check_anti_tilt_hard_gates("中兴通讯长线能不能加仓100股", ["000063"], ops=db2, now=datetime(2026, 12, 26, 10, 0))
    assert hit_ok is None


def test_anti_tilt_gate2_daily_sell_only_lock_and_gate3_auto_stop_loss(tmp_path: Path, monkeypatch):
    """P0-B6 Gates 2 & 3: Auto stop-loss alert on open_position; daily sell-only lock on >=2% drawdown or 2 losses."""
    db = OpsDB(db_path=tmp_path / "ops_gate23.db")
    db.set_setting("account_total_yuan", "28000")
    monkeypatch.setattr(qt, "OpsDB", lambda: db)
    monkeypatch.setattr(qt, "_resolve_single_stock", lambda s: ("601086", "国芳集团", False))

    # Gate 3: Opening live position auto-creates default hard STOP_LOSS alert (-10% for TRACK5)
    msg_open = qt.manage_portfolio_and_watchlist_context(
        action="open_position", stock="601086", price=10.00, shares=700, track="TRACK5_QUIET_TREND", account_type="LIVE_SHORT"
    )
    assert "买前止损已自动落锁" in msg_open and "9.00" in msg_open
    alerts = db.list_price_alerts(active_only=True)
    assert len(alerts) == 1
    assert alerts.iloc[0]["alert_type"] == "STOP_LOSS"
    assert abs(float(alerts.iloc[0]["trigger_px"]) - 9.00) < 1e-6

    # Gate 2: Realized loss of -630元 (-2.25% >= 2.0%) immediately activates daily sell-only lock!
    msg_close = qt.manage_portfolio_and_watchlist_context(action="close_position", stock="601086", price=9.10, note="止损")
    assert "当日亏损封盘锁已触发" in msg_close
    locked, reason = lg.is_daily_sell_only_locked(ops=db)
    assert locked is True and "2.0%" in reason

    # Buy query MUST be hard-blocked immediately by Gate 2 without hitting LLM
    hit = bot._check_anti_tilt_hard_gates("今天全市场还有什么票可以买一手吗？", [], ops=db)
    assert hit is not None and "当日亏损封盘锁" in hit[0]


def test_preclose_1445_three_line_card_silent_when_flat_or_t1_locked(tmp_path: Path, monkeypatch):
    """P0-B4: 14:45 pre-close card stays silent when flat or T+1 locked, and fires 3-line decision card for sellable holdings."""
    db = OpsDB(db_path=tmp_path / "ops_pc.db")
    now_dt = datetime(2026, 12, 19, 14, 45, 0)

    # 1. Flat -> None
    assert lg.build_holdings_brief_markdown("PRE_CLOSE", ops=db, now=now_dt) is None

    # 2. Only today's T+1 locked position -> None
    db.execute(
        "INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at) "
        "VALUES ('601086', '国芳集团', 'SHORT_SWING', 'LIVE_SHORT', '2026-12-19', 10.00, 500, 0.20, 'OPEN', '2026-12-19 09:40:00')"
    )
    monkeypatch.setattr(lg, "fetch_auction_batch", lambda codes: pd.DataFrame([{"code": "601086", "last_px": 10.10, "open_px": 10.0, "pre_close": 9.9, "vwap": 10.05}]))
    assert lg.build_holdings_brief_markdown("PRE_CLOSE", ops=db, now=now_dt) is None

    # 3. Sellable pre-today position -> crisp 3-line decision card
    db.execute(
        "INSERT INTO positions (code, name, track, account_type, entry_date, entry_price, shares, pos_pct, status, updated_at) "
        "VALUES ('000063', '中兴通讯', 'TRACK5_QUIET_TREND', 'LIVE_SHORT', '2026-12-10', 30.00, 300, 0.30, 'OPEN', '2026-12-10 10:00:00')"
    )
    monkeypatch.setattr(
        lg,
        "fetch_auction_batch",
        lambda codes: pd.DataFrame(
            [
                {"code": "601086", "last_px": 10.10, "open_px": 10.0, "pre_close": 9.9, "vwap": 10.05},
                {"code": "000063", "last_px": 31.20, "open_px": 30.5, "pre_close": 30.6, "vwap": 31.0},
            ]
        ),
    )
    built = lg.build_holdings_brief_markdown("PRE_CLOSE", ops=db, now=now_dt)
    assert built is not None
    title, _, md = built
    assert "14:45" in title and "1 只可处置" in title
    assert "000063" in md and "14:45 决断" in md
    assert "601086" not in md


def test_ic_l1_skips_tavily_and_weights_unlock_per_horizon_at_n15(tmp_path: Path):
    """P0-B5: L1 skips 5-way external web search; IC dynamic weights aggregate per-horizon (regime='ALL') to unlock at N=15."""
    ops = OpsDB(tmp_path / "ops_ic.db")
    wh = DuckDBWarehouse(base_dir=tmp_path / "empty_pq")

    fake_q = {"000063": {"code": "000063", "name": "中兴通讯", "last_px": 32.0, "pre_close": 31.5, "open_px": 31.6, "high_px": 32.2, "low_px": 31.4, "pct": 1.59, "amount_yi": 15.0, "turnover_pct": 1.2, "quote_ts": "20261219150000"}}
    fake_ann = pd.DataFrame([{"ann_id": "A1", "publish_ts": "2026-12-18 18:00:00", "title": "常规公告", "is_neg_veto": 0, "is_excluded": 0}])

    with patch.object(fb, "fetch_stock_web_intelligence", side_effect=AssertionError("L1 must NOT call Tavily web search!")), \
         patch.object(dv, "fetch_orderbook_l1", return_value=fake_q), \
         patch.object(dv, "fetch_stock_kline_dual", return_value=pd.DataFrame()), \
         patch.object(dv, "fetch_stock_announcements", return_value=fake_ann), \
         patch.object(dv, "fetch_stock_fundamentals", return_value={"valuation": {"pe_dyn": 20.0}}), \
         patch.object(dv, "fetch_stock_risk_profile", return_value={"pledge_ratio_pct": 0.0}), \
         patch.object(dv, "evaluate_stock_risk_gate", return_value={"status": "PASS", "red_reasons": [], "yellow_reasons": []}):
        res = de.run_l1_quick_screen(
            "000063",
            ops=ops,
            wh=wh,
            llm_caller=lambda sp, up, **kw: 'ok\n```json\n{"decision":"PASS_TO_L2","stance":"WATCH","risk_level":"LOW","summary":"基本面健康"}\n```',
        )
    assert res["decision"] == "PASS_TO_L2"
    assert res["pass_to_l2"] is True

    # Direct L2 natural-language parser
    assert bot._parse_direct_ic_l2_request("/ic 000063 LONG") == ("000063", "LONG_60D")
    assert bot._parse_direct_ic_l2_request("深度调研 000063") == ("000063", "MID_20D")
    assert bot._parse_direct_ic_l2_request("投委会报告列表") is None

    # Weight bucketing: 15 settled opinions spread across 4 different regimes MUST unlock dynamic weight for horizon!
    regimes = ["S0_MELTDOWN", "S1_ICE_SWITCH", "S2_ACCELERATE", "S3_DIVERGE"]
    for i in range(15):
        sid = f"S_{i}"
        ops.execute(
            "INSERT INTO ic_sessions (session_id, code, name, as_of_date, mode, horizon, data_health, regime_state, base_price, final_rating, created_at) "
            "VALUES (?, '000063', '中兴通讯', '2026-12-01', 'L2_MID', 'MID_20D', 'PASS', ?, 30.0, 'BUY', '2026-12-01 18:00:00')",
            (sid, regimes[i % 4]),
        )
        ops.execute(
            "INSERT INTO ic_agent_opinions (session_id, agent_id, horizon, stance, confidence, score_20d, brier_score, outcome_tag, created_at) "
            "VALUES (?, 'value_pm', 'MID_20D', 'BUY', 80.0, 12.0, 0.04, 'HIT', '2026-12-01 18:00:00')",
            (sid,),
        )
    updated = gr.recompute_ic_agent_weights(ops=ops)
    assert len(updated) == 1
    assert updated[0]["regime_state"] == "ALL"
    assert updated[0]["sample_n"] == 15
    assert updated[0]["weight"] > 0.20

    w_map = ps.get_agent_weights(ops=ops, regime_state="S0_MELTDOWN", horizon="MID_20D")
    assert w_map["value_pm"]["is_dynamic"] is True
    assert w_map["value_pm"]["sample_n"] == 15
