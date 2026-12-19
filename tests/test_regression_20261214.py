from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.bot.feishu_ai_bot import _build_bear_critic_evidence, _is_catchup_command
from src.bot.live_guardian import (
    build_holdings_brief_markdown,
    compute_account_cash_summary,
    get_account_total_yuan,
    run_scheduler_tick,
)
from src.bot.quant_tools import (
    get_positions_context,
    manage_portfolio_and_watchlist_context,
    screen_full_market_stocks_context,
)
from src.collectors import em_kline
from src.infra.storage import OpsDB
from src.jobs.catchup_sync import check_data_freshness
from src.jobs.job_auction_0925 import run_auction_0925
from src.strategy.second_wave import evaluate_second_wave_pool


def test_sohu_preferred_for_short_window_large_batch():
    """Large (>50 stocks) short-window (<=90d) backfill must prefer Sohu multi-stock batch API directly."""
    meta_df = pd.DataFrame(
        {
            "code": [f"{600000 + i:06d}" for i in range(60)],
            "name": [f"股票{i}" for i in range(60)],
            "industry": ["电力"] * 60,
        }
    )
    fake_sohu = pd.DataFrame(
        {
            "trade_date": ["2026-12-11"] * 60,
            "code": meta_df["code"].tolist(),
            "close_raw": [10.0] * 60,
            "adj_factor": [1.0] * 60,
        }
    )
    with patch("src.collectors.em_kline._is_em_kline_in_cooldown", return_value=False), patch(
        "src.collectors.em_kline.fetch_sohu_kline_batch", return_value=fake_sohu
    ) as mock_sohu, patch("src.collectors.em_kline.fetch_stock_kline_dual") as mock_dual:
        res = em_kline.fetch_kline_batch(meta_df, beg="20261115", end="20261211", workers=4)
    assert len(res) == 60
    assert mock_sohu.call_count == 1
    assert mock_dual.call_count == 0


def test_auction_0925_auto_refreshes_stale_watchlist(tmp_path: Path):
    """If watchlist_0925 was frozen from 2026-12-09 while daily_signals has 2026-12-11,
    run_auction_0925 MUST detect staleness and re-run run_pre_market before evaluating!
    """
    db = OpsDB(db_path=tmp_path / "ops_auc.db")
    db.set_setting("pre_market_sig_date:2026-12-14", "2026-12-09")
    db.upsert_df(
        "watchlist_0925",
        pd.DataFrame(
            [
                {
                    "trade_date": "2026-12-14",
                    "code": "002076",
                    "name": "星光股份",
                    "role": "MID_ACTIVE",
                    "track": "TRACK1_RELAY",
                    "prev_close": 2.46,
                    "prev_amount": 1e8,
                    "pit_free_yi": 22.0,
                    "main_theme": "量子科技",
                    "is_yizi_prev": 0,
                    "open_min_pct": 2.0,
                    "open_max_pct": 7.5,
                }
            ]
        ),
    )
    db.upsert_df(
        "daily_signals",
        pd.DataFrame(
            [
                {
                    "trade_date": "2026-12-11",
                    "code": "603370",
                    "name": "华新精科",
                    "track": "TRACK1_RELAY",
                    "role": "SPACE_LEADER",
                    "stage": "3板(换手)",
                    "main_theme": "人形机器人",
                    "theme_tier": "人形机器人[6家|3-2-1]",
                    "capital_score": 1.6,
                    "pit_free_yi": 15.7,
                    "price_raw": 30.23,
                    "reg_status": "GREEN",
                    "boards_left": 4.3,
                    "catalyst_tag": "NONE",
                    "neg_flag": 0,
                    "open_min_px": 30.84,
                    "open_max_px": 32.49,
                    "auc_amt_min_yi": 0.19,
                    "auc_amt_max_yi": 0.70,
                    "pos_cap": 0.12,
                    "regime_state": "S1_NORMAL",
                    "action_note": "test",
                    "created_at": "2026-12-14 08:58:26",
                }
            ]
        ),
    )

    refreshed = {"called": False}

    def _fake_pre_market(td):
        refreshed["called"] = True
        db.execute("DELETE FROM watchlist_0925 WHERE trade_date = ?", (td,))
        db.upsert_df(
            "watchlist_0925",
            pd.DataFrame(
                [
                    {
                        "trade_date": td,
                        "code": "603370",
                        "name": "华新精科",
                        "role": "SPACE_LEADER",
                        "track": "TRACK1_RELAY",
                        "prev_close": 30.23,
                        "prev_amount": 3.19e8,
                        "pit_free_yi": 15.7,
                        "main_theme": "人形机器人",
                        "is_yizi_prev": 0,
                        "open_min_pct": 2.0,
                        "open_max_pct": 7.5,
                    }
                ]
            ),
        )
        db.set_setting(f"pre_market_sig_date:{td}", "2026-12-11")
        return {"trade_date": td, "watchlist": 1, "sig_date": "2026-12-11"}

    fake_quotes = pd.DataFrame(
        [
            {
                "code": "603370",
                "name": "华新精科",
                "pre_close": 30.23,
                "open_px": 32.47,
                "last_px": 32.47,
                "open_pct": 7.41,
                "auc_amt_yi": 0.35,
            }
        ]
    )
    with patch("src.jobs.job_auction_0925.OpsDB", return_value=db), patch(
        "src.jobs.job_pre_market.run_pre_market", side_effect=_fake_pre_market
    ), patch("src.jobs.job_auction_0925.fetch_auction_batch", return_value=fake_quotes):
        out = run_auction_0925(trade_date="2026-12-14", push_feishu=False)

    assert refreshed["called"] is True
    assert out["go"] == 1
    decs = db.query_df("SELECT code, decision FROM auction_decisions WHERE trade_date = '2026-12-14'")
    assert decs["code"].tolist() == ["603370"]


def test_track4_blocks_early_open_buy_signal_and_uses_live_industry_lu(tmp_path: Path):
    """002565 at 09:38 must NOT trigger BUY_SIGNAL (early-open 15m guard), and after 09:45 MUST check LIVE
    industry limit-ups (not stale T-1=4!) and intraday VWAP hold.
    """
    db = OpsDB(db_path=tmp_path / "ops_t4.db")
    db.upsert_watchlist("002565", "顺灏股份", "SHORT", "轨四二波观察")

    dates = [f"2026-11-{d:02d}" for d in range(20, 30)] + [
        "2026-12-01",
        "2026-12-02",
        "2026-12-03",
        "2026-12-04",
        "2026-12-07",
        "2026-12-08",
        "2026-12-09",
        "2026-12-10",
        "2026-12-11",
    ]
    n = len(dates)
    # 12-02 is last limit-up (idx = n - 8 -> T+7 in EOD, T+8 live)
    closes = [7.5] * (n - 9) + [9.75, 10.73, 10.39, 9.35, 8.48, 9.01, 8.67, 8.68, 8.44]
    highs = [c + 0.10 for c in closes]
    is_lu = [0] * (n - 9) + [1, 1, 0, 0, 0, 0, 0, 0, 0]
    streaks = [0] * (n - 9) + [3, 4, 0, 0, 0, 0, 0, 0, 0]
    # Peak ~25e8 on 12-02..12-04; healthy shrink 6.8e8 (27% <= 35%) on 12-10
    amounts = [10e8] * (n - 9) + [18e8, 25e8, 22e8, 18e8, 11e8, 12e8, 8.3e8, 6.8e8, 7.1e8]
    bars = pd.DataFrame(
        {
            "trade_date": dates,
            "code": ["002565"] * n,
            "name": ["顺灏股份"] * n,
            "board": ["sz_main"] * n,
            "is_st": [0] * n,
            "open_raw": closes,
            "high_raw": highs,
            "low_raw": [c - 0.10 for c in closes],
            "close_raw": closes,
            "adj_factor": [1.0] * n,
            "amount": amounts,
            "turnover": [8.0] * n,
            "is_limit_up": is_lu,
            "streak_days": streaks,
            "industry": ["包装印刷"] * n,
        }
    )

    class _FakeWH:
        def has_table(self, name: str) -> bool:
            return name == "daily_bars"

        def query(self, sql: str, params=None):
            if "WHERE code = ?" in sql:
                return bars.copy()
            if "GROUP BY industry" in sql:
                # Stale T-1 had 4 limit-ups in 包装印刷!
                return pd.DataFrame([{"industry": "包装印刷", "cnt": 4}])
            return pd.DataFrame()

    # Live quote breaking above MA5 (~8.73) and prev_high (8.54) with expanded volume
    live_q_above_vwap = pd.DataFrame(
        [{"code": "002565", "name": "顺灏股份", "last_px": 8.90, "pre_close": 8.44, "vwap": 8.80, "auc_amt_yi": 3.50}]
    )
    live_q_below_vwap = pd.DataFrame(
        [{"code": "002565", "name": "顺灏股份", "last_px": 8.90, "pre_close": 8.44, "vwap": 9.05, "auc_amt_yi": 3.50}]
    )

    def _mock_live_ind(lu_cnt: int):
        snap = pd.DataFrame([{"code": "002565", "close_raw": 8.90}])
        stats = {"ind_lu_df": pd.DataFrame([{"industry": "包装印刷", "lu_main_cnt": lu_cnt}])}
        return (
            patch("src.bot.quant_tools._get_live_market_snapshot_bundle", return_value=(snap, "10:00", "INTRADAY", False)),
            patch("src.bot.quant_tools._compute_snapshot_breadth_and_industries", return_value=stats),
        )

    # Case 1: 09:38:28 (within first 15m) -> MUST block BUY_SIGNAL even if live industry has 3 limit-ups!
    p1, p2 = _mock_live_ind(3)
    with patch("src.strategy.second_wave.DuckDBWarehouse", return_value=_FakeWH()), patch(
        "src.collectors.auction_quote.fetch_auction_batch", return_value=live_q_above_vwap
    ), p1, p2:
        items_0938 = evaluate_second_wave_pool(
            ops=db, include_live_quotes=True, auto_discover=False, now=datetime(2026, 12, 14, 9, 38, 28)
        )
    assert items_0938[0]["stage_code"] == "WINDOW_WAIT"
    assert "早盘试探破高" in items_0938[0]["stage_label"]

    # Case 2: 10:00:00 with LIVE 包装印刷 = 0 limit-ups (despite T-1=4!) -> MUST be ISOLATED_WATCH!
    p1, p2 = _mock_live_ind(0)
    with patch("src.strategy.second_wave.DuckDBWarehouse", return_value=_FakeWH()), patch(
        "src.collectors.auction_quote.fetch_auction_batch", return_value=live_q_above_vwap
    ), p1, p2:
        items_iso = evaluate_second_wave_pool(
            ops=db, include_live_quotes=True, auto_discover=False, now=datetime(2026, 12, 14, 10, 0, 0)
        )
    assert items_iso[0]["stage_code"] == "ISOLATED_WATCH"
    assert "今日实时同业" in items_iso[0]["stage_label"]

    # Case 3: 10:00:00 with LIVE 包装印刷 = 3 limit-ups BUT below VWAP -> MUST be WINDOW_WAIT!
    p1, p2 = _mock_live_ind(3)
    with patch("src.strategy.second_wave.DuckDBWarehouse", return_value=_FakeWH()), patch(
        "src.collectors.auction_quote.fetch_auction_batch", return_value=live_q_below_vwap
    ), p1, p2:
        items_vwap = evaluate_second_wave_pool(
            ops=db, include_live_quotes=True, auto_discover=False, now=datetime(2026, 12, 14, 10, 0, 0)
        )
    assert items_vwap[0]["stage_code"] == "WINDOW_WAIT"
    assert "冲高破均线回落" in items_vwap[0]["stage_label"]

    # Case 4: 10:00:00 with LIVE 包装印刷 = 3 limit-ups AND above VWAP -> legitimate BUY_SIGNAL!
    p1, p2 = _mock_live_ind(3)
    with patch("src.strategy.second_wave.DuckDBWarehouse", return_value=_FakeWH()), patch(
        "src.collectors.auction_quote.fetch_auction_batch", return_value=live_q_above_vwap
    ), p1, p2:
        items_ok = evaluate_second_wave_pool(
            ops=db, include_live_quotes=True, auto_discover=False, now=datetime(2026, 12, 14, 10, 0, 0)
        )
    assert items_ok[0]["stage_code"] == "BUY_SIGNAL"


def test_dynamic_account_capital_set_and_cash_summary(tmp_path: Path):
    """set_account_capital persists new equity in ops.db, updates pos_pct, and overrides 25000 everywhere."""
    db = OpsDB(db_path=tmp_path / "ops_cap.db")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('600595', '中孚实业', 'SHORT_SWING', 'LIVE_SHORT', 'S1_NORMAL', '2026-12-03', 4.622, 800, 0.148, 'OPEN', '2026-12-14 10:00:00')
        """
    )
    db.upsert_df(
        "regime_history",
        pd.DataFrame(
            [
                {
                    "trade_date": "2026-12-11",
                    "state": "S1_NORMAL",
                    "max_board": 5,
                    "fb_cnt": 28,
                    "promo_2to3": 0.38,
                    "zt_prem_close": 2.1,
                    "nuclear_cnt": 3,
                    "dt_cnt": 6,
                    "mkt_amt_tril": 1.5,
                    "cap_zt_cnt": 2,
                    "track1_cap": 0.20,
                    "track2_cap": 0.25,
                    "cooldown_active": 0,
                    "reason": "test",
                }
            ]
        ),
    )

    assert get_account_total_yuan(db) == 25000.0
    with patch("src.bot.quant_tools.OpsDB", return_value=db):
        out = manage_portfolio_and_watchlist_context(action="set_account_capital", total_capital_yuan=21535.0)
    assert "21535" in out
    assert get_account_total_yuan(db) == 21535.0

    ci = compute_account_cash_summary(db)
    assert ci["total_yuan"] == 21535.0
    assert abs(ci["regime_short_cap_yuan"] - 21535.0 * 0.20) < 1.0
    pos_row = db.query_df("SELECT pos_pct FROM positions WHERE code = '600595'").iloc[0]
    assert abs(float(pos_row["pos_pct"]) - (800 * 4.622 / 21535.0)) < 0.002

    ctx = get_positions_context(ops=db, now=datetime(2026, 12, 14, 21, 0, 0))
    assert "21535" in ctx
    assert "25000" not in ctx


def test_bear_critic_evidence_compaction_keeps_all_stocks_and_breadth():
    """Multi-stock queries with verbose (NONE) announcements must NEVER drop stock #2 or full-market breadth!"""
    none_spam = "\n".join(
        f"  - [2026-12-0{i}] (NONE) 冰山冷热:股票交易异常波动暨风险提示公告很长的占位文字" * 2 for i in range(1, 9)
    )
    chunk_pref = f"[PREFETCHED_GROUND_TRUTH]\n【个股穿透诊断：000530】\n冰山冷热现价 13.70(+6.28%)\n【今日盘中实时同行业热度】通用设备主板涨停=3家\n【近期东财公告（近12条）】命中硬催化 0 条，命中负面排雷 0 条：\n{none_spam}"
    chunk_s2 = f"[TOOL:get_stock_xray {{\"stock\": \"002565\"}}]\n【个股穿透诊断：002565】\n顺灏股份现价 8.45(+0.12%)｜获利盘 15.3%\n【近期东财公告（近12条）】命中硬催化 0 条，命中负面排雷 0 条：\n{none_spam}"
    chunk_mkt = "[TOOL:get_market_regime_and_breadth {}]\n【今日盘中实时全市场广度】有效标的 5219 只｜上涨 3142 家｜非ST涨停 43 家（主板 39 家）"

    with patch(
        "src.bot.live_guardian.compute_account_cash_summary",
        return_value={
            "total_yuan": 21535.0,
            "long_yuan": 5864.0,
            "short_yuan": 7948.0,
            "avail_cash_yuan": 7723.0,
            "regime_state": "S1_NORMAL",
            "regime_t1_cap": 0.20,
            "regime_short_cap_yuan": 4307.0,
            "remaining_short_budget_yuan": 0.0,
        },
    ):
        ev = _build_bear_critic_evidence(["[CLOCK]", chunk_pref, chunk_s2, chunk_mkt], max_chars=6500)

    assert "总资产=21535元" in ev
    assert "剩余可新开短线预算=0元" in ev
    assert "000530" in ev
    assert "002565" in ev and "8.45" in ev
    assert "非ST涨停 43 家" in ev
    assert "(NONE)" not in ev


def test_catchup_command_and_weekend_aware_freshness(tmp_path: Path):
    """'更新最新的数据' triggers catchup command; freshness warning counts weekdays (excludes Sat/Sun)."""
    assert _is_catchup_command("更新最新的数据") is True
    assert _is_catchup_command("更新最新数据") is True
    assert _is_catchup_command("同步最新的数据") is True
    assert _is_catchup_command("更新最新的数据了吗？") is False

    db = OpsDB(db_path=tmp_path / "ops_fresh.db")
    db.upsert_df(
        "regime_history",
        pd.DataFrame(
            [
                {
                    "trade_date": "2026-12-09",
                    "state": "S1_ICE_SWITCH",
                    "max_board": 5,
                    "fb_cnt": 14,
                    "promo_2to3": 0.45,
                    "zt_prem_close": 1.0,
                    "nuclear_cnt": 2,
                    "dt_cnt": 8,
                    "mkt_amt_tril": 1.42,
                    "cap_zt_cnt": 1,
                    "track1_cap": 0.25,
                    "track2_cap": 0.20,
                    "cooldown_active": 0,
                    "reason": "test",
                }
            ]
        ),
    )

    class _FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 14, 8, 36, 0)

    with patch("src.jobs.catchup_sync.datetime", _FakeDT):
        is_fresh, banner = check_data_freshness(db)
    assert is_fresh is False
    assert "不含周末约缺 2 个交易日" in banner


def test_premarket_holdings_brief_never_labels_prior_day_as_auction(tmp_path: Path):
    """At 08:36 before 09:15, holdings_brief must NOT mislabel yesterday's volume as '竞价额'."""
    db = OpsDB(db_path=tmp_path / "ops_pm.db")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('600595', '中孚实业', 'SHORT_SWING', 'LIVE_SHORT', 'S1_NORMAL', '2026-12-03', 4.65, 1000, 0.19, 'OPEN', '2026-12-03 10:00:00')
        """
    )
    fake_q = pd.DataFrame(
        [
            {
                "code": "600595",
                "name": "中孚实业",
                "last_px": 4.57,
                "open_px": 4.54,
                "high_px": 4.60,
                "vwap": 4.53,
                "pre_close": 4.63,
                "auc_amt_yi": 2.38,
            }
        ]
    )
    with patch("src.bot.live_guardian.fetch_auction_batch", return_value=fake_q), patch(
        "src.bot.live_guardian.DuckDBWarehouse.has_table", return_value=False
    ):
        built = build_holdings_brief_markdown(stage="MANUAL", ops=db, now=datetime(2026, 12, 14, 8, 36, 0))
    assert built is not None
    md = built[2]
    assert "上一收盘成交" in md
    assert "今日集合竞价尚未开始" in md
    assert "竞价额 `2.38亿`" not in md


def test_reduce_position_syncs_alert_share_counts_and_review_note(tmp_path: Path):
    """Partial reduce_position auto-updates old share counts in remaining ACTIVE alerts & review_note."""
    db = OpsDB(db_path=tmp_path / "ops_red.db")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, review_note, status, updated_at)
        VALUES ('600595', '中孚实业', 'SHORT_SWING', 'LIVE_SHORT', 'S1_NORMAL', '2026-12-03', 4.622, 1500, 0.32, '合计1500股按纪律跟踪', 'OPEN', '2026-12-14 09:30:00')
        """
    )
    aid = db.add_price_alert(
        code="600595",
        trigger_px=4.97,
        direction="GTE",
        alert_type="TAKE_PROFIT",
        action_text="中孚实业触及4.97：按1500股全部了结处理",
        name="中孚实业",
    )
    with patch("src.bot.quant_tools.OpsDB", return_value=db), patch(
        "src.bot.quant_tools._resolve_single_stock", return_value=("600595", "中孚实业", False)
    ):
        msg = manage_portfolio_and_watchlist_context(
            action="reduce_position", stock="600595", shares=700, price=4.69, note="减仓700股"
        )
    assert "已自动同步旧提醒股数为剩余 `800` 股" in msg
    al = db.query_df("SELECT action_text FROM price_alerts WHERE alert_id = ?", (aid,)).iloc[0]["action_text"]
    assert "剩余800股" in al and "1500股" not in al
    rnote = db.query_df("SELECT review_note FROM positions WHERE code = '600595' AND status = 'OPEN'").iloc[0]["review_note"]
    assert "当前剩余800股" in rnote


def test_screen_full_market_no_capital_hide_dual_vol_ratio_and_sealed_leaders():
    """screen_full_market_stocks defaults to max_one_lot_yuan=0 (no capital hide), shows both vs昨/vs5日 vol ratios,
    labels intraday projections explicitly, and lists sealed limit-up mainline leaders instead of hiding them.
    """
    fake_res = {
        "as_of": "2026-12-14 10:13",
        "mode": "intraday_breakout",
        "total_scanned": 3053,
        "matched": 1,
        "sealed_lu_excluded": 33,
        "is_intraday_proj": True,
        "sealed_lu_leaders": [
            {
                "code": "603370",
                "name": "华新精科",
                "industry": "电机Ⅱ",
                "ind_lu_cnt": 3,
                "price": 33.25,
                "pct": 9.99,
                "one_lot_yuan": 3325,
                "prev_streak": 3,
            }
        ],
        "items": [
            {
                "code": "000600",
                "name": "建投能源",
                "industry": "电力",
                "ind_lu_cnt": 6,
                "price": 6.25,
                "pct": 4.34,
                "one_lot_yuan": 625,
                "float_yi": 65.0,
                "amt_yi": 2.61,
                "raw_amt_yi": 1.18,
                "is_intraday_proj": True,
                "vol_ratio_1d": 1.32,
                "vol_ratio_5d": 2.85,
                "turn_pct": 3.9,
                "gain60_pct": -20.7,
                "dd60_pct": -25.0,
                "rps_120": 8.0,
                "ma20": 6.03,
                "is_lu": 0,
                "lu_10d": 0,
                "profit_ratio_pct": 23.0,
                "prev_streak": 0,
                "score": 55.0,
            }
        ],
    }
    with patch("src.strategy.market_screener.screen_full_market_mainboard", return_value=fake_res) as mock_scr, patch(
        "src.bot.quant_tools._get_live_session_meta", return_value=(False, "CLOSED", "休市", False)
    ), patch("src.bot.quant_tools.get_account_total_yuan", return_value=21535.0):
        txt = screen_full_market_stocks_context(mode="intraday_breakout")
    assert mock_scr.call_args.kwargs["max_one_lot_yuan"] == 0.0
    assert "累计`1.18亿`(折算全天`2.61亿`)" in txt
    assert "折算换手 `3.9%`" in txt
    assert "vs昨`1.32x`/vs5日`2.85x`" in txt
    assert "主线已封涨停前排" in txt and "603370" in txt


def test_scheduler_retires_negative_expectancy_radars_and_retries_preclose_on_failure(tmp_path: Path):
    """P0 Red-Team Audit: 09:40/10:05 radars & 11:31 midday card are retired; active slots still retry cleanly on failure."""
    from src.bot import live_guardian as lg

    db = OpsDB(db_path=tmp_path / "ops_sched.db")
    slot = "holdings_preclose"
    lg._RAN_SLOTS.discard(("2026-12-15", slot))
    lg._SLOT_FAIL_COUNTS.pop(("2026-12-15", slot), None)
    lg._SLOT_LAST_FAIL_TS.pop(("2026-12-15", slot), None)
    try:
        with patch("src.bot.live_guardian.is_today_a_share_trading_day", return_value=True):
            assert "intraday_radar_0940" not in run_scheduler_tick(now=datetime(2026, 12, 15, 9, 41, 0), ops=db)
            assert "intraday_radar_1005" not in run_scheduler_tick(now=datetime(2026, 12, 15, 10, 6, 0), ops=db)
            assert "holdings_midday" not in run_scheduler_tick(now=datetime(2026, 12, 15, 11, 32, 0), ops=db)

        with patch("src.bot.live_guardian.is_today_a_share_trading_day", return_value=True), patch(
            "src.bot.live_guardian.build_holdings_brief_markdown", return_value=("⏰ 14:45 尾盘持仓生死签", "orange", "test")
        ), patch("src.bot.live_guardian.send_feishu_card", return_value=False):
            ran_fail = run_scheduler_tick(now=datetime(2026, 12, 15, 14, 46, 0), ops=db)
        assert slot not in ran_fail
        assert ("2026-12-15", slot) not in lg._RAN_SLOTS
        assert lg._SLOT_FAIL_COUNTS.get(("2026-12-15", slot)) == 1

        # Simulate 120s backoff elapsed so retry fires cleanly
        lg._SLOT_LAST_FAIL_TS[("2026-12-15", slot)] = 0.0
        with patch("src.bot.live_guardian.is_today_a_share_trading_day", return_value=True), patch(
            "src.bot.live_guardian.build_holdings_brief_markdown", return_value=("⏰ 14:45 尾盘持仓生死签", "orange", "test")
        ), patch("src.bot.live_guardian.send_feishu_card", return_value=True) as mock_send:
            ran = run_scheduler_tick(now=datetime(2026, 12, 15, 14, 49, 0), ops=db)
        assert slot in ran
        assert "14:45" in mock_send.call_args.args[0]
    finally:
        lg._RAN_SLOTS.discard(("2026-12-15", slot))
        lg._SLOT_FAIL_COUNTS.pop(("2026-12-15", slot), None)
        lg._SLOT_LAST_FAIL_TS.pop(("2026-12-15", slot), None)


def test_sohu_required_dates_coverage_gate_rejects_stale_and_falls_back():
    """Sohu returning 100% codes for T-2 but 0% for required_dates=[T-1] MUST be rejected and fall back."""
    meta_df = pd.DataFrame(
        {
            "code": [f"{600000 + i:06d}" for i in range(60)],
            "name": [f"股票{i}" for i in range(60)],
            "industry": ["电力"] * 60,
        }
    )
    stale_sohu = pd.DataFrame(
        {
            "trade_date": ["2026-12-10"] * 60,
            "code": meta_df["code"].tolist(),
            "close_raw": [10.0] * 60,
            "adj_factor": [1.0] * 60,
        }
    )

    def _fake_dual(code, beg, end, name="", industry="", session=None, **kwargs):
        return pd.DataFrame(
            [{"trade_date": "2026-12-11", "code": code, "close_raw": 10.5, "adj_factor": 1.0}]
        )

    with patch("src.collectors.em_kline._is_em_kline_in_cooldown", return_value=True), patch(
        "src.collectors.em_kline.fetch_sohu_kline_batch", return_value=stale_sohu
    ) as mock_sohu, patch("src.collectors.em_kline.fetch_stock_kline_dual", side_effect=_fake_dual) as mock_dual:
        res = em_kline.fetch_kline_batch(
            meta_df, beg="20261209", end="20261211", workers=2, required_dates=["2026-12-11"]
        )
    assert mock_sohu.call_count == 1
    assert mock_dual.call_count == 60
    assert (res["trade_date"] == "2026-12-11").all()


def test_s0_meltdown_zero_signals_never_resurrects_t2_and_stale_wl_fail_closed(tmp_path: Path):
    """When T-1 (2026-12-11) is S0_MELTDOWN with 0 signals, run_pre_market MUST NOT resurrect T-2 (2026-12-10) signals;
    and run_auction_0925 MUST fail closed if stale watchlist auto-refresh raises!
    """
    from src.jobs.job_pre_market import run_pre_market

    db = OpsDB(db_path=tmp_path / "ops_s0.db")
    db.upsert_df(
        "regime_history",
        pd.DataFrame(
            [
                {
                    "trade_date": "2026-12-11",
                    "state": "S0_MELTDOWN",
                    "max_board": 2,
                    "fb_cnt": 5,
                    "promo_2to3": 0.1,
                    "zt_prem_close": -2.5,
                    "nuclear_cnt": 12,
                    "dt_cnt": 25,
                    "mkt_amt_tril": 1.1,
                    "cap_zt_cnt": 0,
                    "track1_cap": 0.0,
                    "track2_cap": 0.0,
                    "cooldown_active": 1,
                    "reason": "meltdown",
                }
            ]
        ),
    )
    db.upsert_df(
        "daily_signals",
        pd.DataFrame(
            [
                {
                    "trade_date": "2026-12-10",
                    "code": "002076",
                    "name": "星光股份",
                    "track": "TRACK1_RELAY",
                    "role": "MID_ACTIVE",
                    "stage": "2板",
                    "main_theme": "量子科技",
                    "theme_tier": "量子科技[3家]",
                    "capital_score": 1.2,
                    "pit_free_yi": 20.0,
                    "price_raw": 2.46,
                    "reg_status": "GREEN",
                    "boards_left": 5.0,
                    "catalyst_tag": "NONE",
                    "neg_flag": 0,
                    "open_min_px": 2.51,
                    "open_max_px": 2.64,
                    "auc_amt_min_yi": 0.1,
                    "auc_amt_max_yi": 0.5,
                    "pos_cap": 0.12,
                    "regime_state": "S1_NORMAL",
                    "action_note": "stale",
                    "created_at": "2026-12-10 18:00:00",
                }
            ]
        ),
    )

    class _EmptyWH:
        def has_table(self, name: str) -> bool:
            return False

        def query(self, sql: str, params=None):
            return pd.DataFrame()

    with patch("src.jobs.job_pre_market.OpsDB", return_value=db), patch(
        "src.jobs.job_pre_market.DuckDBWarehouse", return_value=_EmptyWH()
    ):
        pm_res = run_pre_market("2026-12-14")
    assert pm_res["watchlist"] == 0
    assert pm_res["sig_date"] == "2026-12-11"
    assert db.get_setting("pre_market_sig_date:2026-12-14") == "2026-12-11"

    # Now plant a stale watchlist from 2026-12-10 and make run_pre_market raise -> MUST fail closed (0 GO/PASS)!
    db.set_setting("pre_market_sig_date:2026-12-14", "2026-12-10")
    db.upsert_df(
        "watchlist_0925",
        pd.DataFrame(
            [
                {
                    "trade_date": "2026-12-14",
                    "code": "002076",
                    "name": "星光股份",
                    "role": "MID_ACTIVE",
                    "track": "TRACK1_RELAY",
                    "prev_close": 2.46,
                    "prev_amount": 1e8,
                    "pit_free_yi": 20.0,
                    "main_theme": "量子科技",
                    "is_yizi_prev": 0,
                    "open_min_pct": 2.0,
                    "open_max_pct": 7.5,
                }
            ]
        ),
    )
    with patch("src.jobs.job_auction_0925.OpsDB", return_value=db), patch(
        "src.jobs.job_pre_market.run_pre_market", side_effect=RuntimeError("network down")
    ):
        auc_res = run_auction_0925(trade_date="2026-12-14", push_feishu=False)
    assert auc_res["go"] == 0 and auc_res["pass"] == 0


def test_track4_fail_closed_snapshot_missing_quote_and_ready_watch_gates(tmp_path: Path):
    """During live trading: snapshot failure fails closed (no T-1 fallback); missing quote -> WINDOW_WAIT;
    READY_WATCH rejects intraday plunge <= -4% or below VWAP.
    """
    db = OpsDB(db_path=tmp_path / "ops_t4_adv.db")
    db.upsert_watchlist("002565", "顺灏股份", "SHORT", "轨四二波观察")
    dates = [f"2026-11-{d:02d}" for d in range(20, 30)] + [
        "2026-12-01",
        "2026-12-02",
        "2026-12-03",
        "2026-12-04",
        "2026-12-07",
        "2026-12-08",
        "2026-12-09",
        "2026-12-10",
        "2026-12-11",
    ]
    n = len(dates)
    closes = [7.5] * (n - 9) + [9.75, 10.73, 10.39, 9.35, 8.48, 9.01, 8.67, 8.68, 8.85]
    highs = [c + 0.15 for c in closes]
    is_lu = [0] * (n - 9) + [1, 1, 0, 0, 0, 0, 0, 0, 0]
    streaks = [0] * (n - 9) + [3, 4, 0, 0, 0, 0, 0, 0, 0]
    amounts = [10e8] * (n - 9) + [18e8, 25e8, 22e8, 18e8, 11e8, 12e8, 8.3e8, 6.8e8, 6.9e8]
    bars = pd.DataFrame(
        {
            "trade_date": dates,
            "code": ["002565"] * n,
            "name": ["顺灏股份"] * n,
            "board": ["sz_main"] * n,
            "is_st": [0] * n,
            "open_raw": closes,
            "high_raw": highs,
            "low_raw": [c - 0.10 for c in closes],
            "close_raw": closes,
            "adj_factor": [1.0] * n,
            "amount": amounts,
            "turnover": [8.0] * n,
            "is_limit_up": is_lu,
            "streak_days": streaks,
            "industry": ["包装印刷"] * n,
        }
    )

    class _FakeWH:
        def has_table(self, name: str) -> bool:
            return name == "daily_bars"

        def query(self, sql: str, params=None):
            if "WHERE code = ?" in sql:
                return bars.copy()
            if "GROUP BY industry" in sql:
                return pd.DataFrame([{"industry": "包装印刷", "cnt": 4}])
            return pd.DataFrame()

    # 1. Snapshot exception during live session -> fail-closed (ind_lu_cnt=0 -> ISOLATED_WATCH, NOT BUY_SIGNAL!)
    live_q = pd.DataFrame(
        [{"code": "002565", "name": "顺灏股份", "last_px": 9.10, "pre_close": 8.85, "vwap": 9.00, "auc_amt_yi": 4.00}]
    )
    with patch("src.strategy.second_wave.DuckDBWarehouse", return_value=_FakeWH()), patch(
        "src.collectors.auction_quote.fetch_auction_batch", return_value=live_q
    ), patch("src.bot.quant_tools._get_live_market_snapshot_bundle", side_effect=RuntimeError("snap fail")):
        items_snap_err = evaluate_second_wave_pool(
            ops=db, include_live_quotes=True, auto_discover=False, now=datetime(2026, 12, 14, 10, 5, 0)
        )
    assert items_snap_err[0]["stage_code"] == "ISOLATED_WATCH"

    # 2. Missing live quote during live session -> WINDOW_WAIT
    with patch("src.strategy.second_wave.DuckDBWarehouse", return_value=_FakeWH()), patch(
        "src.collectors.auction_quote.fetch_auction_batch", return_value=pd.DataFrame()
    ), patch("src.bot.quant_tools._get_live_market_snapshot_bundle", side_effect=RuntimeError("snap fail")):
        items_noq = evaluate_second_wave_pool(
            ops=db, include_live_quotes=True, auto_discover=False, now=datetime(2026, 12, 14, 10, 5, 0)
        )
    assert items_noq[0]["stage_code"] == "WINDOW_WAIT"

    # 3. Intraday plunge -5% below VWAP -> MUST NOT be READY_WATCH
    plunge_q = pd.DataFrame(
        [{"code": "002565", "name": "顺灏股份", "last_px": 8.40, "pre_close": 8.85, "vwap": 8.70, "auc_amt_yi": 1.20}]
    )
    with patch("src.strategy.second_wave.DuckDBWarehouse", return_value=_FakeWH()), patch(
        "src.collectors.auction_quote.fetch_auction_batch", return_value=plunge_q
    ), patch(
        "src.bot.quant_tools._get_live_market_snapshot_bundle",
        return_value=(pd.DataFrame([{"code": "002565", "close_raw": 8.40}]), "10:05", "INTRADAY", False),
    ), patch(
        "src.bot.quant_tools._compute_snapshot_breadth_and_industries",
        return_value={"ind_lu_df": pd.DataFrame([{"industry": "包装印刷", "lu_main_cnt": 3}])},
    ):
        items_plunge = evaluate_second_wave_pool(
            ops=db, include_live_quotes=True, auto_discover=False, now=datetime(2026, 12, 14, 10, 5, 0)
        )
    assert items_plunge[0]["stage_code"] != "READY_WATCH"


def test_real_market_screener_adversarial_edge_cases():
    """Unmocked screen_full_market_mainboard tests: NaN streak_days, cand.empty still returns sealed_lu_leaders,
    narrow-industry multi-board dragon kept, 09:20 pre-open auction flag, and exact 0.12 dead-zone math.
    """
    from src.strategy.market_screener import screen_full_market_mainboard

    dates = [f"2026-10-{d:02d}" for d in range(1, 31)] + [f"2026-11-{d:02d}" for d in range(1, 31)] + ["2026-12-11"]
    rows = []
    for d in dates:
        rows.append(
            {
                "trade_date": d,
                "code": "603370",
                "name": "华新精科",
                "industry": "电机Ⅱ",
                "open_raw": 29.8,
                "high_raw": 30.2,
                "low_raw": 29.5,
                "close_raw": 30.0,
                "adj_factor": 1.0,
                "amount": 2.0e8,
                "turnover": 5.0,
                "mktcap_float_yi": 25.0,
                "is_limit_up": 1 if d == dates[-1] else 0,
                "streak_days": 2.0 if d == dates[-1] else 0.0,
            }
        )
        rows.append(
            {
                "trade_date": d,
                "code": "603371",
                "name": "空连板测试",
                "industry": "纺织",
                "open_raw": 19.8,
                "high_raw": 20.2,
                "low_raw": 19.5,
                "close_raw": 20.0,
                "adj_factor": 1.0,
                "amount": 1.5e8,
                "turnover": 4.0,
                "mktcap_float_yi": 30.0,
                "is_limit_up": 1 if d == dates[-1] else 0,
                "streak_days": float("nan") if d == dates[-1] else 0.0,
            }
        )
    hist_df = pd.DataFrame(rows)

    class _FakeWH:
        def has_table(self, name: str) -> bool:
            return name == "daily_bars"

        def query(self, sql: str, params=None):
            if "SELECT DISTINCT trade_date FROM daily_bars" in sql:
                return pd.DataFrame({"trade_date": list(reversed(dates))})
            if "FROM daily_bars" in sql:
                return hist_df.copy()
            return pd.DataFrame()

    # Live snap where both stocks are already sealed limit-up (cand is empty; 603370 has ind_lu_cnt=1 & prev_streak=2; 603371 has NaN streak_days)
    live_snap = pd.DataFrame(
        [
            {
                "code": "603370",
                "name": "华新精科",
                "board": "sh_main",
                "is_st": 0,
                "industry": "电机Ⅱ",
                "close_raw": 33.0,
                "pre_close_raw": 30.0,
                "pct": 10.0,
                "amount": 0.4e8,
                "turnover": 1.5,
            },
            {
                "code": "603371",
                "name": "空连板测试",
                "board": "sh_main",
                "is_st": 0,
                "industry": "纺织",
                "close_raw": 22.0,
                "pre_close_raw": 20.0,
                "pct": 10.0,
                "amount": 0.3e8,
                "turnover": 1.2,
            },
        ]
    )
    with patch("src.strategy.market_screener.DuckDBWarehouse", return_value=_FakeWH()):
        res = screen_full_market_mainboard(
            mode="intraday_breakout",
            live_snap=live_snap,
            snap_as_of="2026-12-14 09:20:00",
            now=datetime(2026, 12, 14, 9, 20, 0),
        )
    assert res["matched"] == 0
    assert res["is_pre_open_auction"] is True
    assert len(res["sealed_lu_leaders"]) == 1
    assert res["sealed_lu_leaders"][0]["code"] == "603370"

    # Verify exact single-cap dead-zone math (no stale 3000 floor!)
    fake_res = {
        "as_of": "2026-12-14 09:20",
        "mode": "intraday_breakout",
        "total_scanned": 3000,
        "matched": 2,
        "sealed_lu_excluded": 0,
        "is_intraday_proj": False,
        "is_pre_open_auction": True,
        "sealed_lu_leaders": [],
        "items": [
            {
                "code": "000600",
                "name": "建投能源",
                "industry": "电力",
                "ind_lu_cnt": 5,
                "price": 6.25,
                "pct": 4.0,
                "one_lot_yuan": 625,
                "float_yi": 60.0,
                "amt_yi": 2.0,
                "raw_amt_yi": 0.1,
                "is_intraday_proj": False,
                "is_pre_open_auction": True,
                "vol_ratio_1d": 1.2,
                "vol_ratio_5d": 1.5,
                "turn_pct": 3.0,
                "gain60_pct": -5.0,
                "dd60_pct": -10.0,
                "rps_120": 50.0,
                "ma20": 6.0,
                "is_lu": 0,
                "lu_10d": 0,
                "profit_ratio_pct": 60.0,
                "prev_streak": 0,
                "score": 60.0,
            },
            {
                "code": "000601",
                "name": "死区测试",
                "industry": "电力",
                "ind_lu_cnt": 5,
                "price": 14.0,
                "pct": 4.0,
                "one_lot_yuan": 1400,
                "float_yi": 60.0,
                "amt_yi": 2.0,
                "raw_amt_yi": 0.1,
                "is_intraday_proj": False,
                "is_pre_open_auction": True,
                "vol_ratio_1d": 1.2,
                "vol_ratio_5d": 1.5,
                "turn_pct": 3.0,
                "gain60_pct": -5.0,
                "dd60_pct": -10.0,
                "rps_120": 50.0,
                "ma20": 13.5,
                "is_lu": 0,
                "lu_10d": 0,
                "profit_ratio_pct": 60.0,
                "prev_streak": 0,
                "score": 59.0,
            },
        ],
    }
    with patch("src.strategy.market_screener.screen_full_market_mainboard", return_value=fake_res), patch(
        "src.bot.quant_tools._get_live_session_meta", return_value=(True, "INTRADAY", "集合竞价", False)
    ), patch("src.bot.quant_tools._get_live_market_snapshot_bundle", return_value=(None, "", "INTRADAY", False)), patch(
        "src.bot.quant_tools.get_account_total_yuan", return_value=21535.0
    ):
        txt = screen_full_market_stocks_context(mode="intraday_breakout")
    assert "竞价`0.10亿`" in txt
    # 625*4=2500 <= 2584 (not dead-zone), 1400*2=2800 > 2584 (dead-zone!)
    assert "000600" in txt and "(起买≥4手摊薄5元佣金)" in txt
    assert "000601" in txt and "佣金-上限死区" in txt


def test_radar_0940_uses_min_ind_lu_2_and_exact_deadzone_math(tmp_path: Path):
    """build_intraday_breakout_radar_markdown(EARLY_0940) passes min_ind_lu=2 and uses exact 0.12 dead-zone math."""
    from src.bot.live_guardian import build_intraday_breakout_radar_markdown

    db = OpsDB(db_path=tmp_path / "ops_radar.db")
    db.set_setting("account_total_yuan", "21535.00")
    fake_res = {
        "as_of": "2026-12-14 09:42",
        "mode": "intraday_breakout",
        "total_scanned": 3050,
        "matched": 2,
        "sealed_lu_excluded": 0,
        "sealed_lu_leaders": [],
        "items": [
            {
                "code": "000600",
                "name": "建投能源",
                "industry": "电力",
                "ind_lu_cnt": 2,
                "price": 6.25,
                "pct": 4.2,
                "one_lot_yuan": 625,
                "float_yi": 60.0,
                "amt_yi": 2.5,
                "raw_amt_yi": 0.4,
                "is_intraday_proj": True,
                "vol_ratio_1d": 1.4,
                "vol_ratio_5d": 1.8,
                "turn_pct": 3.5,
                "gain60_pct": 5.0,
                "rps_120": 55.0,
                "ma20": 6.0,
                "is_lu": 0,
            },
            {
                "code": "000601",
                "name": "死区测试",
                "industry": "电力",
                "ind_lu_cnt": 2,
                "price": 14.0,
                "pct": 4.2,
                "one_lot_yuan": 1400,
                "float_yi": 60.0,
                "amt_yi": 2.5,
                "raw_amt_yi": 0.4,
                "is_intraday_proj": True,
                "vol_ratio_1d": 1.4,
                "vol_ratio_5d": 1.8,
                "turn_pct": 3.5,
                "gain60_pct": 5.0,
                "rps_120": 55.0,
                "ma20": 13.5,
                "is_lu": 0,
            },
        ],
    }
    fake_snap = pd.DataFrame(
        [
            {
                "code": "000600",
                "name": "建投能源",
                "board": "sz_main",
                "is_st": 0,
                "industry": "电力",
                "close_raw": 6.25,
                "pre_close_raw": 6.00,
                "pct": 4.2,
                "amount": 0.4e8,
            }
        ]
    )
    with patch(
        "src.bot.quant_tools._get_live_market_snapshot_bundle",
        return_value=(fake_snap, "2026-12-14 09:42", "INTRADAY", False),
    ), patch("src.strategy.market_screener.screen_full_market_mainboard", return_value=fake_res) as mock_scr:
        built = build_intraday_breakout_radar_markdown(
            stage="EARLY_0940", ops=db, now=datetime(2026, 12, 14, 9, 42, 0)
        )
    assert built is not None
    assert mock_scr.call_args.kwargs["min_ind_lu"] == 2
    md = built[2]
    # 6.25 (625/lot): min 4 lots = 2500 <= 2584 -> NO dead-zone; 14.00 (1400/lot): 2 lots = 2800 > 2584 -> dead-zone!
    assert "000600" in md and "000601" in md
    for ln in md.splitlines():
        if "000600" in ln:
            assert "死区" not in ln
        if "000601" in ln:
            assert "佣金-上限死区" in ln


def test_set_account_capital_zero_cash_cost_basis_and_l2_cleanup(tmp_path: Path):
    """set_account_capital(available_cash_yuan=...) supports 0 (满仓), uses exact cost basis matching
    compute_account_cash_summary (zero PnL drift!), and archives all stale non-seed USER_PREF asset memories.
    """
    db = OpsDB(db_path=tmp_path / "ops_cap_adv.db")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('000063', '中兴通讯', 'LONG_CORE', 'LONG_CORE', 'S1_NORMAL', '2026-11-01', 29.32, 200, 0.25, 'OPEN', '2026-12-14 09:30:00')
        """
    )
    db.execute(
        """
        INSERT INTO bot_memory_items (chat_id, category, entity_code, content, salience, status, source, created_at, updated_at)
        VALUES ('global', 'USER_PREF', '', '账户总资产2.5万，短线轻仓', 0.9, 'active', 'auto', '2026-12-01 10:00:00', '2026-12-01 10:00:00')
        """
    )
    db.execute(
        """
        INSERT INTO bot_memory_items (chat_id, category, entity_code, content, salience, status, source, created_at, updated_at)
        VALUES ('global', 'USER_PREF', '', '可用资金 21,535 元', 0.9, 'active', 'auto', '2026-12-14 10:00:00', '2026-12-14 10:00:00')
        """
    )

    with patch("src.bot.quant_tools.OpsDB", return_value=db):
        out1 = manage_portfolio_and_watchlist_context(action="set_account_capital", available_cash_yuan=5747.0)
    assert "5747" in out1
    ci1 = compute_account_cash_summary(db)
    assert abs(ci1["avail_cash_yuan"] - 5747.0) < 0.5
    # Both stale non-seed memories ("2.5万" without space AND "21,535") must be archived!
    active_mems = db.query_df("SELECT id FROM bot_memory_items WHERE status = 'active'")
    assert active_mems.empty

    # Test 满仓 (available_cash_yuan = 0.0)
    with patch("src.bot.quant_tools.OpsDB", return_value=db):
        out0 = manage_portfolio_and_watchlist_context(action="set_account_capital", available_cash_yuan=0.0)
    assert "持久化更新为" in out0
    ci0 = compute_account_cash_summary(db)
    assert abs(ci0["avail_cash_yuan"] - 0.0) < 0.01


def test_reduce_position_boundary_regex_and_stamp_dedup(tmp_path: Path):
    """cur_sh=500 must NOT corrupt '原1500股'/'原1,500股', and repeated reductions dedup the leading stamp."""
    db = OpsDB(db_path=tmp_path / "ops_red_adv.db")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, review_note, status, updated_at)
        VALUES ('600595', '中孚实业', 'SHORT_SWING', 'LIVE_SHORT', 'S1_NORMAL', '2026-12-03', 4.622, 500, 0.10, '【2026-12-14 已减仓700股@4.69，当前剩余500股】 原纪律不变', 'OPEN', '2026-12-14 10:00:00')
        """
    )
    aid1 = db.add_price_alert(
        code="600595",
        trigger_px=4.97,
        direction="GTE",
        alert_type="TAKE_PROFIT",
        action_text="原1500股分批止盈，本次全部500股清仓",
        name="中孚实业",
    )
    with patch("src.bot.quant_tools.OpsDB", return_value=db), patch(
        "src.bot.quant_tools._resolve_single_stock", return_value=("600595", "中孚实业", False)
    ):
        manage_portfolio_and_watchlist_context(action="reduce_position", stock="600595", shares=200, price=4.80)
    atxt = db.query_df("SELECT action_text FROM price_alerts WHERE alert_id = ?", (aid1,)).iloc[0]["action_text"]
    assert "原1500股" in atxt
    assert "剩余300股" in atxt
    rnote = db.query_df("SELECT review_note FROM positions WHERE code = '600595' AND status = 'OPEN'").iloc[0]["review_note"]
    assert rnote.count("当前剩余") == 1
    assert "当前剩余300股" in rnote and "原纪律不变" in rnote


def test_bear_critic_separate_prefetched_chunks_and_ten_chunk_budget():
    """10 long tool chunks MUST all appear inside max_chars without dropping chunk #10, and memory chunks are capped."""
    chunks = ["[CLOCK]", "[MEMORY]\n" + "历史画像噪音" * 200]
    for i in range(1, 11):
        chunks.append(f"[TOOL:t{i}]\nMARKER_STOCK_{i:02d} " + ("细节说明" * 250) + f" END_MARKER_{i:02d}")
    with patch(
        "src.bot.live_guardian.compute_account_cash_summary",
        return_value={
            "total_yuan": 21535.0,
            "long_yuan": 5864.0,
            "short_yuan": 7948.0,
            "avail_cash_yuan": 7723.0,
            "regime_state": "S1_NORMAL",
            "regime_t1_cap": 0.20,
            "regime_short_cap_yuan": 4307.0,
            "remaining_short_budget_yuan": 0.0,
        },
    ):
        ev = _build_bear_critic_evidence(chunks, max_chars=6500)
    assert len(ev) <= 6500
    assert "MARKER_STOCK_01" in ev
    assert "MARKER_STOCK_10" in ev
    assert "END_MARKER_10" in ev


def test_holdings_brief_0920_auction_matching_and_weekday_holiday(tmp_path: Path):
    """09:20 call-auction matching & weekday public holidays must NOT show fake '竞价额' or U-curve projection."""
    db = OpsDB(db_path=tmp_path / "ops_hol.db")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('600595', '中孚实业', 'SHORT_SWING', 'LIVE_SHORT', 'S1_NORMAL', '2026-12-03', 4.65, 800, 0.17, 'OPEN', '2026-12-03 10:00:00')
        """
    )
    fake_q = pd.DataFrame(
        [
            {
                "code": "600595",
                "name": "中孚实业",
                "last_px": 4.60,
                "open_px": 4.60,
                "high_px": 4.65,
                "vwap": 4.61,
                "pre_close": 4.63,
                "auc_amt_yi": 2.38,
            }
        ]
    )
    with patch("src.bot.live_guardian.fetch_auction_batch", return_value=fake_q), patch(
        "src.bot.live_guardian.DuckDBWarehouse.has_table", return_value=False
    ), patch("src.bot.live_guardian.is_today_a_share_trading_day", return_value=True):
        b0920 = build_holdings_brief_markdown(stage="MANUAL", ops=db, now=datetime(2026, 12, 14, 9, 20, 0))
    assert b0920 is not None
    assert "集合竞价撮合中" in b0920[2]
    assert "上一收盘" in b0920[2]

    with patch("src.bot.live_guardian.fetch_auction_batch", return_value=fake_q), patch(
        "src.bot.live_guardian.DuckDBWarehouse.has_table", return_value=False
    ), patch("src.bot.live_guardian.is_today_a_share_trading_day", return_value=False):
        bhol = build_holdings_brief_markdown(stage="MANUAL", ops=db, now=datetime(2026, 12, 14, 10, 15, 0))
    assert bhol is not None
    assert "休市日，显示上一交易日收盘数据" in bhol[2]
    assert "U型曲线折算" not in bhol[2]


def test_catchup_no_intraday_hijack_and_fallback_vwap_fields():
    """'更新行情数据' must NOT hijack into catchup; Sina & EM fallback quotes must populate vwap/high_px/low_px."""
    from src.collectors.auction_quote import _fetch_em_ulist_batch, _fetch_sina_batch

    assert _is_catchup_command("更新行情数据") is False

    class _FakeSinaResp:
        encoding = "gbk"
        text = 'var hq_str_sz002565="顺灏股份,8.50,8.44,8.90,9.02,8.40,8.89,8.90,10000000,88000000.0,1000,8.89,0,0,0,0,0,0,0,0,500,8.90";'

        def raise_for_status(self):
            pass

    class _FakeSinaSess:
        def get(self, *a, **kw):
            return _FakeSinaResp()

    with patch("src.collectors.auction_quote.build_session", return_value=_FakeSinaSess()):
        sdf = _fetch_sina_batch(["002565"])
    assert abs(float(sdf.iloc[0]["vwap"]) - 8.80) < 0.01
    assert float(sdf.iloc[0]["high_px"]) == 9.02
    assert float(sdf.iloc[0]["low_px"]) == 8.40

    class _FakeEMResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": {
                    "diff": [
                        {
                            "f12": "002565",
                            "f14": "顺灏股份",
                            "f2": 8.90,
                            "f5": 100000,
                            "f6": 88000000.0,
                            "f15": 9.02,
                            "f16": 8.40,
                            "f17": 8.50,
                            "f18": 8.44,
                        }
                    ]
                }
            }

    class _FakeEMSess:
        def get(self, *a, **kw):
            return _FakeEMResp()

    with patch("src.collectors.auction_quote.build_session", return_value=_FakeEMSess()):
        edf = _fetch_em_ulist_batch(["002565"])
    assert abs(float(edf.iloc[0]["vwap"]) - 8.80) < 0.01
    assert float(edf.iloc[0]["high_px"]) == 9.02
    assert float(edf.iloc[0]["low_px"]) == 8.40


def test_action_card_supplement_blocks_neg_veto_and_red_reg_pressure(tmp_path: Path):
    """Action card 1-2 board mainline supplement MUST filter out 15d is_neg_veto=1 and RED reg-pressure stocks."""
    from src.bot.quant_tools import get_action_card_and_auction_context

    db = OpsDB(db_path=tmp_path / "ops_ac.db")
    db.set_setting("account_total_yuan", "21535.00")
    db.upsert_df(
        "regime_history",
        pd.DataFrame(
            [
                {
                    "trade_date": "2026-12-11",
                    "state": "S1_NORMAL",
                    "max_board": 5,
                    "fb_cnt": 25,
                    "promo_2to3": 0.4,
                    "zt_prem_close": 2.0,
                    "nuclear_cnt": 2,
                    "dt_cnt": 5,
                    "mkt_amt_tril": 1.6,
                    "cap_zt_cnt": 2,
                    "track1_cap": 0.25,
                    "track2_cap": 0.20,
                    "cooldown_active": 0,
                    "reason": "test",
                }
            ]
        ),
    )
    db.upsert_df(
        "daily_signals",
        pd.DataFrame(
            [
                {
                    "trade_date": "2026-12-11",
                    "code": "603370",
                    "name": "华新精科",
                    "track": "TRACK1_RELAY",
                    "role": "SPACE_LEADER",
                    "stage": "3板",
                    "main_theme": "人形机器人",
                    "theme_tier": "人形机器人[6家]",
                    "capital_score": 1.6,
                    "pit_free_yi": 15.7,
                    "price_raw": 30.23,
                    "reg_status": "GREEN",
                    "boards_left": 4.3,
                    "catalyst_tag": "NONE",
                    "neg_flag": 0,
                    "open_min_px": 30.84,
                    "open_max_px": 32.49,
                    "auc_amt_min_yi": 0.19,
                    "auc_amt_max_yi": 0.70,
                    "pos_cap": 0.12,
                    "regime_state": "S1_NORMAL",
                    "action_note": "test",
                    "created_at": "2026-12-11 18:00:00",
                }
            ]
        ),
    )

    pool_df = pd.DataFrame(
        [
            {
                "trade_date": "2026-12-11",
                "code": "600111",
                "name": "负面公告股",
                "industry": "通用设备",
                "board": "sh_main",
                "is_st": 0,
                "streak_days": 2,
                "high_days": "2天2板",
                "first_time": "09:35:00",
                "raw_reason": "人形机器人+减速器",
                "close_raw": 12.0,
                "order_amount": 2e8,
                "amount": 5e8,
            },
            {
                "trade_date": "2026-12-11",
                "code": "600222",
                "name": "红灯异动股",
                "industry": "通用设备",
                "board": "sh_main",
                "is_st": 0,
                "streak_days": 2,
                "high_days": "2天2板",
                "first_time": "09:40:00",
                "raw_reason": "人形机器人+丝杠",
                "close_raw": 15.0,
                "order_amount": 2e8,
                "amount": 5e8,
            },
            {
                "trade_date": "2026-12-11",
                "code": "600333",
                "name": "合规前排股",
                "industry": "通用设备",
                "board": "sh_main",
                "is_st": 0,
                "streak_days": 2,
                "high_days": "2天2板",
                "first_time": "",
                "raw_reason": "人形机器人+伺服电机",
                "close_raw": 18.0,
                "order_amount": 2e8,
                "amount": 5e8,
            },
            {
                "trade_date": "2026-12-11",
                "code": "600444",
                "name": "人形四号",
                "industry": "通用设备",
                "board": "sh_main",
                "is_st": 0,
                "streak_days": 1,
                "high_days": "首板",
                "first_time": "10:00:00",
                "raw_reason": "人形机器人",
                "close_raw": 10.0,
                "order_amount": 1e8,
                "amount": 3e8,
            },
            {
                "trade_date": "2026-12-11",
                "code": "600555",
                "name": "人形五号",
                "industry": "通用设备",
                "board": "sh_main",
                "is_st": 0,
                "streak_days": 1,
                "high_days": "首板",
                "first_time": "10:05:00",
                "raw_reason": "人形机器人",
                "close_raw": 11.0,
                "order_amount": 1e8,
                "amount": 3e8,
            },
        ]
    )

    b_td_df = pd.DataFrame(
        [
            {"code": "600111", "name": "负面公告股", "board": "sh_main", "industry": "通用设备", "close_raw": 12.0, "amount": 5e8, "turnover": 8.0, "is_yizi_up": 0, "streak_days": 2, "mktcap_float_yi": 40.0},
            {"code": "600222", "name": "红灯异动股", "board": "sh_main", "industry": "通用设备", "close_raw": 15.0, "amount": 5e8, "turnover": 8.0, "is_yizi_up": 0, "streak_days": 2, "mktcap_float_yi": 40.0},
            {"code": "600333", "name": "合规前排股", "board": "sh_main", "industry": "通用设备", "close_raw": 18.0, "amount": 5e8, "turnover": 8.0, "is_yizi_up": 0, "streak_days": 2, "mktcap_float_yi": 40.0},
            {"code": "600444", "name": "人形四号", "board": "sh_main", "industry": "通用设备", "close_raw": 10.0, "amount": 3e8, "turnover": 6.0, "is_yizi_up": 0, "streak_days": 1, "mktcap_float_yi": 35.0},
            {"code": "600555", "name": "人形五号", "board": "sh_main", "industry": "通用设备", "close_raw": 11.0, "amount": 3e8, "turnover": 6.0, "is_yizi_up": 0, "streak_days": 1, "mktcap_float_yi": 35.0},
        ]
    )
    bar_dates = [f"2026-11-{10 + i:02d}" for i in range(12)]
    idx_df = pd.DataFrame({"trade_date": bar_dates, "index_key": ["sh_main"] * len(bar_dates), "close": [3300.0] * len(bar_dates)})

    class _FakeWH:
        def has_table(self, name: str) -> bool:
            return name in ("limit_up_pool", "announcements", "daily_bars", "index_bars")

        def query(self, sql: str, params=None):
            if "FROM limit_up_pool" in sql:
                return pool_df.copy()
            if "FROM announcements" in sql:
                return pd.DataFrame([{"code": "600111"}])
            if "FROM index_bars" in sql:
                return idx_df.copy()
            if "FROM daily_bars" in sql and "WHERE code = ?" in sql:
                req_c = str((params or [""])[0])
                # 600222 has >110% 10-day gain (RED reg-pressure!), 600333 has mild gain (GREEN)
                rows = []
                for i, td_i in enumerate(bar_dates):
                    px_i = (6.0 * (1.10 ** i)) if req_c == "600222" else (15.0 + 0.25 * i)
                    pct_i = 10.0 if (req_c == "600222" and i > 0) else 1.5
                    rows.append({"code": req_c, "trade_date": td_i, "board": "sh_main", "close_raw": round(px_i, 2), "adj_factor": 1.0, "pct": pct_i})
                return pd.DataFrame(rows)
            if "FROM daily_bars" in sql and "is_limit_up = 1" in sql:
                return b_td_df.copy()
            return pd.DataFrame()

    with patch("src.bot.quant_tools.OpsDB", return_value=db), patch(
        "src.bot.quant_tools.DuckDBWarehouse", return_value=_FakeWH()
    ), patch("src.bot.quant_tools.get_latest_trade_date", return_value="2026-12-11"):
        txt = get_action_card_and_auction_context()
    assert "600333" in txt
    assert "600111" not in txt
    assert "600222" not in txt


def test_stock_xray_1502_no_self_compare_and_1510_closed_label(tmp_path: Path):
    """At 15:02 with today already in daily_bars, get_stock_xray_context uses iloc[-2] (not 1.00x self-compare)
    and prints '今日已收盘全天量' instead of '盘中折算'.
    """
    from src.bot.quant_tools import get_stock_xray_context

    db = OpsDB(db_path=tmp_path / "ops_xray.db")
    dates = [f"2026-12-{d:02d}" for d in range(1, 15)]
    bars = pd.DataFrame(
        {
            "trade_date": dates,
            "code": ["002565"] * len(dates),
            "name": ["顺灏股份"] * len(dates),
            "board": ["sz_main"] * len(dates),
            "industry": ["包装印刷"] * len(dates),
            "is_st": [0] * len(dates),
            "open_raw": [8.5] * len(dates),
            "high_raw": [9.0] * len(dates),
            "low_raw": [8.2] * len(dates),
            "close_raw": [8.5] * (len(dates) - 1) + [9.10],
            "adj_factor": [1.0] * len(dates),
            "pct": [1.0] * (len(dates) - 1) + [7.06],
            "turnover": [5.0] * len(dates),
            "amount": [5.0e8] * (len(dates) - 1) + [10.0e8],
            "mktcap_float_yi": [90.0] * len(dates),
            "is_limit_up": [0] * len(dates),
            "streak_days": [0] * len(dates),
        }
    )

    class _FakeWH:
        def has_table(self, name: str) -> bool:
            return name in ("daily_bars", "index_bars")

        def query(self, sql: str, params=None):
            if "FROM index_bars" in sql:
                return pd.DataFrame({"trade_date": dates, "index_key": ["sz_main"] * len(dates), "close": [2000.0] * len(dates)})
            if "WHERE code = ?" in sql:
                return bars.copy()
            return pd.DataFrame()

    fake_q = pd.DataFrame(
        [
            {
                "code": "002565",
                "name": "顺灏股份",
                "last_px": 9.10,
                "open_px": 8.60,
                "open_pct": 1.18,
                "pre_close": 8.50,
                "high_px": 9.20,
                "low_px": 8.55,
                "vwap": 8.95,
                "auc_amt_yi": 10.0,
            }
        ]
    )

    class _FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 14, 15, 10, 0)

    with patch("src.bot.quant_tools.OpsDB", return_value=db), patch(
        "src.bot.quant_tools.DuckDBWarehouse", return_value=_FakeWH()
    ), patch("src.bot.quant_tools.datetime", _FakeDT), patch(
        "src.bot.quant_tools._get_live_session_meta",
        return_value=(True, "POST_CLOSE_LIVE", "今日已收盘·盘后入库前实时快照", False),
    ), patch("src.bot.quant_tools.fetch_auction_batch", return_value=fake_q), patch(
        "src.bot.quant_tools.fetch_stock_announcements", return_value=pd.DataFrame()
    ):
        xray = get_stock_xray_context("002565")
    assert "今日已收盘全天量=10.00亿" in xray
    assert "量比=2.00x" in xray
    assert "盘中折算" not in xray
