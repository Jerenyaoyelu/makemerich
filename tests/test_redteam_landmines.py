from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

import pandas as pd

from src.bot import feishu_ai_bot as bot
from src.bot import live_guardian as lg
from src.infra.storage import OpsDB
from src.strategy import risk_gate as rg


def test_redteam_1_hidden_controlling_pledge_blocks_green_and_hardlocks_critic():
    """Case 1: 002015-like hidden controlling shareholder pledge (21.4% total, 50.8% ctrl)
    and 002506-like extreme ctrl pledge (23.3% total, 96.2% ctrl) MUST be caught even with 0 filings!
    """
    rg._GATE_CACHE.clear()
    # 002015 pre-crash profile (even BEFORE 12-15 立案 announcement!)
    prof_002015 = {
        "code": "002015",
        "pledge_ratio_pct": 21.41,
        "ctrl_hold_pct": 42.11,
        "est_ctrl_pledge_pct": 50.8,
        "debt_ratio_pct": 64.2,
        "goodwill_equity_pct": 0.0,
        "koufei_profit_yi": 7.56,
        "cash_to_profit_ratio": 2.66,
        "rev_3q_all_negative": True,
        "holder_num": 200366,
        "holder_focus": "非常分散",
        "upcoming_unlocks": [],
        "data_verified": True,
    }
    with patch.object(rg, "fetch_stock_risk_profile", return_value=prof_002015), \
         patch.object(rg, "_fetch_announcements_combined", return_value=([], True)):
        g1 = rg.evaluate_stock_risk_gate("002015", ttl_sec=0)
        assert g1["status"] == "YELLOW"
        assert g1["allow_green"] is False
        assert any("控股股东高质押" in r for r in g1["yellow_reasons"])
        assert any("营收连续3季负增长" in r for r in g1["yellow_reasons"])
        assert "推算控股约51%" in g1["one_liner"]

    # Bear Critic programmatic hard lock: even if economy LLM hallucinates 授权🟢, code MUST override!
    evidence = f"【统一排雷硬闸门（必读·红/黄/未核验均严禁直接给🟢）】{g1['one_liner']}"
    with patch("src.bot.memory_manager._call_economy_llm", return_value="无🔴硬否决，仅提示1条🟡可控波动，授权主模型按赔率给🟢"):
        crit = bot._run_bear_red_team_critic("002015今天能进吗？", evidence)
        assert "程序硬锁" in crit
        assert "严禁授权🟢" in crit

    # 002506 extreme controlling pledge (96.2% >= 70%) -> RED hard veto!
    prof_002506 = dict(prof_002015, code="002506", pledge_ratio_pct=23.29, ctrl_hold_pct=24.20, est_ctrl_pledge_pct=96.2)
    with patch.object(rg, "fetch_stock_risk_profile", return_value=prof_002506), \
         patch.object(rg, "_fetch_announcements_combined", return_value=([], True)):
        g2 = rg.evaluate_stock_risk_gate("002506", ttl_sec=0)
        assert g2["status"] == "RED"
        assert g2["allow_green"] is False
        assert any("极高质押" in r for r in g2["red_reasons"])


def test_redteam_2_unverified_fail_closed_never_fakes_pass():
    """Case 2: When upstream risk endpoints fail, RiskGate MUST return UNVERIFIED (allow_green=False)."""
    rg._GATE_CACHE.clear()
    with patch.object(rg, "fetch_stock_risk_profile", return_value={"code": "000001", "data_verified": False}), \
         patch.object(rg, "_fetch_announcements_combined", return_value=([], False)):
        g = rg.evaluate_stock_risk_gate("000001", ttl_sec=0)
        assert g["status"] == "UNVERIFIED"
        assert g["allow_green"] is False
        assert "接口未核验" in g["one_liner"]


def test_redteam_3_evening_1952_surprise_filing_pushes_red_holding_alert(tmp_path):
    """Case 3: Holding NOT in daily_signals & NOT in watchlist gets 19:52 《立案告知书》.
    20:15 sentinel MUST push RED Feishu alert and dedup on second run!
    """
    ops = OpsDB(tmp_path / "ops.db")
    ops.execute(
        """
        INSERT INTO positions (code, name, track, entry_date, entry_price, shares, pos_pct, status, account_type, updated_at)
        VALUES ('002015', '协鑫能科', 'SHORT_SWING', '2026-12-15', 11.95, 1700, 0.70, 'OPEN', 'LIVE_SHORT', '2026-12-15 12:43:11')
        """
    )

    fake_ann = pd.DataFrame(
        [
            {
                "ann_id": "AN20261215_LIAN",
                "code": "002015",
                "publish_ts": "2026-12-15 19:52:24",
                "effective_trade_date": "2026-12-16",
                "title": "协鑫能科:关于实际控制人收到中国证监会《立案告知书》的公告",
                "catalyst_type": "NONE",
                "is_excluded": 0,
                "is_neg_veto": 1,
            }
        ]
    )

    sent: list[tuple[str, str, str]] = []

    def _fake_send(title: str, md: str, header_color: str = "blue") -> bool:
        sent.append((title, md, header_color))
        return True

    with patch("src.collectors.em_announcements.fetch_announcements_for_codes", return_value=fake_ann), \
         patch("src.infra.storage.write_partitioned_by_year"), \
         patch.object(lg, "send_feishu_card", side_effect=_fake_send):
        r1 = lg.sweep_holdings_negative_announcements(ops=ops, now=datetime(2026, 12, 15, 20, 15, 0), slot_label="20:15 晚间高峰巡检")
        assert r1 == ["HOLDINGS_NEG:1"]
        assert len(sent) == 1
        assert sent[0][2] == "red"
        assert "002015" in sent[0][1] and "立案告知书" in sent[0][1]

        # Second run at 22:30 must dedup already-pushed ann_id
        r2 = lg.sweep_holdings_negative_announcements(ops=ops, now=datetime(2026, 12, 15, 22, 30, 0), slot_label="22:30 晚间终扫")
        assert r2 == []
        assert len(sent) == 1


def test_redteam_4_intraday_independent_volume_crash_triggers_leak_alert(tmp_path):
    """Case 4: Holding crashes -8.5% on 2.0x projected volume while sector is flat -0.8%
    -> Guardian MUST fire SUSPECTED_BLACK_SWAN_CRASH red alert forbidding bounce optimism!
    """
    ops = OpsDB(tmp_path / "ops.db")
    ops.execute(
        """
        INSERT INTO positions (code, name, track, entry_date, entry_price, shares, pos_pct, status, account_type, updated_at)
        VALUES ('002015', '协鑫能科', 'SHORT_SWING', '2026-12-15', 12.36, 1000, 0.56, 'OPEN', 'LIVE_SHORT', '2026-12-15 09:40:00')
        """
    )
    lg._SENT_ALERTS.clear()

    fake_quotes = pd.DataFrame(
        [
            {
                "code": "002015",
                "name": "协鑫能科",
                "last_px": 11.41,
                "open_px": 12.51,
                "high_px": 12.59,
                "pre_close": 12.47,
                "vwap": 11.75,
                "auc_amt_yi": 7.47,
            }
        ]
    )
    fake_snap = pd.DataFrame(
        [
            {"code": "002015", "industry": "电力", "pct": -8.50},
            {"code": "000600", "industry": "电力", "pct": 0.20},
            {"code": "600900", "industry": "电力", "pct": 0.50},
        ]
    )
    fake_bar = pd.DataFrame([{"amount": 6.91e8, "industry": "电力"}])

    sent: list[tuple[str, str, str]] = []

    def _fake_send(title: str, md: str, header_color: str = "blue") -> bool:
        sent.append((title, md, header_color))
        return True

    with patch.object(lg, "fetch_auction_batch", return_value=fake_quotes), \
         patch.object(lg, "send_feishu_card", side_effect=_fake_send), \
         patch("src.bot.quant_tools._get_live_market_snapshot_bundle", return_value=(fake_snap, "2026-12-15 11:20", "INTRADAY", "盘中")), \
         patch("src.strategy.second_wave.evaluate_second_wave_pool", return_value=[]), \
         patch.object(lg.DuckDBWarehouse, "has_table", return_value=True), \
         patch.object(lg.DuckDBWarehouse, "query", return_value=fake_bar):
        trig = lg.run_guardian_tick(now=datetime(2026, 12, 15, 11, 20, 0), ops=ops)
        assert any(t.get("code") == "002015" and t.get("key") == "SUSPECTED_BLACK_SWAN_CRASH" for t in trig)
        crash_cards = [c for c in sent if "抢跑警报" in c[0]]
        assert len(crash_cards) == 1
        assert crash_cards[0][2] == "red"
        assert "严禁" in crash_cards[0][1] and "明天大概率反抽" in crash_cards[0][1]


def test_redteam_5_screener_excludes_red_landmine_and_strips_green_check_on_yellow():
    """Case 5: Screener MUST drop RED stocks and keep clean PASS stocks (recording vetoed sample)."""
    from src.strategy import market_screener as ms

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=75)]
    bars_rows = []
    for td in dates:
        # 3 limit-up stocks in 电力 to satisfy min_ind_lu=3 + 2 non-sealed breakouts (002015 RED & 000600 PASS)
        for code, nm, px, is_lu in [
            ("600396", "华电辽能", 5.0, 1),
            ("600726", "华电能源", 4.0, 1),
            ("001896", "豫能控股", 6.0, 1),
            ("002015", "协鑫能科", 12.0, 0),
            ("000600", "建投能源", 6.0, 0),
        ]:
            bars_rows.append(
                {
                    "trade_date": td,
                    "code": code,
                    "name": nm,
                    "board": "sz_main" if code.startswith("0") else "sh_main",
                    "is_st": 0,
                    "industry": "电力",
                    "open_raw": px,
                    "high_raw": px * 1.02,
                    "low_raw": px * 0.99,
                    "close_raw": px,
                    "adj_factor": 1.0,
                    "amount": 3.0e8,
                    "turnover": 3.0,
                    "mktcap_float_yi": 100.0,
                    "is_limit_up": is_lu if td == dates[-1] else 0,
                    "streak_days": 0,
                }
            )
    hist_df = pd.DataFrame(bars_rows)
    live_snap = pd.DataFrame(
        [
            {"code": "600396", "board": "sh_main", "is_st": 0, "close_raw": 5.5, "pct": 10.0, "amount": 5e8, "turnover": 5.0},
            {"code": "600726", "board": "sh_main", "is_st": 0, "close_raw": 4.4, "pct": 10.0, "amount": 5e8, "turnover": 5.0},
            {"code": "001896", "board": "sz_main", "is_st": 0, "close_raw": 6.6, "pct": 10.0, "amount": 5e8, "turnover": 5.0},
            {"code": "002015", "board": "sz_main", "is_st": 0, "close_raw": 12.6, "pct": 5.0, "amount": 6e8, "turnover": 4.5},
            {"code": "000600", "board": "sz_main", "is_st": 0, "close_raw": 6.3, "pct": 5.0, "amount": 4e8, "turnover": 3.5},
        ]
    )
    fake_risk_map = {
        "002015": {
            "code": "002015",
            "status": "RED",
            "badge": "🔴一票否决·禁给🟢",
            "allow_green": False,
            "red_reasons": ["近30日负面公告3条(募投项目延期)"],
            "yellow_reasons": ["推算控股股东高质押(约50.8%)"],
            "one_liner": "排雷：[🔴一票否决·禁给🟢]｜总质押21.4%(推算控股约51%)",
        },
        "000600": {
            "code": "000600",
            "status": "PASS",
            "badge": "✅通过",
            "allow_green": True,
            "red_reasons": [],
            "yellow_reasons": [],
            "one_liner": "排雷：[✅通过]｜总质押0.0%(推算控股约0%)｜负债58%",
        },
    }

    def _fake_query(sql: str, params=None):
        if "DISTINCT trade_date" in sql:
            return pd.DataFrame({"trade_date": list(reversed(dates))})
        if "FROM announcements" in sql:
            return pd.DataFrame(columns=["code"])
        return hist_df

    with patch.object(ms.DuckDBWarehouse, "has_table", return_value=True), \
         patch.object(ms.DuckDBWarehouse, "query", side_effect=_fake_query), \
         patch("src.strategy.risk_gate.batch_evaluate_risk_gate", return_value=fake_risk_map):
        res = ms.screen_full_market_mainboard(
            mode="intraday_breakout",
            min_ind_lu=3,
            live_snap=live_snap,
            snap_as_of="2026-12-14 10:15",
            now=datetime(2026, 12, 14, 10, 15, 0),
            enable_risk_gate=True,
        )
        codes_out = [x["code"] for x in res["items"]]
        assert "002015" not in codes_out
        assert "000600" in codes_out
        assert res["risk_vetoed_cnt"] == 1
        assert any("002015" in s for s in res["risk_vetoed_samples"])


def test_redteam_6_track5_rps_and_longterm_exclude_high_ctrl_pledge():
    """Case 6: Track-5 RPS trend scanner MUST drop RED RiskGate stocks and show transparent badge."""
    from src.strategy import rps_trend as rt

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-04-01", periods=140)]
    rows = []
    # Build 20 dummy stocks so RPS/vol/turn percentile ranks work cleanly; 002015 is RED and 600900 is PASS
    universe = [("002015", "协鑫能科"), ("600900", "长江电力")] + [(f"6000{i:02d}", f"样本{i}") for i in range(1, 19)]
    for u_idx, (code, nm) in enumerate(universe):
        base_px = 10.0 + u_idx * 0.5
        for i, td in enumerate(dates):
            # Target stocks (002015 & 600900) get ~80-85% RPS120 + tight MA20 pullback + low vol/turn
            # Make u_idx in (2, 3, 4) climb even faster so target RPS120 lands inside [65, 92]!
            if code in ("002015", "600900"):
                px = base_px * (1.0 + 0.004 * i) if i < 125 else base_px * (1.0 + 0.004 * 125) * (1.002 + 0.0001 * (i - 125))
                turn = 1.2
            elif u_idx in (2, 3, 4):
                px = base_px * (1.0 + 0.008 * i)
                turn = 8.0
            else:
                px = base_px * (1.0 + (0.0004 * (u_idx % 4)) * i + (0.03 if i % 2 == 0 else -0.025))
                turn = 3.0 + (u_idx % 6)
            rows.append(
                {
                    "trade_date": td,
                    "code": code,
                    "name": nm,
                    "board": "sz_main" if code.startswith("0") else "sh_main",
                    "is_st": 0,
                    "industry": "电力",
                    "open_raw": round(px, 2),
                    "high_raw": round(px * 1.01, 2),
                    "low_raw": round(px * 0.99, 2),
                    "close_raw": round(px, 2),
                    "adj_factor": 1.0,
                    "amount": 2.5e8,
                    "turnover": turn,
                    "mktcap_float_yi": 120.0,
                    "is_limit_up": 0,
                }
            )
    df_all = pd.DataFrame(rows)
    fake_rg = {
        "002015": {"status": "RED", "red_reasons": ["推算控股股东极高质押(约85%)"], "one_liner": "排雷：[🔴一票否决]"},
        "600900": {"status": "PASS", "red_reasons": [], "one_liner": "排雷：[✅通过]｜总质押1.8%(推算控股约4%)"},
    }

    def _fake_q(sql: str, params=None):
        if "DISTINCT trade_date" in sql:
            return pd.DataFrame({"trade_date": list(reversed(dates))})
        return df_all

    with patch.object(rt.DuckDBWarehouse, "has_table", return_value=True), \
         patch.object(rt.DuckDBWarehouse, "query", side_effect=_fake_q), \
         patch("src.strategy.risk_gate.batch_evaluate_risk_gate", return_value=fake_rg):
        res = rt.scan_quiet_rps_trend_candidates(max_price=48.0, limit=5)
        out_codes = [x["code"] for x in res["items"]]
        assert "002015" not in out_codes
        assert "600900" in out_codes
        assert res["risk_vetoed_cnt"] >= 1
        md = "\n".join(rt.format_rps_trend_markdown_lines(res))
        assert "排雷：[✅通过]" in md
        assert "已自动排雷剔除" in md

