from __future__ import annotations

from datetime import datetime
import inspect
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.bot import live_guardian, memory_manager, quant_tools
from src.collectors.em_announcements import classify_announcement_title
from src.infra.storage import OpsDB
from src.strategy.auction_rules import evaluate_auction_0925


def test_announcement_neg_veto_covers_fundraising_delay_and_cut() -> None:
    _, _, neg1 = classify_announcement_title("协鑫能科:关于部分募投项目延期的公告")
    _, _, neg2 = classify_announcement_title(
        "协鑫能科:关于部分募投项目调减募集资金后整体结项、部分募投项目调减募集资金暨将调减募集资金永久补充流动资金的公告"
    )
    _, _, neg3 = classify_announcement_title("某公司:关于放弃参股子公司增资优先认购权的公告")
    _, _, neg_ok = classify_announcement_title("协鑫能科:关于注销回购股份减少注册资本暨通知债权人的公告")
    assert neg1 == 1
    assert neg2 == 1
    assert neg3 == 1
    assert neg_ok == 0


def test_xray_prioritizes_substantive_announcements_and_emits_next_day_limits() -> None:
    fake_quote = pd.DataFrame(
        [
            {
                "code": "002015",
                "name": "协鑫能科",
                "last_px": 11.32,
                "pre_close": 12.47,
                "open_px": 12.51,
                "open_pct": 0.32,
                "auc_amt_yi": 7.47,
                "vwap": 11.74,
            }
        ]
    )
    # 13 announcements where routine attachments appear first, substantive capital increase appears at #11
    ann_rows = [
        {
            "ann_id": f"R{i}",
            "code": "002015",
            "publish_ts": "2026-12-14 19:30:00",
            "effective_trade_date": "2026-12-15",
            "title": f"协鑫能科:法律意见书与核查意见附件{i}",
            "catalyst_type": "NONE",
            "is_excluded": 1,
            "is_neg_veto": 0,
        }
        for i in range(9)
    ]
    ann_rows.extend(
        [
            {
                "ann_id": "N1",
                "code": "002015",
                "publish_ts": "2026-12-14 19:35:00",
                "effective_trade_date": "2026-12-15",
                "title": "协鑫能科:关于部分募投项目延期的公告",
                "catalyst_type": "NONE",
                "is_excluded": 0,
                "is_neg_veto": 1,
            },
            {
                "ann_id": "S1",
                "code": "002015",
                "publish_ts": "2026-12-14 19:36:00",
                "effective_trade_date": "2026-12-15",
                "title": "协鑫能科:关于全资子公司增资扩股引入投资者的公告",
                "catalyst_type": "NONE",
                "is_excluded": 0,
                "is_neg_veto": 0,
            },
            {
                "ann_id": "S2",
                "code": "002015",
                "publish_ts": "2026-12-14 19:37:00",
                "effective_trade_date": "2026-12-15",
                "title": "协鑫能科:关于注销回购股份减少注册资本暨通知债权人的公告",
                "catalyst_type": "NONE",
                "is_excluded": 0,
                "is_neg_veto": 0,
            },
            {
                "ann_id": "R99",
                "code": "002015",
                "publish_ts": "2026-12-14 19:20:00",
                "effective_trade_date": "2026-12-15",
                "title": "协鑫能科:临时股东会通知附件",
                "catalyst_type": "NONE",
                "is_excluded": 1,
                "is_neg_veto": 0,
            },
        ]
    )
    fake_ann = pd.DataFrame(ann_rows)

    with (
        patch.object(quant_tools, "fetch_auction_batch", return_value=fake_quote),
        patch.object(quant_tools, "fetch_stock_announcements", return_value=fake_ann),
        patch.object(quant_tools.DuckDBWarehouse, "has_table", return_value=False),
    ):
        out = quant_tools.get_stock_xray_context("002015")

    assert "今日涨跌停 13.72/11.22" in out
    assert "次日参考涨跌停(按现价±10%) 12.45/10.19" in out
    assert "命中负面排雷 1 条" in out
    assert "关于全资子公司增资扩股引入投资者的公告" in out
    assert "2026-12-14 19:35" in out
    assert "拉取13条，展示前12条" in out


def test_clock_banner_includes_past_3_days_and_future_5_days() -> None:
    banner = quant_tools.get_market_clock_banner(latest_trade_date="2026-12-14")
    assert "过去3日与未来5日日历对照" in banner
    assert "过去：" in banner
    assert "未来：" in banner


def test_t1_locked_sell_alert_stays_active_for_next_trading_day(tmp_path: Path) -> None:
    db = OpsDB(db_path=tmp_path / "ops_t1.db")
    now_dt = datetime(2026, 12, 15, 10, 33, 14)
    today = "2026-12-15"
    # 002015 bought today (T+1 locked); 002565 bought yesterday (sellable today)
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('002015', '协鑫能科', 'SHORT_SWING', 'LIVE_SHORT', 'S2', ?, 11.95, 1700, 0.70, 'OPEN', ?)
        """,
        (today, "2026-12-15 09:39:00"),
    )
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('002565', '顺灏股份', 'SHORT_SWING', 'LIVE_SHORT', 'S1', '2026-12-14', 8.50, 500, 0.20, 'OPEN', '2026-12-14 14:33:00')
        """
    )
    aid_t1 = db.add_price_alert("002015", 11.57, direction="LTE", alert_type="STOP_LOSS", action_text="全清", name="协鑫能科")
    aid_old = db.add_price_alert("002565", 8.20, direction="LTE", alert_type="STOP_LOSS", action_text="全清", name="顺灏股份")

    fake_quotes = pd.DataFrame(
        [
            {"code": "002015", "name": "协鑫能科", "last_px": 11.50, "open_px": 12.51, "high_px": 12.51, "pre_close": 12.47},
            {"code": "002565", "name": "顺灏股份", "last_px": 8.14, "open_px": 8.45, "high_px": 8.45, "pre_close": 8.50},
        ]
    )
    sent_cards: list[tuple[str, str]] = []

    def _fake_send(title: str, md: str, header_color: str = "red") -> bool:
        sent_cards.append((title, md))
        return True

    live_guardian._SENT_ALERTS.clear()
    with (
        patch.object(live_guardian, "fetch_auction_batch", return_value=fake_quotes),
        patch.object(live_guardian, "send_feishu_card", side_effect=_fake_send),
    ):
        live_guardian.run_guardian_tick(ops=db, now=now_dt)

    al_t1 = db.query_df("SELECT status FROM price_alerts WHERE alert_id = ?", (aid_t1,)).iloc[0]["status"]
    al_old = db.query_df("SELECT status FROM price_alerts WHERE alert_id = ?", (aid_old,)).iloc[0]["status"]
    assert al_t1 == "ACTIVE"
    assert al_old == "TRIGGERED"
    assert any("T+1 锁仓自动顺延" in md for _, md in sent_cards)


def test_economy_llm_defaults_disable_thinking_true() -> None:
    sig = inspect.signature(memory_manager._call_economy_llm)
    assert sig.parameters["disable_thinking"].default is True


def test_update_position_syncs_memory_and_close_position_adjusts_capital(tmp_path: Path) -> None:
    db = OpsDB(db_path=tmp_path / "ops_sync.db")
    db.set_setting("account_total_yuan", "21535.00")
    db.execute(
        """
        INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, status, updated_at)
        VALUES ('002015', '协鑫能科', 'SHORT_SWING', 'LIVE_SHORT', 'S2', '2026-12-15', 12.364, 600, 0.34, 'OPEN', '2026-12-15 09:39:00')
        """
    )
    db.add_memory_item(category="STOCK_THESIS", content="002015 协鑫能科以12.364买入600股", entity_code="002015")

    with patch.object(quant_tools, "OpsDB", return_value=db), patch.object(
        quant_tools, "_resolve_single_stock", return_value=("002015", "协鑫能科", False)
    ):
        upd_msg = quant_tools.manage_portfolio_and_watchlist_context(
            action="update_position", stock="002015", shares=1700, price=11.95
        )
        assert "最新统一资金快照" in upd_msg
        active_mems = db.query_df(
            "SELECT content FROM bot_memory_items WHERE entity_code='002015' AND status='active'"
        )
        assert len(active_mems) == 1
        assert "1700股" in str(active_mems.iloc[0]["content"])

        close_msg = quant_tools.manage_portfolio_and_watchlist_context(
            action="close_position", stock="002015", price=11.55, shares=1700, note="止损测试"
        )
        assert "最新统一资金快照" in close_msg

    # Realized loss = (11.55 - 11.95) * 1700 = -680.0 -> 21535 - 680 = 20855
    assert abs(live_guardian.get_account_total_yuan(db) - 20855.0) < 0.01


def test_auction_ratio_reason_formats_three_decimals() -> None:
    wl = pd.DataFrame(
        [
            {
                "code": "603667",
                "name": "五洲新春",
                "track": "TRACK2_CAPACITY",
                "role": "CAPACITY_CORE",
                "prev_close": 61.04,
                "prev_amount": 28.89e8,
                "pit_free_yi": 171.65,
                "main_theme": "人形机器人",
                "is_yizi_prev": 0,
                "open_min_pct": -1.5,
                "open_max_pct": 5.5,
            }
        ]
    )
    quotes = pd.DataFrame(
        [
            {
                "code": "603667",
                "pre_close": 61.04,
                "open_px": 64.09,
                "open_pct": 5.0,
                "auc_amt_yi": 1.7308,
            }
        ]
    )
    dec = evaluate_auction_0925("2026-12-15", wl, quotes)
    assert len(dec) == 1
    assert "0.060<0.06" in str(dec.iloc[0]["reason"])
    assert "0.06<0.06" not in str(dec.iloc[0]["reason"])


def test_search_financial_news_multi_token_hits_local_announcement() -> None:
    fake_ann_df = pd.DataFrame(
        [
            {
                "publish_ts": "2026-12-15 00:00:00",
                "code": "002015",
                "title": "协鑫能科:关于全资子公司增资扩股引入投资者的公告",
                "catalyst_type": "NONE",
                "is_neg_veto": 0,
            }
        ]
    )
    captured_sql: list[tuple[str, list]] = []

    def _fake_query(self, sql: str, params=None):
        captured_sql.append((sql, list(params or [])))
        return fake_ann_df

    with (
        patch.object(quant_tools, "get_latest_policy_news_context", return_value="【快讯】无"),
        patch.object(quant_tools, "_resolve_single_stock", return_value=("002015", "协鑫能科", False)),
        patch.object(quant_tools.DuckDBWarehouse, "has_table", return_value=True),
        patch.object(quant_tools.DuckDBWarehouse, "query", _fake_query),
    ):
        res = quant_tools.search_financial_news_context("协鑫能科 子公司增资扩股", limit=12)

    assert "关于全资子公司增资扩股引入投资者的公告" in res
    assert captured_sql and "title LIKE ? AND title LIKE ?" in captured_sql[0][0]
    assert "%子公司增资扩股%" in captured_sql[0][1]
