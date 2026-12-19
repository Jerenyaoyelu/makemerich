from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

from src.bot import crisis_monitor as cm
from src.infra.storage import OpsDB


def _mk_quote(
    code: str = "002015",
    name: str = "协鑫能科",
    last_px: float = 10.11,
    pre_close: float = 11.23,
    ld: float = 10.11,
    bid1: tuple[float, int] = (0.0, 0),
    ask1: tuple[float, int] = (10.11, 379957),
    amt_yi: float = 2.58,
    turn: float = 1.57,
    qts: str = "20261217093500",
) -> dict:
    return {
        "code": code,
        "name": name,
        "last_px": last_px,
        "pre_close": pre_close,
        "open_px": last_px,
        "high_px": last_px,
        "low_px": ld,
        "pct": round((last_px / pre_close - 1.0) * 100.0, 2),
        "vol_lots": int(amt_yi * 1e8 / (last_px * 100)) if last_px > 0 else 0,
        "amount_yi": amt_yi,
        "turnover_pct": turn,
        "limit_up_px": round(pre_close * 1.1, 2),
        "limit_down_px": ld,
        "vwap_px": last_px,
        "bids": [bid1, (0.0, 0), (0.0, 0), (0.0, 0), (0.0, 0)],
        "asks": [ask1, (ld + 0.01, 1000), (0.0, 0), (0.0, 0), (0.0, 0)],
        "quote_ts": qts,
    }


def test_analyze_orderbook_seal_sealed_and_opened():
    q_sealed = _mk_quote(last_px=10.11, ld=10.11, bid1=(0.0, 0), ask1=(10.11, 379957), qts="20261217100000")
    s1 = cm.analyze_orderbook_seal(q_sealed, now=datetime(2026, 12, 17, 10, 0, 0))
    assert s1["is_sealed_down"] is True
    assert abs(s1["seal_yi"] - 3.841) < 0.01
    assert s1["phase"] == "INTRADAY"

    q_open = _mk_quote(last_px=10.35, ld=10.11, bid1=(10.34, 5000), ask1=(10.35, 2000), qts="20261217100500")
    s2 = cm.analyze_orderbook_seal(q_open, now=datetime(2026, 12, 17, 10, 5, 0))
    assert s2["is_sealed_down"] is False
    assert s2["seal_yi"] == 0.0

    # Call auction indicative limit-down pressure
    q_auc = _mk_quote(last_px=11.23, ld=10.11, bid1=(0.0, 0), ask1=(10.11, 250000), qts="20261217091800")
    s3 = cm.analyze_orderbook_seal(q_auc, now=datetime(2026, 12, 17, 9, 18, 0))
    assert s3["phase"] == "AUCTION"
    assert s3["is_sealed_down"] is True
    assert s3["seal_yi"] > 2.5


def test_crisis_intraday_transitions_and_evening_announcement_push(tmp_path):
    ops = OpsDB(tmp_path / "ops.db")
    # P1: Empty DB no longer auto-seeds 002015; explicitly enable target via generic API
    assert cm.get_crisis_targets(ops) == {}
    cm.enable_crisis_target("002015", name="协鑫能科", ops=ops)
    cm._INTRADAY_STATE.clear()
    cm._LAST_ANN_POLL_TS = 0.0
    cm._LAST_NEWS_POLL_TS = 0.0

    sent_cards: list[tuple[str, str, str]] = []

    def _fake_send(title: str, md: str, header_color: str = "blue") -> bool:
        sent_cards.append((title, md, header_color))
        return True

    peer_q = _mk_quote(code="002506", name="协鑫集成", last_px=1.63, pre_close=1.81, ld=1.63, ask1=(1.63, 3000000), qts="20261217093500")

    # 1. Evening 19:50 baseline + 19:55 surprise 立案 announcement MUST push red card!
    base_anns = [
        {"ann_id": "A1", "code": "002015", "publish_ts": "2026-12-16 18:00:00", "title": "常规公告", "is_neg_veto": 0, "is_excluded": 0, "tag": "📄常规披露", "severity": "NORMAL"}
    ]
    new_anns = [
        {"ann_id": "A2", "code": "002015", "publish_ts": "2026-12-16 19:52:24", "title": "关于实控人收到证监会《立案告知书》的公告", "is_neg_veto": 1, "is_excluded": 0, "tag": "🚨利空升级", "severity": "HIGH"}
    ] + base_anns

    with patch.object(cm, "send_feishu_card", side_effect=_fake_send), \
         patch.object(cm, "fetch_crisis_announcements", return_value=base_anns), \
         patch.object(cm, "fetch_crisis_flash_news", return_value=[]):
        ev0 = cm.run_crisis_monitor_tick(now=datetime(2026, 12, 16, 19, 50, 0), ops=ops, force_poll_news=True)
        assert ev0 == []
        assert len(sent_cards) == 0  # baseline silently stored

    with patch.object(cm, "send_feishu_card", side_effect=_fake_send), \
         patch.object(cm, "fetch_crisis_announcements", return_value=new_anns), \
         patch.object(cm, "fetch_crisis_flash_news", return_value=[]):
        ev1 = cm.run_crisis_monitor_tick(now=datetime(2026, 12, 16, 19, 55, 0), ops=ops, force_poll_news=True)
        assert any("NEW_ANN" in e for e in ev1)
        assert len(sent_cards) == 1
        assert sent_cards[-1][2] == "red"
        assert "立案告知书" in sent_cards[-1][1]

    # 2. Intraday: Peak seal 3.84亿 -> Loosening to 1.80亿 -> Opened breakout -> Re-sealed!
    q_peak = _mk_quote(last_px=9.10, pre_close=10.11, ld=9.10, ask1=(9.10, 420000), qts="20261217093200")
    q_loose = _mk_quote(last_px=9.10, pre_close=10.11, ld=9.10, ask1=(9.10, 200000), qts="20261217094000")
    q_open = _mk_quote(last_px=9.35, pre_close=10.11, ld=9.10, bid1=(9.34, 8000), ask1=(9.35, 3000), amt_yi=6.5, turn=4.2, qts="20261217094500")
    q_reseal = _mk_quote(last_px=9.10, pre_close=10.11, ld=9.10, ask1=(9.10, 150000), amt_yi=7.1, turn=4.6, qts="20261217100500")

    with patch.object(cm, "send_feishu_card", side_effect=_fake_send), \
         patch.object(cm, "fetch_crisis_announcements", return_value=new_anns), \
         patch.object(cm, "fetch_crisis_flash_news", return_value=[]):
        with patch.object(cm, "fetch_orderbook_l1", return_value={"002015": q_peak, "002506": peer_q}):
            cm.run_crisis_monitor_tick(now=datetime(2026, 12, 17, 9, 32, 0), ops=ops)

        with patch.object(cm, "fetch_orderbook_l1", return_value={"002015": q_loose, "002506": peer_q}):
            ev_loose = cm.run_crisis_monitor_tick(now=datetime(2026, 12, 17, 9, 40, 0), ops=ops)
            assert "002015:SEAL_LOOSENING" in ev_loose

        with patch.object(cm, "fetch_orderbook_l1", return_value={"002015": q_open, "002506": peer_q}):
            ev_open = cm.run_crisis_monitor_tick(now=datetime(2026, 12, 17, 9, 45, 0), ops=ops)
            assert "002015:OPENED_LIMIT_DOWN" in ev_open
            assert "002506" in sent_cards[-1][1]  # peer still sealed warning included!

        with patch.object(cm, "fetch_orderbook_l1", return_value={"002015": q_reseal, "002506": peer_q}):
            ev_reseal = cm.run_crisis_monitor_tick(now=datetime(2026, 12, 17, 10, 5, 0), ops=ops)
            assert "002015:RESEALED_LIMIT_DOWN" in ev_reseal


def test_hk_peer_backfill_status_report_and_alerts(tmp_path):
    ops = OpsDB(tmp_path / "ops.db")
    # Simulate legacy persisted 002015 config without hk_peers or 协鑫科技 keyword
    ops.set_setting(
        cm._CRISIS_SETTINGS_KEY,
        '{"002015": {"code": "002015", "name": "协鑫能科", "peers": ["002506"], "keywords": ["协鑫能科", "002015"], "enabled": true}}',
    )
    targets = cm.get_crisis_targets(ops)
    assert targets["002015"]["hk_peers"] == ["03800"]
    assert "协鑫科技" in targets["002015"]["keywords"]
    assert "03800" in targets["002015"]["keywords"]
    assert cm.normalize_hk_code("3800.HK") == "03800"

    q_main = _mk_quote(last_px=9.10, pre_close=10.11, ld=9.10, ask1=(9.10, 300000), qts="20261217093500")
    q_peer = _mk_quote(code="002506", name="协鑫集成", last_px=1.63, pre_close=1.81, ld=1.63, ask1=(1.63, 2500000), qts="20261217093500")
    hk_rebound = {
        "03800": {
            "code": "03800",
            "symbol": "03800.HK",
            "name": "协鑫科技",
            "last_px": 0.390,
            "pre_close": 0.370,
            "open_px": 0.380,
            "high_px": 0.395,
            "low_px": 0.375,
            "pct": 5.41,
            "vol_shares": 300000000.0,
            "amount_hkd_yi": 1.15,
            "quote_ts": "2026/12/17 09:42:00",
            "delay_note": "免费源约15分钟延迟",
        }
    }

    with patch.object(cm, "fetch_orderbook_l1", return_value={"002015": q_main, "002506": q_peer}), \
         patch.object(cm, "fetch_hk_quotes", return_value=hk_rebound):
        _, _, md = cm.build_crisis_status_report("002015", ops=ops, now=datetime(2026, 12, 17, 9, 42, 0), include_news=False)
        assert "03800.HK" in md
        assert "协鑫科技" in md
        assert "+5.41%" in md
        assert "港股情绪锚研判" in md

    sent_cards: list[tuple[str, str, str]] = []
    cm._INTRADAY_STATE.clear()
    cm._LAST_ANN_POLL_TS = 1e12
    cm._LAST_NEWS_POLL_TS = 1e12

    def _fake_send(title: str, md: str, header_color: str = "blue") -> bool:
        sent_cards.append((title, md, header_color))
        return True

    with patch.object(cm, "send_feishu_card", side_effect=_fake_send), \
         patch.object(cm, "fetch_orderbook_l1", return_value={"002015": q_main, "002506": q_peer}), \
         patch.object(cm, "fetch_hk_quotes", return_value=hk_rebound):
        ev_reb = cm.run_crisis_monitor_tick(now=datetime(2026, 12, 17, 9, 42, 0), ops=ops)
        assert "002015:HK_REBOUND_03800" in ev_reb
        assert any("03800.HK" in c[0] and c[2] == "green" for c in sent_cards)

        # 16:03 HK close preview
        ev_cls = cm.run_crisis_monitor_tick(now=datetime(2026, 12, 17, 16, 3, 0), ops=ops)
        assert "002015:HK_CLOSE_1602_03800" in ev_cls
        assert any("16:02" in c[0] for c in sent_cards)

