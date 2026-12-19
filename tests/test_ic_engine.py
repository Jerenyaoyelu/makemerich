from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.ic import data_verifier as dv
from src.ic import debate_engine as de
from src.ic import distiller as dist
from src.ic import fact_builder as fb
from src.ic import grader as gr
from src.ic import personas as ps
from src.ic import pit_backtest as pb
from src.ic import web_search as ws
from src.infra.storage import DuckDBWarehouse, OpsDB, write_parquet_atomic


def _seed_synthetic_warehouse(base_dir: Path, code: str = "002015", name: str = "协鑫能科", n_days: int = 90) -> DuckDBWarehouse:
    """Create a deterministic parquet warehouse with 90 trading days for PIT & grading tests."""
    start = datetime(2026, 1, 2)
    rows = []
    px = 10.0
    for i in range(n_days):
        dt = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        pre = px
        # Upward trend then sharp drop after day 50
        px = round(pre * (1.015 if i < 50 else 0.965), 2)
        rows.append(
            {
                "trade_date": dt,
                "code": code,
                "name": name,
                "industry": "电力",
                "open_raw": pre,
                "high_raw": round(max(pre, px) * 1.01, 2),
                "low_raw": round(min(pre, px) * 0.99, 2),
                "close_raw": px,
                "pre_close_raw": pre,
                "pct": round((px / pre - 1.0) * 100.0, 2),
                "vol": 200000.0,
                "amount": 2.5e8,
                "turnover": 2.0,
                "mktcap_float_yi": 160.0,
                "is_limit_up": 0,
                "is_limit_down": 0,
            }
        )
    df = pd.DataFrame(rows)
    write_parquet_atomic(df, base_dir / "daily_bars" / "year=2026.parquet")

    anns = pd.DataFrame(
        [
            {"ann_id": "A_OLD", "code": code, "publish_ts": "2026-01-15 18:00:00", "effective_trade_date": "2026-01-16", "title": "关于协鑫能科年度经营情况公告", "is_neg_veto": 0, "is_excluded": 0},
            {"ann_id": "A_FUT", "code": code, "publish_ts": "2026-03-10 19:52:00", "effective_trade_date": "2026-03-11", "title": "关于实控人收到证监会立案告知书的公告", "is_neg_veto": 1, "is_excluded": 0},
        ]
    )
    write_parquet_atomic(anns, base_dir / "announcements" / "year=2026.parquet")
    return DuckDBWarehouse(base_dir=base_dir)


def test_fixed_personas_and_web_noise_filtering():
    agents = ps.get_fixed_agents()
    ids = [a["id"] for a in agents]
    assert ids == [
        "value_pm",
        "event_trader",
        "industry_growth_trader",
        "risk_short_hawk",
        "quant_macro_trader",
    ]
    hawk = ps.get_agent_by_id("risk_short_hawk")
    assert hawk is not None and hawk["veto_power"] is True

    # Web search spam blocking & freshness classification
    assert ws.is_blocked_source("https://guba.eastmoney.com/news,002015,123.html") is True
    assert ws.is_blocked_source("https://weibo.com/12345") is True
    assert ws.is_authoritative_source("https://www.cninfo.com.cn/new/disclosure") is True
    assert ws.is_authoritative_source("https://www.cls.cn/detail/123") is True

    ref = datetime(2026, 12, 17)
    assert ws.classify_freshness_tag("2026-12-10", now=ref)[0] == "[近30天最新催化]"
    assert ws.classify_freshness_tag("2026-10-15", now=ref)[0] == "[近期动态]"
    assert ws.classify_freshness_tag("2025-08-01", now=ref)[0] == "[历史旧闻]"


def test_data_verifier_fail_closed_and_pit_anonymization(tmp_path):
    wh = _seed_synthetic_warehouse(tmp_path / "parquet")
    ops = OpsDB(tmp_path / "ops.db")

    # 1. Fail-Closed when live quote fails
    with patch.object(dv, "fetch_orderbook_l1", return_value={}), \
         patch.object(dv, "fetch_stock_announcements", return_value=None), \
         patch.object(dv, "fetch_stock_fundamentals", return_value={}), \
         patch.object(dv, "fetch_stock_risk_profile", return_value={}), \
         patch.object(dv, "evaluate_stock_risk_gate", return_value={"status": "UNVERIFIED", "red_reasons": [], "yellow_reasons": []}), \
         patch.object(fb, "fetch_stock_web_intelligence", return_value={"provider": "none", "external_ok": False, "degraded_reason": "test", "items": []}):
        res = de.run_ic_debate("002015", ops=ops, wh=wh)
        assert res["data_health"] == "FAIL"
        assert res["final_rating"] == "DATA_BLOCKED"
        assert res["pos_cap_pct"] == 0.0

    # 2. PIT mode zero-lookahead + strict code/name anonymization
    bundle = fb.build_ic_fact_bundle("002015", as_of_date="2026-01-25", pit_mode=True, ops=ops, wh=wh)
    assert bundle["data_health"] == "PASS"
    assert "002015" not in bundle["fact_digest_md"]
    assert "协鑫能科" not in bundle["fact_digest_md"]
    assert "协鑫" not in bundle["fact_digest_md"]
    assert "立案告知书" not in bundle["fact_digest_md"]  # 2026-03-10 future filing MUST be excluded!
    assert "标的A" in bundle["fact_digest_md"]


def test_l2_debate_veto_guardrail_grading_weight_lock_and_human_approved_distillation(tmp_path):
    wh = _seed_synthetic_warehouse(tmp_path / "parquet")
    ops = OpsDB(tmp_path / "ops.db")

    # Mock LLM: Chair tries to say BUY 20%, but Risk Hawk (周总) triggers VETO!
    def _mock_llm(sys_p: str, usr_p: str, *, model: str, **kwargs) -> str:
        if "经验蒸馏审计官" in sys_p:
            return '```json\n{"lessons": [{"lesson_type": "EDGE", "regime_tag": "ALL", "pattern_tag": "近期跌停", "content": "实控人被立案叠加高质押时必须果断一票否决，严禁博弈反抽。", "salience": 0.85}]}\n```'
        if "第二轮" in usr_p:
            if "周总" in sys_p:
                return '周总坚持否决。\n```json\n{"stance": "VETO", "confidence": 90, "entry_zone": "禁止介入", "target_px": 0, "stop_px": 0, "key_tags": ["高质押", "立案"]}\n```'
            if "苏总监" in sys_p:
                return '苏总监裁决。\n```json\n{"stance": "BUY", "final_rating": "BUY", "confidence": 75, "pos_cap_pct": 0.20, "entry_zone": "10.0-10.5", "target_px": 12.5, "stop_px": 9.2, "key_tags": ["趋势"], "windvanes": ["盯03800.HK", "盯公告"]}\n```'
            return '交易员二轮回复。\n```json\n{"stance": "BUY", "confidence": 70, "entry_zone": "10.0-10.5", "target_px": 12.0, "stop_px": 9.5, "key_tags": ["形态"]}\n```'
        return "交易员第一轮独立观点。"

    # Run 2 PIT blind tests around day 50 (right before sharp drop -> 周总 VETO_SAVED!)
    bt = pb.run_pit_blind_backtest(
        [("002015", "2026-02-20"), ("002015", "2026-02-22")],
        horizon="MID_20D",
        ops=ops,
        wh=wh,
        llm_caller=_mock_llm,
        report_dir=tmp_path / "reports_ic",
    )
    assert bt["cases_run"] == 2
    assert all(s["final_rating"] == "VETO" for s in bt["sessions"])  # Hard guardrail MUST override Chair BUY!
    assert bt["grade_summary"]["graded_sessions"] == 2
    # Verify mandatory 5-expert joint HTML report is generated and persisted for every debate!
    rep_files = list((tmp_path / "reports_ic").glob("*.html"))
    assert len(rep_files) == 2
    rep_txt = rep_files[0].read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in rep_txt
    assert "五位专家联合综合调研报告" in rep_txt
    for nm in ("老陈", "阿K", "林博士", "周总", "苏总监"):
        assert nm in rep_txt

    # Verify 林博士 is PIT_EXCLUDED in PIT blind test, while 周总 earned VETO_SAVED!
    ops_df = ops.query_df("SELECT agent_id, outcome_tag FROM ic_agent_opinions")
    lin_tags = set(ops_df[ops_df["agent_id"] == "industry_growth_trader"]["outcome_tag"].tolist())
    hawk_tags = set(ops_df[ops_df["agent_id"] == "risk_short_hawk"]["outcome_tag"].tolist())
    assert lin_tags == {"PIT_EXCLUDED"}
    assert hawk_tags == {"VETO_SAVED"}

    # Verify N < 15 anti-overfit weight lock (all weights stay 0.20)
    w_map = ps.get_agent_weights(ops, regime_state="ALL", horizon="MID_20D")
    assert all(abs(v["weight"] - 0.20) < 1e-4 and v["is_dynamic"] is False for v in w_map.values())

    # Distill lessons for 周总 -> MUST start as 'candidate' (NOT injected until human approves!)
    cand = dist.distill_lessons_for_agent("risk_short_hawk", ops=ops, min_cases=2, llm_caller=_mock_llm)
    assert len(cand) == 1
    assert cand[0]["status"] == "candidate"
    assert ps.get_verified_lessons_for_agent("risk_short_hawk", ops=ops) == []

    # Human approves -> immediately injected into verified lessons; retire -> removed!
    lid = int(ops.query_df("SELECT lesson_id FROM ic_agent_lessons ORDER BY lesson_id DESC LIMIT 1").iloc[0]["lesson_id"])
    dist.approve_lesson(lid, ops=ops)
    verified = ps.get_verified_lessons_for_agent("risk_short_hawk", ops=ops)
    assert len(verified) == 1 and "一票否决" in verified[0]["content"]
    dist.retire_lesson(lid, ops=ops)
    assert ps.get_verified_lessons_for_agent("risk_short_hawk", ops=ops) == []


def test_chair_anti_fence_sitting_majority_override(tmp_path):
    """Anti-fence-sitting guardrail: >=3/5 AVOID overrides Chair WATCH -> AVOID; >=3/5 BUY (without hawk VETO/AVOID) upgrades WATCH -> BUY."""
    wh = _seed_synthetic_warehouse(tmp_path / "parquet")
    ops = OpsDB(tmp_path / "ops_chair.db")

    def _mock_bear_majority(sys_p: str, usr_p: str, *, model: str, **kwargs) -> str:
        if "第二轮" in usr_p:
            if "苏总监" in sys_p:
                return '主席骑墙。\n```json\n{"stance": "WATCH", "final_rating": "WATCH", "confidence": 65, "pos_cap_pct": 0.0, "entry_zone": "观望", "target_px": 0, "stop_px": 0, "key_tags": [], "windvanes": ["盯量能"]}\n```'
            return '专家看空。\n```json\n{"stance": "AVOID", "confidence": 80, "entry_zone": "回避", "target_px": 0, "stop_px": 0, "key_tags": ["破位"]}\n```'
        return "首轮观点。"

    r_bear = de.run_ic_debate(
        "002015", as_of_date="2026-02-20", pit_mode=True, ops=ops, wh=wh, llm_caller=_mock_bear_majority, report_dir=tmp_path / "rep1"
    )
    assert r_bear["final_rating"] == "AVOID"
    assert r_bear["pos_cap_pct"] == 0.0
    assert "多数派避险裁决" in r_bear["verdict_md"]

    def _mock_bull_majority(sys_p: str, usr_p: str, *, model: str, **kwargs) -> str:
        if "第二轮" in usr_p:
            if "苏总监" in sys_p:
                return '主席骑墙。\n```json\n{"stance": "WATCH", "final_rating": "WATCH", "confidence": 68, "pos_cap_pct": 0.0, "entry_zone": "10.0-10.5", "target_px": 12.0, "stop_px": 9.3, "key_tags": [], "windvanes": ["盯MA20"]}\n```'
            if "周总" in sys_p:
                return '无硬雷。\n```json\n{"stance": "WATCH", "confidence": 65, "entry_zone": "观察", "target_px": 0, "stop_px": 9.3, "key_tags": []}\n```'
            return '专家看多。\n```json\n{"stance": "BUY", "confidence": 75, "entry_zone": "10.0-10.5", "target_px": 12.0, "stop_px": 9.3, "key_tags": ["趋势"]}\n```'
        return "首轮观点。"

    r_bull = de.run_ic_debate(
        "002015", as_of_date="2026-02-20", pit_mode=True, ops=ops, wh=wh, llm_caller=_mock_bull_majority, report_dir=tmp_path / "rep2"
    )
    assert r_bull["final_rating"] == "BUY"
    assert 0.10 <= r_bull["pos_cap_pct"] <= 0.15
    assert "多数派进攻裁决" in r_bull["verdict_md"]


def test_ic_auto_watch_alerts_idempotent_and_10s_html_card(tmp_path):
    """BUY/WATCH IC reports auto-setup idempotent dip/breakout price alerts; AVOID/VETO skip; HTML includes 10s executive card."""
    ops = OpsDB(tmp_path / "ops_ic_alerts.db")

    # 1. BUY creates LTE BUY_DIP + GTE BREAKOUT alerts and is idempotent on re-run
    al1 = de.auto_setup_ic_watch_alerts(
        code="002517",
        name="恺英网络",
        horizon="LONG_60D",
        final_rating="BUY",
        base_price=14.89,
        entry_zone="14.20-14.90",
        stop_px=12.88,
        windvanes=["MA60 15.38 是否放量站稳（量比>1.1x）"],
        ops=ops,
    )
    assert len(al1) == 2
    by_dir = {a["direction"]: a for a in al1}
    assert by_dir["LTE"]["alert_type"] == "BUY_DIP" and 14.20 <= by_dir["LTE"]["trigger_px"] < 14.89
    assert by_dir["GTE"]["alert_type"] == "BREAKOUT" and abs(by_dir["GTE"]["trigger_px"] - 15.38) < 1e-6

    # Re-running updates in place (zero duplicate alerts!)
    al2 = de.auto_setup_ic_watch_alerts(
        code="002517",
        name="恺英网络",
        horizon="LONG_60D",
        final_rating="BUY",
        base_price=14.89,
        entry_zone="14.10-14.80",
        stop_px=12.88,
        windvanes=["站稳 15.50 右侧确认"],
        ops=ops,
    )
    assert len(ops.list_price_alerts(active_only=True)) == 2
    assert {a["alert_id"] for a in al1} == {a["alert_id"] for a in al2}

    # 2. AVOID / VETO must NOT create any watch alerts
    assert (
        de.auto_setup_ic_watch_alerts(
            code="600540",
            name="新赛股份",
            horizon="MID_20D",
            final_rating="VETO",
            base_price=4.00,
            entry_zone="3.80-4.00",
            stop_px=3.60,
            windvanes=["突破 4.50"],
            ops=ops,
        )
        == []
    )

    # 3. 10-second HTML card renders headline, vote pills, lot sizing & auto-alerts
    from src.ic.report_html import render_joint_report_html

    html_doc = render_joint_report_html(
        session_id="IC-TEST-1",
        bundle={"code": "002517", "name": "恺英网络", "as_of_date": "2026-12-19", "regime_state": "S1", "data_health": "PASS", "base_price": 14.89, "industry": "游戏", "fact_digest_md": "- **估值与盈利**：PE 13.3"},
        horizon="LONG_60D",
        final_rating="BUY",
        vetoed_by="",
        entry_zone="14.20-14.90",
        target_px=16.13,
        stop_px=12.88,
        pos_cap_pct=0.12,
        windvanes=["MA60 15.38 是否放量站稳"],
        guardrail_notes=[],
        opinions=[{"agent_id": "value_pm", "agent_name": "老陈", "title": "价值", "role_tag": "价值", "weight_used": 0.2, "stance": "BUY", "confidence": 75, "entry_zone": "14.2", "target_px": 16.13, "stop_px": 12.88, "key_tags": ["低估值"], "round1_md": "r1", "round2_md": "r2"}],
        exec_synthesis_md="综述测试",
        auto_alerts=al2,
        account_total_yuan=28825.0,
    )
    assert "quick-card" in html_doc
    assert "标的归类" in html_doc
    assert "明确操作建议" in html_doc
    assert "已自动开通飞书盘中盯盘提醒" in html_doc
    assert "潜在盈亏比" in html_doc
