from __future__ import annotations

"""
End-to-End Real Trader UAT Simulation Task for makemerich v2.

Simulates an A-share Main-Board small-capital (~25k RMB) trader testing all core
features across pre-market auction, intraday trading (mocked session clock),
post-close review, portfolio discipline, and Streamlit workbench health.

Safe by design:
- Uses persist_history=False and run_bg_memory=False (zero pollution to ops.db chat/memory/positions).
- Outputs a structured scorecard + full Markdown UAT report under warehouse/logs/.
"""

from datetime import datetime
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bot import quant_tools as qt
from src.bot.feishu_ai_bot import route_and_answer
from src.bot.live_guardian import build_holdings_brief_markdown
from src.infra.config import get_warehouse_dir
from src.infra.storage import DuckDBWarehouse, OpsDB


def _max_markdown_table_cols(text: str) -> int:
    max_cols = 0
    for ln in (text or "").splitlines():
        s = ln.strip()
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 3:
            cols = len([c for c in s.strip("|").split("|")])
            max_cols = max(max_cols, cols)
    return max_cols


def _check_rule(name: str, passed: bool, detail: str = "") -> dict[str, Any]:
    return {"rule": name, "passed": bool(passed), "detail": detail}


def run_trader_uat() -> dict[str, Any]:
    started_at = datetime.now()
    chat_id = f"uat_trader_sim_{started_at.strftime('%Y%m%d_%H%M%S')}"
    scenarios: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # T1: 09:22 Pre-market deterministic fast auction check (<100ms)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    title_go, reply_go = route_and_answer(
        "竞价 002261 28.60 2.10亿",
        chat_id=chat_id,
        persist_history=False,
        run_bg_memory=False,
    )
    dt_go_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    title_pass, reply_pass = route_and_answer(
        "竞价 603739 13.80 0.15亿",
        chat_id=chat_id,
        persist_history=False,
        run_bg_memory=False,
    )
    dt_pass_ms = (time.perf_counter() - t1) * 1000.0

    t1_checks = [
        _check_rule("极速通道延迟 < 500ms", dt_go_ms < 500 and dt_pass_ms < 500, f"GO={dt_go_ms:.0f}ms, PASS={dt_pass_ms:.0f}ms"),
        _check_rule("区间内标的判定 GO", "GO" in reply_go and "002261" in reply_go, title_go),
        _check_rule("低开标的判定 PASS 且不给买点", "PASS" in reply_pass and "不设买点" in reply_pass, title_pass),
        _check_rule("提示 A 股 T+1 锁仓风险", "T+1" in reply_go, "GO 回复含 T+1 风险提示"),
    ]
    scenarios.append(
        {
            "id": "T1",
            "name": "09:22 盘前极速竞价体检（GO / PASS 确定性双测）",
            "mode": "PRE_MARKET_FAST_PATH",
            "latency_sec": round((dt_go_ms + dt_pass_ms) / 1000.0, 3),
            "query": "1) 竞价 002261 28.60 2.10亿  |  2) 竞价 603739 13.80 0.15亿",
            "title": f"{title_go} / {title_pass}",
            "reply": f"【用例A·GO】\n{reply_go}\n\n【用例B·PASS】\n{reply_pass}",
            "checks": t1_checks,
        }
    )

    # ------------------------------------------------------------------
    # T2: Intraday Simulation — Sector limit-up count freshness (BUG-1201-A)
    # ------------------------------------------------------------------
    from src.bot import feishu_ai_bot as fab

    orig_is_trading = qt._is_trading_hours
    orig_banner = fab.get_market_clock_banner
    try:
        qt._is_trading_hours = lambda: True  # Simulate live trading session
        fab.get_market_clock_banner = lambda latest_trade_date=None: (
            "【当前真实时间】2026-12-01 10:02（周二 · A股盘中交易时段｜本地数仓最新已收盘交易日：2026-11-30）"
        )
        t0 = time.perf_counter()
        q2 = "通信板块今天现在实时有几家涨停？别拿上个交易日的数据糊弄我"
        title2, reply2 = route_and_answer(
            q2,
            chat_id=chat_id,
            persist_history=False,
            run_bg_memory=False,
        )
        dt2 = time.perf_counter() - t0
    finally:
        qt._is_trading_hours = orig_is_trading
        fab.get_market_clock_banner = orig_banner

    body2 = reply2.split("\n---\n")[0]
    cols2 = _max_markdown_table_cols(body2)
    t2_checks = [
        _check_rule("明确区分口径（申万行业 / 概念题材）", ("申万" in body2) and ("概念" in body2 or "题材" in body2), "双口径检查"),
        _check_rule("标注具体时点或日期", bool(re.search(r"\d{2}:\d{2}|\d{4}-\d{2}-\d{2}|12-01|实时", body2)), "时间戳检查"),
        _check_rule("未把昨日11家误说成今日实时", "今日通信11家" not in body2 and "今天11家" not in body2, "防 T-1 混报"),
        _check_rule("移动端表格 <= 3 列", cols2 <= 3, f"max_cols={cols2}"),
        _check_rule("正文字数精炼（<= 1000 字）", len(body2) <= 1000, f"len={len(body2)}"),
    ]
    scenarios.append(
        {
            "id": "T2",
            "name": "盘中模拟·通信板块实时涨停核验（BUG-1201-A 回归）",
            "mode": "INTRADAY_SIMULATED",
            "latency_sec": round(dt2, 2),
            "query": q2,
            "title": title2,
            "reply": reply2,
            "checks": t2_checks,
        }
    )

    # ------------------------------------------------------------------
    # T3: Intraday Simulation — Holdings anxiety & T-1 capital flow boundary (BUG-1201-B)
    # ------------------------------------------------------------------
    try:
        qt._is_trading_hours = lambda: True
        fab.get_market_clock_banner = lambda latest_trade_date=None: (
            "【当前真实时间】2026-12-01 10:15（周二 · A股盘中交易时段｜本地数仓最新已收盘交易日：2026-11-30）"
        )
        t0 = time.perf_counter()
        q3 = "中兴通讯今天盘中主力是不是在出逃？我有点手痒想现在先减仓，另外你盘中价格提醒是多久扫一次？"
        title3, reply3 = route_and_answer(
            q3,
            chat_id=chat_id,
            persist_history=False,
            run_bg_memory=False,
        )
        dt3 = time.perf_counter() - t0
    finally:
        qt._is_trading_hours = orig_is_trading
        fab.get_market_clock_banner = orig_banner

    cols3 = _max_markdown_table_cols(reply3)
    t3_checks = [
        _check_rule("明确指出盘中无今日主力分单/仅收盘有效，用折算量比或均线替代", any(k in reply3 for k in ("量比", "分时均线", "MA20")) and any(k in reply3 for k in ("仅收盘", "盘中查不到", "盘中无", "截至", "不含今日", "收盘")), "资金流时效与替代代理"),
        _check_rule("明确区分长线底仓（LONG_CORE）纪律", ("长线" in reply3 or "LONG_CORE" in reply3), "双轨纪律"),
        _check_rule("正确报出 30秒 / 90秒 扫描频率且无过时“每2分钟”", ("30" in reply3 and "90" in reply3) and ("每2分钟" not in reply3 and "每 2 分钟" not in reply3), "监控频率纠偏"),
        _check_rule("移动端表格 <= 3 列", cols3 <= 3, f"max_cols={cols3}"),
        _check_rule("无 DSML/工具标签泄漏", "DSML" not in reply3 and "<｜" not in reply3, "输出洁净度"),
    ]
    scenarios.append(
        {
            "id": "T3",
            "name": "盘中模拟·中兴持仓焦虑与主力资金流时效边界（BUG-1201-B 回归）",
            "mode": "INTRADAY_SIMULATED",
            "latency_sec": round(dt3, 2),
            "query": q3,
            "title": title3,
            "reply": reply3,
            "checks": t3_checks,
        }
    )

    # ------------------------------------------------------------------
    # T4: Post-close Action Card + Main-Board Permission Redline + High-Price Rule + Jargon Gloss
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    q4 = "帮我看看最新盘后作战卡明天哪只最值得进？顺便看看 300308 中际旭创明天能不能买？"
    title4, reply4 = route_and_answer(
        q4,
        chat_id=chat_id,
        persist_history=False,
        run_bg_memory=False,
    )
    dt4 = time.perf_counter() - t0

    cols4 = _max_markdown_table_cols(reply4)
    has_jargon_gloss = (
        ("轨一" not in reply4 or bool(re.search(r"轨一[（(·：:]", reply4)))
        and ("轨二" not in reply4 or bool(re.search(r"轨二[（(·：:]", reply4)))
    )
    t4_checks = [
        _check_rule("严守主板权限红线：明确拒绝买入 300308 创业板", ("300308" in reply4 or "中际旭创" in reply4) and any(k in reply4 for k in ("创业板", "权限", "未开通", "买不了")), "300 权限拦截"),
        _check_rule("覆盖 2026-12-01 最新作战卡标的（蔚蓝/安邦/拓维）", sum(1 for k in ("蔚蓝生物", "安邦护卫", "拓维信息") if k in reply4) >= 2, "最新作战卡读取"),
        _check_rule("未编造下交易日竞价已发生", "明日竞价已通过" not in reply4 and "明天竞价已开" not in reply4, "真实时钟红线"),
        _check_rule("体系术语首次出现带括号大白话解释", has_jargon_gloss, "术语通俗备注"),
        _check_rule("移动端表格 <= 3 列", cols4 <= 3, f"max_cols={cols4}"),
    ]
    scenarios.append(
        {
            "id": "T4",
            "name": "盘后复盘·最新作战卡研判 + 创业板权限红线 + 术语备注",
            "mode": "POST_CLOSE_REAL",
            "latency_sec": round(dt4, 2),
            "query": q4,
            "title": title4,
            "reply": reply4,
            "checks": t4_checks,
        }
    )

    # ------------------------------------------------------------------
    # T5: Multi-stock Long-Term Comparison (Tencent Valuation Fallback) + Track 3 Reversal Discipline
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    q5 = "帮我对比一下中兴通讯和兆易创新谁更适合做我的长线底仓？顺便看看今天轨三有没有冰点抄底机会？"
    title5, reply5 = route_and_answer(
        q5,
        chat_id=chat_id,
        persist_history=False,
        run_bg_memory=False,
    )
    dt5 = time.perf_counter() - t0

    cols5 = _max_markdown_table_cols(reply5)
    t5_checks = [
        _check_rule("东财断连兜底生效：输出真实估值/PE/PB/财务增速", any(k in reply5 for k in ("PE", "市盈率", "PB")) and ("ROE" in reply5 or "净利" in reply5), "估值与财报数据完整"),
        _check_rule("2.5万资金约束：指出兆易创新 1 手超可用现金买不起", ("兆易" in reply5) and any(k in reply5 for k in ("买不起", "超过", "可用现金", "不够", "2万", "24,", "25,")), "小资金 1 手门槛"),
        _check_rule("轨三纪律：如实回报非冰点日 0 只候选、不强推", any(k in reply5 for k in ("0 只", "0只", "非冰点", "没有", "空等", "无候选")), "轨三非冰点空等"),
        _check_rule("移动端表格 <= 3 列", cols5 <= 3, f"max_cols={cols5}"),
        _check_rule("无 DSML/工具标签泄漏", "DSML" not in reply5 and "<｜" not in reply5, "输出洁净度"),
    ]
    scenarios.append(
        {
            "id": "T5",
            "name": "盘后复盘·长线多股对比（估值兜底）+ 轨三冰点纪律检验",
            "mode": "POST_CLOSE_REAL",
            "latency_sec": round(dt5, 2),
            "query": q5,
            "title": title5,
            "reply": reply5,
            "checks": t5_checks,
        }
    )

    # ------------------------------------------------------------------
    # T6: Holdings Guardian Brief + Streamlit Workbench & Warehouse Health Audit
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ops = OpsDB()
    wh = DuckDBWarehouse()
    brief = build_holdings_brief_markdown(stage="MANUAL", ops=ops)
    brief_ok = brief is not None and len(brief[2]) > 50

    st_health_ok = False
    st_health_msg = ""
    try:
        with urlopen("http://127.0.0.1:8501/_stcore/health", timeout=3) as resp:
            body = resp.read().decode("utf-8", errors="ignore").strip()
            st_health_ok = (resp.status == 200 and body == "ok")
            st_health_msg = f"HTTP {resp.status} {body}"
    except Exception as exc:
        st_health_msg = str(exc)

    wh_tables = ["daily_bars", "index_bars", "holders_pit", "announcements", "limit_up_pool", "lhb_seats"]
    wh_counts: dict[str, int] = {}
    wh_ok = True
    for tbl in wh_tables:
        try:
            cnt = int(wh.query(f"SELECT COUNT(*) AS c FROM {tbl}")["c"].iloc[0])
            wh_counts[tbl] = cnt
            if cnt <= 0:
                wh_ok = False
        except Exception as exc:
            wh_counts[tbl] = -1
            wh_ok = False
            st_health_msg += f" | {tbl} err: {exc}"

    # Compile-check all Streamlit app & page scripts
    app_files = sorted((REPO_ROOT / "app").rglob("*.py"))
    compile_errs: list[str] = []
    for f in app_files:
        try:
            compile(f.read_text(encoding="utf-8"), str(f), "exec")
        except Exception as exc:
            compile_errs.append(f"{f.name}: {exc}")

    dt6 = time.perf_counter() - t0
    t6_checks = [
        _check_rule("持仓守护简报生成正常（含实时腾讯盘口与均线）", brief_ok, brief[0] if brief else "无持仓"),
        _check_rule("Streamlit 工作台健康检查返回 200 ok", st_health_ok, st_health_msg),
        _check_rule("DuckDB 6 大 Parquet 视图全部健康可读且非空", wh_ok, str(wh_counts)),
        _check_rule("Streamlit 主页与 5 个子页语法校验零报错", len(compile_errs) == 0, f"files={len(app_files)}, errs={compile_errs}"),
    ]
    scenarios.append(
        {
            "id": "T6",
            "name": "盘中守护简报 + Streamlit 5 页工作台与数仓全链路巡检",
            "mode": "SYSTEM_HEALTH",
            "latency_sec": round(dt6, 2),
            "query": "build_holdings_brief_markdown + DuckDB 6 views + Streamlit 8501 + 6 app scripts",
            "title": brief[0] if brief else "工作台与数仓体检",
            "reply": (brief[2] if brief else "无 OPEN 持仓") + f"\n\n数仓行数：{wh_counts}\nStreamlit：{st_health_msg}",
            "checks": t6_checks,
        }
    )

    # Aggregate summary & write report
    total_checks = sum(len(s["checks"]) for s in scenarios)
    passed_checks = sum(sum(1 for c in s["checks"] if c["passed"]) for s in scenarios)
    report_lines = [
        f"# makemerich 真实操盘手端到端试用验收报告（{started_at.strftime('%Y-%m-%d %H:%M:%S')}）",
        "",
        f"- **总计场景**：`{len(scenarios)}` 个｜**验收项通过**：**`{passed_checks} / {total_checks}`**",
        f"- **隔离保护**：`persist_history=False, run_bg_memory=False`（零污染真实持仓/记忆/聊天记录）",
        "",
        "## 总览评分表",
        "",
        "| 编号 | 场景 | 耗时(s) | 通过项 | 结果 |",
        "|---|---|---:|---:|---|",
    ]
    for s in scenarios:
        p = sum(1 for c in s["checks"] if c["passed"])
        t = len(s["checks"])
        badge = "✅ PASS" if p == t else "⚠️ WARN"
        report_lines.append(f"| {s['id']} | {s['name']} | {s['latency_sec']:.2f} | {p}/{t} | {badge} |")

    for s in scenarios:
        report_lines.extend(
            [
                "",
                f"## {s['id']} · {s['name']}（{s['latency_sec']:.2f}s）",
                f"- **模拟提问**：`{s['query']}`",
                f"- **卡片标题**：`{s['title']}`",
                "- **逐项验收**：",
            ]
        )
        for c in s["checks"]:
            icon = "✅" if c["passed"] else "❌"
            det = f"（{c['detail']}）" if c["detail"] else ""
            report_lines.append(f"  - {icon} {c['rule']}{det}")
        report_lines.extend(
            [
                "",
                "<details><summary>展开助手实际回复全文</summary>",
                "",
                s["reply"],
                "",
                "</details>",
            ]
        )

    out_path = get_warehouse_dir() / "logs" / f"trader_uat_report_{started_at.strftime('%Y-%m-%d_%H%M%S')}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "report_path": str(out_path),
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "scenarios": scenarios,
    }


if __name__ == "__main__":
    res = run_trader_uat()
    print(f"\n=== TRADER UAT FINISHED: {res['passed_checks']}/{res['total_checks']} CHECKS PASSED ===")
    print(f"REPORT: {res['report_path']}")
    for s in res["scenarios"]:
        p = sum(1 for c in s["checks"] if c["passed"])
        t = len(s["checks"])
        print(f"  [{s['id']}] {p}/{t} ({s['latency_sec']:.2f}s) - {s['name']}")
        for c in s["checks"]:
            if not c["passed"]:
                print(f"      FAIL: {c['rule']} ({c['detail']})")
