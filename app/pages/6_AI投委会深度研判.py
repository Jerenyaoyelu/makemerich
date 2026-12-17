from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ic.debate_engine import run_ic_debate, run_l1_quick_screen
from src.ic.distiller import approve_lesson, distill_all_agents, retire_lesson
from src.ic.grader import grade_pending_ic_sessions
from src.ic.personas import get_agent_weights, get_fixed_agents, get_ic_models
from src.ic.pit_backtest import run_pit_blind_backtest
from src.infra.calendar import normalize_code
from src.infra.storage import OpsDB

st.title("🏛️ AI 投委会深度研判中心（固定五角色博弈 + 蒸馏进化）")
pro_m, econ_m = get_ic_models()
st.caption(
    f"v2.0 架构：Stage 0 五重数据体检闸门（Fail-Closed） → L1 轻量排雷（`{econ_m}`） → L2 固定五角色两轮博弈（`{pro_m}`） → "
    "T+5/20/60 自动批改与人工审批经验进化。飞书随时发 `/ic 代码` 或 `/ic_l1 代码` 同步触发。"
)

ops = OpsDB()
agents = get_fixed_agents()
agent_name_map = {a["id"]: f"{a['name']}（{a['role_tag']}）" for a in agents}


def _load_existing_candidate_pool() -> list[tuple[str, str, str]]:
    """Reuse existing makemerich pickers (daily_signals / reversal_signals / watchlist / positions)."""
    items: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    queries = [
        ("持仓", "SELECT code, name FROM positions WHERE status = 'OPEN'"),
        ("自选", "SELECT code, name FROM bot_watchlist ORDER BY added_at DESC LIMIT 12"),
        ("今日作战卡", "SELECT code, name FROM daily_signals WHERE trade_date = (SELECT MAX(trade_date) FROM daily_signals) LIMIT 10"),
        ("轨三反转", "SELECT code, name FROM reversal_signals WHERE trade_date = (SELECT MAX(trade_date) FROM reversal_signals) ORDER BY score DESC LIMIT 8"),
    ]
    for src, sql in queries:
        try:
            df = ops.query_df(sql)
            for _, r in df.iterrows():
                c = normalize_code(str(r.get("code") or ""))
                if c and c not in seen:
                    seen.add(c)
                    items.append((c, str(r.get("name") or c), src))
        except Exception:
            pass
    return items


tab_run, tab_hist, tab_evo, tab_pit = st.tabs([
    "🎯 发起 L1/L2 投委会研判",
    "📜 历史研判档案回放",
    "🏆 固定五角色战绩与经验审批台",
    "⏱️ 脱敏 PIT 历史时间机器盲测",
])

# --- Tab 1: Run L1 / L2 IC Research ---
with tab_run:
    pool_items = _load_existing_candidate_pool()
    c1, c2, c3 = st.columns([2.2, 1.5, 1.5])
    with c1:
        manual_code = st.text_input("输入主板股票代码（6位）", value="002015", placeholder="如 002015 / 600519")
    with c2:
        horizon_choice = st.selectbox(
            "评估周期",
            ["MID_20D", "SHORT_5D", "LONG_60D"],
            format_func=lambda x: {"SHORT_5D": "🔥 短线波段 (3-10日)", "MID_20D": "📈 中线主升 (1-3月)", "LONG_60D": "🏛️ 长线底仓 (3-12月)"}[x],
        )
    with c3:
        if pool_items:
            pick = st.selectbox(
                "或从现有候选池快捷选股",
                ["-- 手动输入优先 --"] + [f"{c} {nm} [{src}]" for c, nm, src in pool_items],
            )
            if pick != "-- 手动输入优先 --":
                manual_code = pick.split()[0]

    b1, b2, b3 = st.columns([1.4, 1.8, 1.8])
    run_l1_btn = b1.button("⚡ L1 单股快速排雷（~5秒）", use_container_width=True)
    run_l2_btn = b2.button("🏛️ L2 启动固定五角色两轮博弈", type="primary", use_container_width=True)
    run_batch_l1_btn = b3.button("🧹 L1 批量预审现有候选池 Top 5", use_container_width=True)

    if run_batch_l1_btn:
        batch_codes = [c for c, _, _ in pool_items[:5]]
        if not batch_codes:
            st.warning("当前持仓/自选/作战卡候选池为空，请先手动输入代码或添加自选股。")
        else:
            rows = []
            prog = st.progress(0.0, text="正在批量执行 Stage 0 数据体检 + 周总 L1 排雷预审...")
            for idx, bc in enumerate(batch_codes):
                try:
                    res = run_l1_quick_screen(bc, horizon=horizon_choice, ops=ops)
                    rows.append(
                        {
                            "代码": res["code"],
                            "简称": res["name"],
                            "现价": res["base_price"],
                            "数据体检": res["data_health"],
                            "L1结论": res["decision"],
                            "风险等级": res.get("risk_level", ""),
                            "放行L2": "✅" if res.get("pass_to_l2") else "❌",
                            "周总一句话定性": res.get("summary", ""),
                        }
                    )
                except Exception as exc:
                    rows.append({"代码": bc, "简称": "", "现价": 0, "数据体检": "ERR", "L1结论": "ERROR", "风险等级": "", "放行L2": "❌", "周总一句话定性": str(exc)[:100]})
                prog.progress((idx + 1) / len(batch_codes))
            st.success("L1 批量预审完成！建议仅对标注 ✅ 的 Top 1–2 只进入 L2 深度博弈。")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if run_l1_btn and manual_code.strip():
        with st.spinner(f"正在对 `{normalize_code(manual_code)}` 执行 Stage 0 数据体检 + L1 排雷预审..."):
            try:
                res = run_l1_quick_screen(manual_code, horizon=horizon_choice, ops=ops)
                badge_fn = st.success if res.get("pass_to_l2") else (st.error if res["decision"] in ("REJECT_VETO", "DATA_BLOCKED") else st.warning)
                badge_fn(
                    f"**L1 预审结果：`{res['decision']}`** ｜ `{res['code']} {res['name']}` 现价 `{res['base_price']:.2f}` ｜ "
                    f"数据体检 `{res['data_health']}` ｜ 风险等级 `{res.get('risk_level', '-')}`\n\n{res.get('summary', '')}"
                )
            except Exception as exc:
                st.error(f"L1 预审异常：{exc}")

    if run_l2_btn and manual_code.strip():
        with st.spinner(f"正在对 `{normalize_code(manual_code)}` 执行 Stage 0 体检 + 固定五角色两轮对抗博弈（约 45–90 秒）..."):
            try:
                res = run_ic_debate(manual_code, horizon=horizon_choice, mode=f"L2_{horizon_choice.split('_')[0]}", ops=ops)
                st.session_state["last_ic_result"] = res
            except Exception as exc:
                st.error(f"L2 投委会博弈异常：{exc}")

    res = st.session_state.get("last_ic_result")
    if res:
        dh = res.get("data_health", "")
        dh_color = "🟢" if dh == "PASS" else ("🟡" if dh == "DEGRADED" else "🔴")
        st.markdown(f"#### {dh_color} 数据体检：`{dh}` ｜ 终审评级：**`{res['final_rating']}`** ｜ 建议仓位上限：**`{res['pos_cap_pct']*100:.0f}%`**")
        if res.get("joint_report_html") or res.get("joint_report_md"):
            dl_c1, dl_c2 = st.columns([3.5, 1.5])
            if res.get("report_path"):
                dl_c1.caption(f"📄 已自动归档五位专家联合综合调研报告（HTML）：`{res['report_path']}`")
            html_payload = res.get("joint_report_html") or ""
            if html_payload:
                dl_c2.download_button(
                    "📥 下载综合调研报告 (.html)",
                    data=html_payload.encode("utf-8"),
                    file_name=f"{res['as_of_date']}_{res['code']}_{res['name']}_五专家综合研报.html",
                    mime="text/html",
                    use_container_width=True,
                )
            with st.expander("📑 阅读完整《五位专家联合综合调研报告》", expanded=True):
                if html_payload:
                    st.components.v1.html(html_payload, height=780, scrolling=True)
                else:
                    st.markdown(res["joint_report_md"])
        else:
            st.markdown(res["verdict_md"])

        with st.expander("🔍 查看 Stage 0 数据体检明细与统一事实基线", expanded=False):
            st.markdown(res["bundle"]["fact_digest_md"])

        if res.get("opinions"):
            st.subheader("⚔️ 固定五角色两轮交锋全记录")
            for op in res["opinions"]:
                with st.expander(
                    f"{op['agent_name']} · {op['title']}（终局 `{op['stance']}` ｜ 信心 `{op['confidence']:.0f}%` ｜ 权重 `{op['weight_used']*100:.0f}%`）",
                    expanded=(op["agent_id"] in ("risk_short_hawk", "quant_macro_trader")),
                ):
                    st.markdown("**【Round 1 · 独立亮牌】**")
                    st.markdown(op["round1_md"] or "无")
                    st.divider()
                    st.markdown("**【Round 2 · 交叉质询与终极表态】**")
                    st.markdown(op["round2_md"] or "无")

# --- Tab 2: Historical IC Sessions ---
with tab_hist:
    sess_df = ops.query_df(
        "SELECT session_id, as_of_date, code, name, mode, horizon, data_health, base_price, "
        "final_rating, vetoed_by, pos_cap_pct, ret_5d, ret_20d, ret_60d, graded_status, created_at "
        "FROM ic_sessions ORDER BY created_at DESC LIMIT 60"
    )
    if sess_df.empty:
        st.info("暂无投委会历史档案，可在「发起 L1/L2 投委会研判」中运行首次调研。")
    else:
        st.dataframe(sess_df, use_container_width=True, hide_index=True)
        sel_sid = st.selectbox("选择档案编号回放完整辩论", sess_df["session_id"].tolist())
        if sel_sid:
            s_one = ops.query_df("SELECT * FROM ic_sessions WHERE session_id = ? LIMIT 1", (sel_sid,))
            if not s_one.empty:
                sr = s_one.iloc[0]
                jr = str(sr.get("joint_report_md") or "").strip()
                rpath = str(sr.get("report_path") or "").strip()
                html_text = ""
                if rpath and rpath.lower().endswith(".html") and Path(rpath).exists():
                    html_text = Path(rpath).read_text(encoding="utf-8", errors="ignore")
                if html_text:
                    st.download_button(
                        "📥 下载该期《五位专家联合综合调研报告》(.html)",
                        data=html_text.encode("utf-8"),
                        file_name=f"{sr['as_of_date']}_{sr['code']}_{sr['name']}_五专家综合研报.html",
                        mime="text/html",
                        key=f"dl_hist_{sel_sid}",
                    )
                    with st.expander("📑 预览该期完整《五位专家联合综合调研报告》(HTML)", expanded=True):
                        st.components.v1.html(html_text, height=780, scrolling=True)
                elif jr:
                    st.download_button(
                        "📥 下载该期《五位专家联合综合调研报告》(.md)",
                        data=jr.encode("utf-8"),
                        file_name=f"{sr['as_of_date']}_{sr['code']}_{sr['name']}_五专家综合研报.md",
                        mime="text/markdown",
                        key=f"dl_hist_{sel_sid}",
                    )
                    with st.expander("📑 查看该期完整《五位专家联合综合调研报告》", expanded=True):
                        st.markdown(jr)
                else:
                    st.markdown(str(sr.get("verdict_md") or ""))
                with st.expander("查看该期统一事实基线", expanded=False):
                    st.markdown(str(sr.get("fact_digest_md") or ""))
                ops_df = ops.query_df("SELECT * FROM ic_agent_opinions WHERE session_id = ? ORDER BY id ASC", (sel_sid,))
                for _, orow in ops_df.iterrows():
                    with st.expander(
                        f"{orow['agent_name']}（{orow['stance']} ｜ 信心 {orow['confidence']:.0f}% ｜ 结算 `{orow['outcome_tag'] or '待批改'}`）"
                    ):
                        st.markdown("**Round 1**\n\n" + str(orow.get("round1_md") or ""))
                        st.divider()
                        st.markdown("**Round 2**\n\n" + str(orow.get("round2_md") or ""))

# --- Tab 3: Agent Leaderboard & Human-in-the-Loop Lesson Approval ---
with tab_evo:
    ec1, ec2 = st.columns(2)
    if ec1.button("📊 立即批改到期实盘/盲测（T+5/T+20/T+60）", use_container_width=True):
        with st.spinner("正在对照本地 daily_bars 批改所有待结算投委会记录..."):
            g = grade_pending_ic_sessions(ops=ops)
        st.success(f"批改完成：结算会议 `{g['graded_sessions']}` 场｜结算角色观点 `{g['graded_opinions']}` 条｜更新权重桶 `{g['weights_updated']}` 个")
        st.rerun()

    if ec2.button("🧪 从已结算案例蒸馏新经验草稿（需人工审批）", type="primary", use_container_width=True):
        with st.spinner("正在用经济模型逐角色复盘蒸馏（严格隔离各角色职责边界）..."):
            try:
                dist = distill_all_agents(ops=ops, min_cases=2)
                cnt = sum(len(v) for v in dist.values())
                st.success(f"蒸馏完成，共生成 `{cnt}` 条待审批 `candidate` 经验草稿，请在下方逐条审核。")
                st.rerun()
            except Exception as exc:
                st.error(f"经验蒸馏失败：{exc}")

    st.subheader("固定五角色当前能力档案与动态权重（单桶 N < 15 自动锁定基准权重）")
    w_map = get_agent_weights(ops, regime_state="ALL", horizon="MID_20D")
    w_rows = []
    for ag in agents:
        aid = ag["id"]
        wi = w_map[aid]
        w_rows.append(
            {
                "角色": f"{ag['name']} · {ag['title']}",
                "职责标签": ag["role_tag"],
                "硬否决权": "🛡️ 永久" if ag.get("veto_power") else "-",
                "当前权重": f"{wi['weight']*100:.1f}%",
                "权重状态": "动态生效" if wi["is_dynamic"] else f"冷启动锁定({wi['sample_n']}/{wi['min_samples']})",
                "已结算样本": wi["sample_n"],
                "胜率/躲坑率": f"{wi['win_rate']*100:.1f}% / {wi['veto_dodge_rate']*100:.1f}%",
                "Brier校准(越低越准)": f"{wi['brier_score']:.3f}",
            }
        )
    st.dataframe(pd.DataFrame(w_rows), use_container_width=True, hide_index=True)

    st.subheader("📝 角色专属经验库（人工审批制：仅 `verified` 经验会注入未来调研）")
    cand_df = ops.query_df("SELECT * FROM ic_agent_lessons WHERE status = 'candidate' ORDER BY lesson_id DESC")
    if not cand_df.empty:
        st.markdown("##### ⏳ 待你审批的新蒸馏草稿（`candidate`）")
        for _, r in cand_df.iterrows():
            lid = int(r["lesson_id"])
            lt = "✅命中法宝" if r["lesson_type"] == "EDGE" else "🚫踩坑戒律"
            with st.container(border=True):
                x1, x2, x3 = st.columns([5, 1, 1])
                x1.markdown(
                    f"**`#{lid}` {agent_name_map.get(r['agent_id'], r['agent_id'])} · {lt}** "
                    f"（适用 `{r['regime_tag']}/{r['pattern_tag']}` · 权重 `{r['salience']:.2f}`）\n\n{r['content']}"
                )
                if x2.button("✅ 批准", key=f"app_ls_{lid}", type="primary", use_container_width=True):
                    approve_lesson(lid, ops=ops)
                    st.rerun()
                if x3.button("🗑️ 驳回", key=f"rej_ls_{lid}", use_container_width=True):
                    retire_lesson(lid, ops=ops)
                    st.rerun()
    else:
        st.info("当前无待审批的经验草稿。")

    ver_df = ops.query_df("SELECT * FROM ic_agent_lessons WHERE status = 'verified' ORDER BY agent_id, salience DESC")
    if not ver_df.empty:
        st.markdown("##### ✅ 已生效角色经验（`verified`）")
        for _, r in ver_df.iterrows():
            lid = int(r["lesson_id"])
            lt = "✅EDGE" if r["lesson_type"] == "EDGE" else "🚫PITFALL"
            with st.container(border=True):
                y1, y2 = st.columns([5.5, 1])
                y1.markdown(
                    f"**`#{lid}` {agent_name_map.get(r['agent_id'], r['agent_id'])} · {lt}** ｜ "
                    f"命中 `{r['hit_count']}` / 失效 `{r['miss_count']}` ｜ 权重 `{r['salience']:.2f}`\n\n{r['content']}"
                )
                if y2.button("下线", key=f"ret_ls_{lid}", use_container_width=True):
                    retire_lesson(lid, ops=ops)
                    st.rerun()

# --- Tab 4: Anonymized PIT Blind Backtest ---
with tab_pit:
    st.markdown(
        "严格零未来函数 + **股票代码/名称/实控人强制脱敏匿名化**（封死大模型背答案）。\n"
        "- 仅用于冷启动校准结构化 4 角色（周总排雷 / 老陈估值 / 阿K量价筹码 / 苏总监赔率）；\n"
        "- 产业成长派（林博士）在无新闻 PIT 盲测中自动标记 `PIT_EXCLUDED`，只通过实盘新闻快照进化。"
    )
    pit_input = st.text_area(
        "输入历史盲测样本（每行格式：代码,YYYY-MM-DD）",
        value="002015,2026-01-20\n002015,2026-05-15",
        height=100,
    )
    pit_horizon = st.selectbox("盲测结算周期", ["MID_20D", "SHORT_5D", "LONG_60D"], key="pit_hor")
    if st.button("⏱️ 启动脱敏 PIT 历史盲测并自动批改", type="primary"):
        pairs: list[tuple[str, str]] = []
        for ln in pit_input.splitlines():
            parts = [p.strip() for p in ln.replace("，", ",").split(",") if p.strip()]
            if len(parts) >= 2:
                pairs.append((normalize_code(parts[0]), parts[1][:10]))
        if not pairs:
            st.warning("请至少输入一行合法的 `代码,YYYY-MM-DD`。")
        else:
            with st.spinner(f"正在运行 {len(pairs)} 个脱敏 PIT 盲测案例并自动结算..."):
                try:
                    bres = run_pit_blind_backtest(pairs, horizon=pit_horizon, ops=ops)
                    st.success(f"完成 {bres['cases_run']} 个脱敏盲测，自动批改 {bres['grade_summary']['graded_sessions']} 场。")
                    st.dataframe(pd.DataFrame(bres["sessions"]), use_container_width=True, hide_index=True)
                    if bres.get("agent_scorecard"):
                        st.dataframe(pd.DataFrame(bres["agent_scorecard"]), use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(f"PIT 盲测运行异常：{exc}")
