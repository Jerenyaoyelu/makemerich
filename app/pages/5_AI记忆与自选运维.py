from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bot.memory_manager import (
    compute_effective_score,
    ensure_seed_memories,
    manual_add_memory,
    run_memory_consolidation,
)
from src.infra.calendar import normalize_code
from src.infra.storage import OpsDB
from src.jobs.catchup_sync import detect_missing_trade_dates, run_catchup_sync

st.title("🧠 AI 记忆、双轨自选池与本地数仓运维台")
st.caption("与飞书 AI 投研助理实时共用同一份 ops.db：在这里修改自选池、目标低吸价或长期记忆，飞书机器人与盘中守护线程立即生效。")

ops = OpsDB()
ensure_seed_memories(ops)

tab_wl, tab_mem, tab_pred, tab_ops = st.tabs([
    "⭐ 双轨自选池（短线 / 长线底仓）",
    "🧠 AI 三层记忆治理",
    "📈 AI 预测战绩与历史盲测",
    "📦 数仓缺日补齐与对话审计",
])

# --- Tab 1: Watchlist ---
with tab_wl:
    st.subheader("添加或更新自选股（支持设置长线目标低吸提醒价）")
    with st.form("wl_form"):
        c1, c2, c3, c4, c5 = st.columns([1.2, 1.4, 1.4, 1.3, 2.2])
        w_code = c1.text_input("股票代码 (主板)", placeholder="如 000063")
        w_name = c2.text_input("股票简称", placeholder="如 中兴通讯")
        w_bucket = c3.selectbox("分组", ["🔥 短线情绪 (SHORT)", "🏛️ 长线底仓 (LONG)"])
        w_target = c4.number_input("盘中目标低吸价(0=不设)", min_value=0.0, value=0.0, step=0.5)
        w_note = c5.text_input("跟踪逻辑备注", placeholder="如：等回踩25元分批建底仓")
        if st.form_submit_button("加入 / 更新自选池", type="primary"):
            if w_code.strip():
                b_code = "LONG" if "LONG" in w_bucket else "SHORT"
                ops.upsert_watchlist(
                    normalize_code(w_code),
                    name=w_name.strip(),
                    bucket=b_code,
                    note=w_note.strip(),
                    target_buy_px=w_target if w_target > 0 else None,
                )
                st.success(f"已同步 `{normalize_code(w_code)} {w_name.strip()}` 至自选池（盘中守护与 18:15 公告排雷立即覆盖）！")
                st.rerun()

    wl_df = ops.list_watchlist()
    if wl_df.empty:
        st.info("当前自选池为空，可在上方表单添加或在飞书群直接说“把中兴通讯加入长线自选，目标价25元”。")
    else:
        for _, r in wl_df.iterrows():
            tag = "🏛️ 长线底仓" if r["bucket"] == "LONG" else "🔥 短线情绪"
            t_str = f" ｜ 🎯 目标低吸提醒：`{r['target_buy_px']} 元`" if pd.notna(r.get("target_buy_px")) and float(r.get("target_buy_px") or 0) > 0 else ""
            with st.container(border=True):
                x1, x2 = st.columns([5, 1])
                x1.markdown(f"**[{tag}] `{r['code']}` {r['name']}**{t_str}\n\n备注：{r['note'] or '无'} · 添加于 `{r['added_at']}`")
                if x2.button("移出", key=f"rm_wl_{r['code']}", use_container_width=True):
                    ops.remove_watchlist(str(r["code"]))
                    st.rerun()

# --- Tab 2: Three-Tier Memory ---
with tab_mem:
    mc1, mc2 = st.columns([3, 1.5])
    with mc1:
        with st.form("mem_add_form"):
            new_mem = st.text_input("手动写入长期记忆（如：记住：我总资金10万，单票短线不超过1.2万）")
            if st.form_submit_button("写入记忆", type="primary"):
                if new_mem.strip():
                    _, msg = manual_add_memory(new_mem, ops=ops)
                    st.success(msg)
                    st.rerun()
    with mc2:
        st.write("")
        st.write("")
        if st.button("🧼 立即执行记忆衰减与清洗", use_container_width=True):
            with st.spinner("正在执行硬到期归档、艾宾浩斯衰减与冗余合并..."):
                res = run_memory_consolidation(ops=ops)
            st.success(
                f"清洗完成：硬到期 `{res['expired']}` ｜ 衰减 `{res['decayed']}` ｜ 合并 `{res['merged']}` ｜ 清理旧大上下文 `{res.get('pruned_ctx', 0)}`"
            )
            st.rerun()

    mem_df = ops.list_active_memories()
    if mem_df.empty:
        st.info("暂无活跃长期记忆。")
    else:
        now = datetime.now()
        cat_cn = {"USER_PREF": "📌 L2 核心画像", "TRADE_LESSON": "📝 L3 复盘教训", "STOCK_THESIS": "🔎 L3 个股跟踪"}
        for _, r in mem_df.iterrows():
            mid = int(r["id"])
            sc = compute_effective_score(str(r["category"]), float(r["salience"]), str(r["updated_at"]), int(r["access_count"]), now=now)
            vu = str(r.get("valid_until") or "").strip()
            exp_s = f" ｜ 有效至 `{vu}`" if vu else " ｜ 长期有效"
            code_s = f" `{r['entity_code']}`" if r["entity_code"] else ""
            with st.container(border=True):
                a1, a2 = st.columns([5.2, 1])
                a1.markdown(
                    f"**`#{mid}` {cat_cn.get(str(r['category']), r['category'])}{code_s}** — `权重 {sc:.2f}`{exp_s}（来源 `{r['source']}`）\n\n"
                    f"{r['content']}"
                )
                if a2.button("删除", key=f"del_mem_{mid}", use_container_width=True):
                    ops.set_memory_status(mid, "deleted")
                    st.rerun()

# --- Tab 3: Live AI Predictions & Calibration ---
with tab_pred:
    from src.bot.prediction_tracker import grade_pending_predictions

    pc1, pc2 = st.columns([3, 1.5])
    pc1.subheader("📈 AI 实盘前瞻预测自动对账榜（T+1 / T+3 / T+5）")
    if pc2.button("🔄 立即核对历史预测涨跌幅", use_container_width=True):
        gres = grade_pending_predictions(ops=ops)
        st.success(f"核对完成：本次更新 `{gres['graded']}` 条，尚待 T+5 收盘 `{gres['pending']}` 条。")
        st.rerun()

    pred_df = ops.query_df("SELECT * FROM bot_predictions ORDER BY pred_date DESC, pred_id DESC LIMIT 100")
    if pred_df.empty:
        st.info("暂无实盘登记的 AI 个股裁决。下周开始在飞书群里问个股时，系统将自动提取 🟢/🟡/❌ 裁决并在每日 15:35 盘后自动对账。")
    else:
        g3 = pred_df[pred_df["ret_t3"].notna()]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("累计登记裁决", len(pred_df))
        m2.metric("已满 T+3 对账", len(g3))
        bull_g = g3[(g3["verdict"] == "BULL") & (g3["t1_buyable"] == 1)]
        avoid_g = g3[g3["verdict"] == "AVOID"]
        m3.metric("🟢 看多可买 T+3 均值", f"{bull_g['ret_t3'].mean():+.2f}%" if not bull_g.empty else "待样本")
        m4.metric(
            "❌ 排雷 T+3 躲跌率",
            f"{(avoid_g['close_ret_t3'] < 0).mean()*100:.0f}%" if (not avoid_g.empty and avoid_g["close_ret_t3"].notna().any()) else "待样本",
        )
        show_p = pred_df[["pred_date", "code", "name", "verdict", "base_price", "t1_buyable", "ret_t1", "ret_t3", "ret_t5", "rationale"]].copy()
        show_p["t1_buyable"] = show_p["t1_buyable"].map(lambda x: "✅可买" if x == 1 else ("🔒一字" if x == 0 else "待对账"))
        for col in ("ret_t1", "ret_t3", "ret_t5"):
            show_p[col] = show_p[col].map(lambda x: f"{float(x):+.2f}%" if pd.notna(x) else "待对账")
        show_p = show_p.rename(
            columns={
                "pred_date": "研判日",
                "code": "代码",
                "name": "名称",
                "verdict": "裁决",
                "base_price": "基准价",
                "t1_buyable": "T+1可买",
                "ret_t1": "T+1(%)",
                "ret_t3": "T+3(%)",
                "ret_t5": "T+5(%)",
                "rationale": "核心逻辑",
            }
        )
        st.dataframe(show_p, use_container_width=True, hide_index=True)

    # Also display latest PIT Time-Machine Blind Test summary if available!
    import json

    tm_path = REPO_ROOT / "warehouse" / "eval_pit_time_machine_latest.json"
    if tm_path.exists():
        st.divider()
        tm = json.loads(tm_path.read_text(encoding="utf-8"))
        st.subheader(f"🕰️ 最近一次 PIT 历史时间机器盲测基线（{tm.get('created_at', '')[:16]} · 模型 `{tm.get('model', '')}`）")
        sm = tm.get("summary") or {}
        tc1, tc2, tc3, tc4 = st.columns(4)
        tc1.metric("盲测样本（切面×股）", f"{sm.get('n_dates', 0)} 天 / {sm.get('n_stocks', 0)} 股")
        tc2.metric("🟢 vs ❌ T+3 区分度", f"{sm.get('spread_close_t3_pct', 0):+.2f}%")
        tc3.metric("❌ 排雷 T+3 下跌命中率", f"{sm.get('avoid_dodge_t3_pct', 0):.1f}%")
        tc4.metric("🟢 可买 T+3 均收益", f"{sm.get('bull_exec_t3_pct', 0):+.2f}%")

# --- Tab 4: Warehouse Gap-Healing & Audit ---
with tab_ops:
    st.subheader("🔄 本地主板数仓完整性自检与缺日一键补齐")
    gap = detect_missing_trade_dates(lookback_days=12, refresh_index=False)
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("官方最新交易日", gap["latest_index_date"] or "-")
    g2.metric("本地主板日线最新日", gap["latest_bars_date"] or "-")
    g3.metric("缺口日线天数", len(gap["missing_bars"]))
    g4.metric("缺口涨停池/龙虎榜", f"{len(gap['missing_pool'])} / {len(gap['missing_lhb'])}")

    if gap["missing_bars"] or gap["missing_pool"] or gap["missing_lhb"]:
        st.warning(f"检测到缺口：日线 `{gap['missing_bars']}` ｜ 涨停池 `{gap['missing_pool']}` ｜ 龙虎榜 `{gap['missing_lhb']}`")
    else:
        st.success("🟢 近 12 个交易日本地主板日线与近期涨停池/龙虎榜数据完整连续！")

    if st.button("🔄 一键联网检测并补齐缺失交易日数据", type="primary"):
        with st.spinner("正在刷新交易日历并回补缺失的主板日线、涨停池与龙虎榜..."):
            res = run_catchup_sync(lookback_days=10, refresh_index=True)
        st.success(
            f"补齐完成！最新交易日 `{res['latest_index_date']}` ｜ 补齐日线 `{res['healed_bars_rows']}` 行 ｜ "
            f"涨停池 `{res['healed_pool_days']}` 天 ｜ 龙虎榜 `{res['healed_lhb_days']}` 天。"
        )
        st.rerun()

    st.divider()
    st.subheader("⚙️ 最近定时任务运行台账（job_runs）")
    jobs_df = ops.query_df("SELECT job_name, trade_date, status, rows_written, message, finished_at FROM job_runs ORDER BY started_at DESC LIMIT 20")
    if not jobs_df.empty:
        st.dataframe(
            jobs_df.rename(
                columns={
                    "job_name": "任务名",
                    "trade_date": "交易日",
                    "status": "状态",
                    "rows_written": "写入行数",
                    "message": "摘要",
                    "finished_at": "完成时间",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("💬 飞书 AI 机器人最近对话与工具链审计")
    hist_df = ops.query_df("SELECT id, role, content, tool_context, model, created_at FROM bot_chat_history ORDER BY id DESC LIMIT 20")
    if hist_df.empty:
        st.info("暂无对话记录。")
    else:
        for _, h in hist_df.iterrows():
            icon = "👤 用户" if h["role"] == "user" else "🤖 AI 助理"
            with st.expander(f"#{int(h['id'])} [{h['created_at']}] {icon}（{h['model'] or '-'}）：{str(h['content'])[:60]}"):
                st.markdown(str(h["content"]))
                if h["tool_context"]:
                    st.caption("本轮工具调用核验数据（截断前 1500 字）：")
                    st.code(str(h["tool_context"])[:1500], language="text")
