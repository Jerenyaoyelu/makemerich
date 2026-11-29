from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infra.storage import OpsDB

st.title("🎯 今日作战卡（反复杂 3-2-1 纪律）")
ops = OpsDB()

# P0 Guardrail: Global banner when 0 strategies have passed 7-year Bootstrap admission
bt_pass = ops.query_df("SELECT COUNT(*) AS n_pass, (SELECT COUNT(*) FROM backtest_reports) AS n_tot FROM backtest_reports WHERE passed_admission = 1")
if not bt_pass.empty and int(bt_pass["n_pass"].iloc[0]) == 0:
    st.error(
        f"🚨 **研究 / 模拟盘观察模式**：当前回测库中 `{int(bt_pass['n_pass'].iloc[0])} / {int(bt_pass['n_tot'].iloc[0])}` 组机械买点通过 7 年统计准入门禁。"
        "**严禁按本页信号或 09:25 GO 标签机械实盘重仓跟单！** 仅作为容器缩小器 + 排雷雷达 + 09:30–10:30 人工盘口辅助。"
    )

# 1. Top 30%: Big Traffic-Light Market Regime Banner
reg_df = ops.query_df("SELECT * FROM regime_history ORDER BY trade_date DESC LIMIT 1")
if reg_df.empty:
    st.warning("尚未生成情绪周期记录，请先在终端运行 `python -m src.jobs.job_post_close`。")
    st.stop()

reg = reg_df.iloc[0]
state = str(reg["state"])
td = str(reg["trade_date"])

STATE_META = {
    "S0_MELTDOWN": ("error", "🔴 S0 退潮熔断期 — 轨一强制锁死 0% 禁开新仓！管住手只处理止损"),
    "S1_ICE_SWITCH": ("warning", "🟡 S1 冰点试错 / 周期切换期 — 轻仓试错 Top 3 潜龙（轨一≤25% / 轨二≤20%）"),
    "S1_NORMAL": ("info", "⚪ S1 常态震荡期 — 严选龙头与容量中军（轨一≤20% / 轨二≤25%）"),
    "S2_RELAY_BULL": ("success", "🟢 S2 连板情绪主升期 — 轨一主攻窗口（轨一≤45% / 轨二≤30%）"),
    "S3_CAPACITY_TREND": ("info", "🔵 S3 放量容量趋势期 — 切轨二主线容量中军（轨一≤10% / 轨二≤55%）"),
}
box_type, banner = STATE_META.get(state, ("info", state))
getattr(st, box_type)(f"**[{td}] {banner}**\n\n依据：{reg['reason']}")

if int(reg.get("cooldown_active", 0)) == 1:
    st.error("🧊 **策略自熔断冷却锁已激活**：近 10 笔胜率 < 25% 或连续 3 笔亏损 <= -5%，轨一仓位乘数已强制压缩至 0.3×！")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("最高连板", f"{int(reg['max_board'])} 板")
c2.metric("主板首板数", f"{int(reg['fb_cnt'])} 家")
c3.metric("3日2进3晋级率", f"{float(reg['promo_2to3'])*100:.1f}%")
c4.metric("昨涨停今日溢价", f"{float(reg['zt_prem_close']):+.2f}%")
c5.metric("核按钮 / 跌停", f"{int(reg['nuclear_cnt'])} / {int(reg['dt_cnt'])}")

st.divider()

# 2. Hard-locked <= 3 Action Card (hidden if S0 Meltdown!)
sigs = ops.query_df("SELECT * FROM daily_signals WHERE trade_date = ? ORDER BY capital_score DESC", (td,))
if state == "S0_MELTDOWN":
    st.error("🔒 **S0 退潮熔断锁死**：系统已自动折叠轨一候选池，防止手痒接飞刀。")
    t2_only = sigs[(sigs["track"] == "TRACK2_CAPACITY") & (sigs["neg_flag"] == 0)]
    if t2_only.empty:
        st.info("今日无轨二防御标的，空仓休息就是盈利。")
    else:
        st.dataframe(t2_only[["code", "name", "track", "main_theme", "reg_status", "boards_left", "open_min_px", "open_max_px", "pos_cap", "action_note"]], use_container_width=True)
else:
    valid = sigs[sigs["neg_flag"] == 0]
    vetoed = sigs[sigs["neg_flag"] == 1]
    st.subheader(f"📋 明日作战候选池（硬截断 ≤ 3 只 | 当前 {len(valid)} 只）")
    if valid.empty:
        st.info("今日无通过全部硬门禁（异动红灯/负面公告/后排杂毛/高封单陷阱）的标的，宁缺毋滥。")
    else:
        for _, r in valid.iterrows():
            reg_icon = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}.get(str(r["reg_status"]), "⚪")
            with st.container(border=True):
                h1, h2, h3 = st.columns([2, 2, 1])
                h1.markdown(f"### `{r['code']}` {r['name']} — **{r['track']} · {r['role']}**")
                h2.markdown(f"**主题材**：{r['theme_tier']} ｜ **身位**：{r['stage']} ｜ **潜龙分**：`{r['capital_score']:.2f}`")
                h3.markdown(f"**单票上限**：`{float(r['pos_cap'])*100:.1f}%`")

                m1, m2, m3 = st.columns(3)
                m1.markdown(f"**异动余量**：{reg_icon} 剩 `{float(r['boards_left']):.1f}` 板 ｜ **催化**：`{r['catalyst_tag']}`")
                m2.markdown(
                    f"**明日 09:25 绝对价格剧本**：`{float(r['open_min_px']):.2f} ~ {float(r['open_max_px']):.2f} 元` "
                    f"（竞价额 `{float(r['auc_amt_min_yi']):.2f} ~ {float(r['auc_amt_max_yi']):.2f} 亿`）"
                )
                m3.markdown(f"**真实自由盘**：`{float(r['pit_free_yi']):.1f} 亿` ｜ 昨收 `{float(r['price_raw']):.2f} 元`")
                st.caption(f"📌 执行纪律：{r['action_note']}")

    if not vetoed.empty:
        with st.expander(f"🚨 晚间负面公告一票否决（{len(vetoed)} 只，明日禁买）"):
            from src.infra.storage import DuckDBWarehouse

            wh = DuckDBWarehouse()
            veto_rows = []
            for _, vr in vetoed.iterrows():
                reason = "触发负面公告一票否决（严禁买入）"
                if wh.has_table("announcements"):
                    na = wh.query(
                        "SELECT publish_ts, title FROM announcements WHERE code = ? AND is_neg_veto = 1 ORDER BY publish_ts DESC LIMIT 2",
                        [str(vr["code"])],
                    )
                    if not na.empty:
                        reason = "；".join(f"[{str(x['publish_ts'])[:10]}] {x['title']}" for _, x in na.iterrows())
                veto_rows.append(
                    {
                        "代码": vr["code"],
                        "名称": vr["name"],
                        "轨道": "轨一接力" if vr["track"] == "TRACK1_RELAY" else "轨二容量",
                        "否决原因（负面公告原文）": reason,
                    }
                )
            st.dataframe(pd.DataFrame(veto_rows), use_container_width=True, hide_index=True)
