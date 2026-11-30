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

# P0 Guardrail: Global banner strictly for Track 1/2 relay strategies (never masked by Track 3 rev_* passes!)
bt_pass = ops.query_df(
    "SELECT COUNT(*) AS n_pass, (SELECT COUNT(*) FROM backtest_reports WHERE report_id NOT LIKE 'rev_%') AS n_tot "
    "FROM backtest_reports WHERE passed_admission = 1 AND report_id NOT LIKE 'rev_%'"
)
if not bt_pass.empty and int(bt_pass["n_pass"].iloc[0]) == 0:
    st.error(
        f"🚨 **轨一/轨二研究观察模式**：当前连板/接力回测库中 `{int(bt_pass['n_pass'].iloc[0])} / {int(bt_pass['n_tot'].iloc[0])}` 组机械买点通过 7 年统计准入门禁。"
        "**严禁按轨一/轨二作战卡或 09:25 GO 标签机械实盘重仓跟单！** 仅作为容器缩小器 + 排雷雷达 + 09:30–10:30 人工盘口辅助（轨三冰点错杀反转 H6+PIT 已单独通过 8 年 2.5 万组合验证）。"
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
    "S2_CLIMAX_OVERHEAT": ("warning", "🟠 S2 极端高潮过热期 — 谨防次日强分歧！已自动封禁普通首板并压降仓位（轨一≤15% / 轨二≤20%）"),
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

st.divider()

# 3. Track 3: Imminent Reversal Swing Candidates (底部/回踩反转波段 — 收割一波)
rev_df = ops.query_df(
    "SELECT * FROM reversal_signals WHERE trade_date = ? AND neg_flag = 0 ORDER BY score DESC",
    (td,),
)
st.subheader(f"📈 轨三 · 冰点低机构活跃股错杀反转（8年2.5万实盘组合验证通过 H6+PIT | 当前 {len(rev_df)} 只）")
st.caption("2019–2026 实盘组合验证（含5元最低佣金+整百股）：仅在大盘恐慌冰点（涨占比≤18%或3日中位≤-3.5%）买入「60日涨幅≥0 + 5日急跌≤-10% + RSI6≤18 + PIT机构<1% + 股价≤25元」，8/8年正收益（2.5万→5.39万，年化+10.7%，回撤-18.0%，单票25%满5日收割）。非冰点日按纪律 0 候选。")
if rev_df.empty:
    st.info("今日非大盘恐慌冰点（或无符合错杀条件的主板标的），轨三保持 0 候选，耐心等待真正冰点出手。")
else:
    for _, rr in rev_df.iterrows():
        with st.container(border=True):
            r1, r2, r3 = st.columns([2.2, 2.4, 1.0])
            r1.markdown(f"### `{rr['code']}` {rr['name']} — **{rr['industry']}**")
            r2.markdown(f"**反转形态**：`{rr['pattern_tag']}` ｜ **综合评分**：`{float(rr['score']):.1f}` ｜ **盈亏比**：`{float(rr['rr_ratio']):.2f}`")
            r3.markdown(f"**单票上限**：`{float(rr['pos_cap'])*100:.0f}%`")

            d1, d2, d3 = st.columns(3)
            d1.markdown(
                f"**收盘**：`{float(rr['close_raw']):.2f} 元`（`{float(rr['pct']):+.2f}%`）｜ **60日回撤**：`{float(rr['drawdown_60d']):.1f}%`"
            )
            d2.markdown(
                f"**低吸区**：`{float(rr['entry_min_px']):.2f} ~ {float(rr['entry_max_px']):.2f} 元` ｜ **止损**：`{float(rr['stop_loss_px']):.2f}` ｜ **目标**：`{float(rr['target_px']):.2f}`"
            )
            d3.markdown(
                f"**量比**：`{float(rr['vol_ratio']):.2f}x` ｜ **RSI14**：`{float(rr['rsi14']):.1f}` ｜ **近3日主力**：`{float(rr.get('main_net_3d_yi') or 0.0):+.2f} 亿`"
            )
            st.caption(f"📌 波段纪律：{rr['action_note']}")
