from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infra.storage import OpsDB
from src.jobs.job_auction_0925 import run_auction_0925
from src.jobs.job_pre_market import run_pre_market

st.title("⚡ 09:25 极速竞价确认台（零脑力 GO / PASS）")
st.caption("每个交易日 09:25:15 后台自动定盘并推送飞书卡片；也可在此随时手动预览竞价快照，10:30 后未触发买点强制关闸。")

ops = OpsDB()
bt_pass = ops.query_df("SELECT COUNT(*) AS n_pass FROM backtest_reports WHERE passed_admission = 1")
if not bt_pass.empty and int(bt_pass["n_pass"].iloc[0]) == 0:
    st.warning("⚠️ **模拟盘观察模式**：目前尚无机械开盘买点通过 7 年准入门禁，`✅ GO` 仅代表通过早盘竞价静态过滤，仍须结合 09:30–10:30 分时承接人工二次确认。")

btn_col1, btn_col2 = st.columns([2, 3])
with btn_col2:
    push_feishu = st.checkbox("同时推送飞书群卡片（默认关闭，仅网页预览防误发）", value=False)
with btn_col1:
    if st.button("⚡ 手动拉取最新竞价快照", type="primary", use_container_width=True):
        today_str = datetime.now().strftime("%Y-%m-%d")
        with st.spinner("正在冻结白名单并调用腾讯/新浪三级极速接口定盘..."):
            try:
                wl_res = run_pre_market(next_trade_date=today_str)
                auc_res = run_auction_0925(trade_date=today_str, push_feishu=push_feishu)
                st.success(
                    f"刷新完成（耗时 {auc_res.get('elapsed', 0):.2f}s）：监控 {wl_res.get('watchlist', 0)} 票 ｜ "
                    f"✅ GO={auc_res.get('go', 0)} ｜ ❌ PASS={auc_res.get('pass', 0)}"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"手动拉取竞价失败：{exc}")

dates_df = ops.query_df("SELECT DISTINCT trade_date FROM auction_decisions ORDER BY trade_date DESC LIMIT 20")
if dates_df.empty:
    st.info("暂无历史 09:25 竞价定盘记录（待下个交易日 09:25 自动生成，或勾选上方预览按钮手动体验）。")
    st.stop()

sel_date = st.selectbox("选择回看交易日", dates_df["trade_date"].tolist())
dec = ops.query_df("SELECT * FROM auction_decisions WHERE trade_date = ? ORDER BY decision ASC, open_pct DESC", (sel_date,))

TRACK_CN = {"TRACK1_RELAY": "轨一接力", "TRACK2_CAPACITY": "轨二容量", "PEER_MONITOR": "主线龙头监测"}
dec["轨道"] = dec["track"].map(lambda x: TRACK_CN.get(str(x), str(x)))

go_df = dec[dec["decision"] == "GO"]
pass_df = dec[dec["decision"] != "GO"]

c1, c2 = st.columns(2)
c1.metric("✅ 通过 GO（进入 09:30–10:30 观察）", len(go_df))
c2.metric("❌ 否决 PASS（直接放弃）", len(pass_df))

rename_map = {
    "code": "代码",
    "name": "名称",
    "pre_close": "昨收",
    "open_px": "开盘价",
    "open_pct": "高开(%)",
    "auc_amt_yi": "竞价额(亿)",
    "auc_ratio": "占昨额比",
    "reason": "裁决依据",
    "checked_at": "定盘时间",
}
cols_show = ["code", "name", "轨道", "pre_close", "open_px", "open_pct", "auc_amt_yi", "auc_ratio", "reason", "checked_at"]

if not go_df.empty:
    st.subheader("✅ GO 清单（仅限 09:30–10:30 按分时承接执行，单日新开仓 ≤ 1–2 只）")
    st.dataframe(go_df[cols_show].rename(columns=rename_map), use_container_width=True, hide_index=True)

if not pass_df.empty:
    st.subheader("❌ PASS 清单（竞价不及预期 / 一致性过热 / 爆量抢跑 / 龙头核按钮）")
    st.dataframe(pass_df[cols_show].rename(columns=rename_map), use_container_width=True, hide_index=True)
