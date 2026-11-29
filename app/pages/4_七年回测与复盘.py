from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infra.storage import OpsDB

st.title("📊 7 年路径依赖回测与统计准入审计")
st.caption("硬门禁：T+1 可执行买入价 + 一字跌停卖不出顺延 + 双边 0.8% 滑点与印花税 + 2,000 次 Bootstrap 95% CI > 0 + 剔 Top-2 & 最佳单月仍 > 0 + IS/OOS 一致。")

ops = OpsDB()
bt_df = ops.query_df("SELECT * FROM backtest_reports ORDER BY created_at DESC")
if bt_df.empty:
    st.info("暂无回测审计记录，请运行 `python -m src.jobs.run_backtest_audit`。")
else:
    rows = []
    parsed_map = {}
    for _, r in bt_df.iterrows():
        m = json.loads(r["metrics_json"])
        parsed_map[m["strategy_name"]] = m
        rows.append(
            {
                "准入": "✅ PASS" if m["passed_admission"] else "❌ FAIL",
                "策略名称": m["strategy_name"],
                "样本量 n": m["n"],
                "净均值(%)": m.get("mean_pct"),
                "95%CI下界(%)": m.get("ci_low_pct"),
                "p值": m.get("p_value"),
                "中位(%)": m.get("med_pct"),
                "胜率(%)": m.get("win_rate_pct"),
                "盈亏比": m.get("pl_ratio"),
                "IS均(%)": m.get("is_mean_pct"),
                "OOS均(%)": m.get("oos_mean_pct"),
                "剔Top2(%)": m.get("mean_no_top2_pct"),
                "剔最佳月(%)": m.get("mean_no_best_month_pct"),
                "跌停锁死笔": m.get("yizi_down_locked_trades"),
                "否决原因": "; ".join(m.get("fail_reasons", [])),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    sel = st.selectbox("查看逐年明细", list(parsed_map.keys()))
    if sel and parsed_map[sel].get("yearly"):
        yr_df = pd.DataFrame.from_dict(parsed_map[sel]["yearly"], orient="index")
        yr_df.index.name = "年份"
        st.dataframe(yr_df, use_container_width=True)

st.divider()
st.subheader("📈 市场情绪周期历史分布（S0–S3）")
reg = ops.query_df("SELECT trade_date, state, max_board, fb_cnt, promo_2to3, zt_prem_close, nuclear_cnt, dt_cnt FROM regime_history ORDER BY trade_date DESC LIMIT 250")
if not reg.empty:
    st.bar_chart(reg["state"].value_counts())
    st.dataframe(reg.head(30), use_container_width=True)
