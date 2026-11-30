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
    st.info("暂无回测审计记录，请在终端执行回测审计任务生成。")
else:
    rows = []
    parsed_map = {}
    for _, r in bt_df.iterrows():
        m = json.loads(r["metrics_json"])
        key_name = m["strategy_name"]
        if key_name in parsed_map:
            key_name = f"{key_name} ({str(r['created_at'])[:10]})"
        parsed_map[key_name] = m
        rows.append(
            {
                "准入": "✅ PASS" if m["passed_admission"] else "❌ FAIL",
                "策略名称": m["strategy_name"],
                "样本量": m["n"],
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
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    sel = st.selectbox(f"查看策略逐年明细（全部 {len(parsed_map)} 组策略）", list(parsed_map.keys()))
    if sel and parsed_map[sel].get("yearly"):
        yr_df = pd.DataFrame.from_dict(parsed_map[sel]["yearly"], orient="index")
        yr_df.index.name = "年份"
        yr_df = yr_df.rename(columns={"n": "样本量", "mean_pct": "净均值(%)", "win_pct": "胜率(%)", "med_pct": "中位(%)"})
        st.dataframe(yr_df, use_container_width=True)

st.divider()
st.subheader("📈 市场情绪周期历史分布（近 250 个交易日）")
STATE_CN = {
    "S0_MELTDOWN": "S0 退潮熔断",
    "S1_ICE_SWITCH": "S1 冰点切换",
    "S1_NORMAL": "S1 常规震荡",
    "S2_RELAY_BULL": "S2 接力主升",
    "S2_CLIMAX_OVERHEAT": "S2 连续高潮过热",
    "S3_CAPACITY_TREND": "S3 容量趋势",
}
reg = ops.query_df(
    "SELECT trade_date, state, max_board, fb_cnt, promo_2to3, zt_prem_close, nuclear_cnt, dt_cnt FROM regime_history ORDER BY trade_date DESC LIMIT 250"
)
if not reg.empty:
    reg["情绪阶段"] = reg["state"].map(lambda x: STATE_CN.get(str(x), str(x)))
    st.bar_chart(reg["情绪阶段"].value_counts())
    show_reg = reg.head(30).copy()
    show_reg["promo_2to3"] = (show_reg["promo_2to3"].fillna(0) * 100).round(1)
    show_reg = show_reg[["trade_date", "情绪阶段", "max_board", "fb_cnt", "promo_2to3", "zt_prem_close", "nuclear_cnt", "dt_cnt"]].rename(
        columns={
            "trade_date": "交易日",
            "max_board": "最高连板",
            "fb_cnt": "主板首板",
            "promo_2to3": "2进3晋级率(%)",
            "zt_prem_close": "昨涨停溢价(%)",
            "nuclear_cnt": "核按钮",
            "dt_cnt": "跌停家数",
        }
    )
    st.dataframe(show_reg, use_container_width=True, hide_index=True)
