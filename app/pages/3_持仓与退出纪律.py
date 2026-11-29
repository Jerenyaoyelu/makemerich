from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infra.calendar import normalize_code
from src.infra.storage import DuckDBWarehouse, OpsDB
from src.strategy.exit_engine import evaluate_live_position_exit

st.title("🛡️ 持仓与妖股专用退出纪律")
st.caption("核心铁律：涨停无条件锁仓（严禁+8%/+12%卖飞右尾）；轨一断板次日早盘硬退出；跌停封死20:00挂隔夜跌停单；轨一单票上限12%。")

ops = OpsDB()
wh = DuckDBWarehouse()

with st.expander("➕ 登记新开仓（真实/模拟闭环）"):
    with st.form("add_pos"):
        c1, c2, c3, c4, c5 = st.columns(5)
        code = c1.text_input("股票代码 (6位)", value="")
        name = c2.text_input("股票名称", value="")
        track = c3.selectbox("所属轨道", ["TRACK1_RELAY", "TRACK2_CAPACITY"])
        entry_px = c4.number_input("买入均价", min_value=0.01, value=10.0, step=0.01)
        pos_pct = c5.number_input("仓位占比(0.10=10%)", min_value=0.01, max_value=0.30, value=0.10, step=0.02)
        entry_date = st.text_input("建仓日期 (YYYY-MM-DD)", value=datetime.now().strftime("%Y-%m-%d"))
        if st.form_submit_button("确认入库"):
            if code.strip():
                ops.execute(
                    "INSERT INTO positions (code, name, track, entry_date, entry_price, pos_pct, status, updated_at) VALUES (?,?,?,?,?,?,'OPEN',?)",
                    (normalize_code(code), name.strip(), track, entry_date.strip(), float(entry_px), float(pos_pct), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                )
                st.success("已入库！")
                st.rerun()

open_pos = ops.query_df("SELECT * FROM positions WHERE status = 'OPEN' ORDER BY entry_date DESC")
st.subheader(f"当前持仓（{len(open_pos)} 只）")
if open_pos.empty:
    st.info("当前空仓。")
else:
    for _, p in open_pos.iterrows():
        latest_bar = {"close_raw": float(p["entry_price"]), "is_limit_up": 0, "is_limit_down": 0}
        ma5 = None
        if wh.has_table("daily_bars"):
            b = wh.query("SELECT close_raw, adj_factor, is_limit_up, is_limit_down FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 5", [p["code"]])
            if not b.empty:
                latest_bar = b.iloc[0].to_dict()
                if len(b) >= 5:
                    cur_af = float(b["adj_factor"].iloc[0]) or 1.0
                    ma5 = float((b["close_raw"] * b["adj_factor"]).mean() / cur_af)
        adv = evaluate_live_position_exit(p.to_dict(), latest_bar, ma5=ma5)
        with st.container(border=True):
            col1, col2, col3 = st.columns([2, 3, 1])
            col1.markdown(f"**`{p['code']}` {p['name']}** ({p['track']}) | 建仓 `{p['entry_date']}` @ `{p['entry_price']}` | 仓位 `{float(p['pos_pct'])*100:.0f}%`")
            col2.markdown(f"**退出指令**：`{adv.action}`（紧急度：{adv.urgency}）\n\n{adv.reason}")
            with col3:
                exit_px = st.number_input("平仓价", min_value=0.01, value=float(latest_bar["close_raw"]), key=f"ex_{p['pos_id']}")
                if st.button("标记已平仓", key=f"btn_{p['pos_id']}"):
                    pnl = (exit_px / float(p["entry_price"]) - 1.0) * 100.0
                    ops.execute(
                        "UPDATE positions SET status='CLOSED', exit_date=?, exit_price=?, exit_reason=?, pnl_pct=?, updated_at=? WHERE pos_id=?",
                        (datetime.now().strftime("%Y-%m-%d"), float(exit_px), adv.action, round(pnl, 2), datetime.now().strftime("%Y-%m-%d %H:%M:%S"), int(p["pos_id"])),
                    )
                    st.rerun()

closed_pos = ops.query_df("SELECT code, name, track, entry_date, entry_price, exit_date, exit_price, pnl_pct, exit_reason FROM positions WHERE status='CLOSED' ORDER BY exit_date DESC LIMIT 50")
if not closed_pos.empty:
    st.subheader("已平仓交易记录（驱动自熔断冷却锁）")
    st.dataframe(closed_pos, use_container_width=True)
