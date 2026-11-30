from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.collectors.auction_quote import fetch_auction_batch
from src.infra.calendar import normalize_code
from src.infra.storage import DuckDBWarehouse, OpsDB
from src.strategy.exit_engine import evaluate_live_position_exit

st.title("🛡️ 持仓管理、退出纪律与 60 笔模拟盘验收台")
st.caption("短线铁律：涨停锁仓、轨一断板早盘硬退出、跌停隔夜挂单；长线底仓严格隔离，不适用短线 MA5/-7% 盲砍。")

ops = OpsDB()
wh = DuckDBWarehouse()

reg_latest = ops.query_df("SELECT trade_date, state FROM regime_history ORDER BY trade_date DESC LIMIT 1")
latest_td = str(reg_latest["trade_date"].iloc[0]) if not reg_latest.empty else datetime.now().strftime("%Y-%m-%d")
latest_regime = str(reg_latest["state"].iloc[0]) if not reg_latest.empty else ""

# --- 1. 60-Trade Short-Term Simulator Progress Dashboard ---
sim_closed = ops.query_df(
    "SELECT * FROM positions WHERE status='CLOSED' AND track != 'LONG_CORE' AND coalesce(account_type, 'SIM_SHORT') != 'LONG_CORE' ORDER BY exit_date"
)
n_sim = len(sim_closed)
st.subheader(f"🧪 60 笔短线模拟盘/实战验收进度（{n_sim} / 60 笔）")
st.progress(min(1.0, n_sim / 60.0))

k1, k2, k3, k4 = st.columns(4)
if n_sim > 0:
    pnls = sim_closed["pnl_pct"].fillna(0.0).astype(float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    win_rate = len(wins) / n_sim * 100.0
    avg_win = float(wins.mean()) if not wins.empty else 0.0
    avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
    pl_ratio = (avg_win / avg_loss) if avg_loss > 0 else 99.9
    exp_pct = float(pnls.mean())
    k1.metric("已闭环笔数", f"{n_sim} / 60")
    k2.metric("净胜率", f"{win_rate:.1f}%", f"胜{len(wins)} / 负{len(losses)}")
    k3.metric("盈亏比", f"{pl_ratio:.2f}", f"均盈+{avg_win:.1f}% / 均亏-{avg_loss:.1f}%")
    k4.metric("单笔平均收益", f"{exp_pct:+.2f}%", "正期望达标" if exp_pct > 0 else "暂未转正")

    if "entry_regime" in sim_closed.columns:
        grp = (
            sim_closed.assign(周期=sim_closed["entry_regime"].fillna("未知").replace("", "未知"))
            .groupby("周期")["pnl_pct"]
            .agg(笔数="count", 胜率=lambda s: round((s > 0).mean() * 100, 1), 均收益=lambda s: round(s.mean(), 2))
            .reset_index()
        )
        with st.expander("📊 按 S0–S3 情绪周期拆分的短线胜率归因"):
            st.dataframe(grp, use_container_width=True, hide_index=True)
else:
    k1.metric("已闭环笔数", "0 / 60")
    k2.metric("净胜率", "待开启")
    k3.metric("盈亏比", "待开启")
    k4.metric("单笔平均收益", "待开启")

st.divider()

# --- 2. Smart New Position Form (with Action Card 1-click prefill!) ---
today_sigs = ops.query_df(
    "SELECT code, name, track, price_raw, pos_cap FROM daily_signals WHERE trade_date = ? AND neg_flag = 0 ORDER BY capital_score DESC",
    (latest_td,),
)
with st.expander("➕ 登记新开仓（支持短线模拟盘 / 短线实盘 / 长线底仓）"):
    prefill_code, prefill_name, prefill_px, prefill_cap = "", "", 10.0, 0.10
    if not today_sigs.empty:
        opts = ["（手动输入）"] + [f"{r['code']} {r['name']}（昨收 {r['price_raw']}元）" for _, r in today_sigs.iterrows()]
        pick = st.selectbox("快捷填入今日作战卡候选", opts)
        if pick != "（手动输入）":
            idx = opts.index(pick) - 1
            sr = today_sigs.iloc[idx]
            prefill_code = str(sr["code"])
            prefill_name = str(sr["name"])
            prefill_px = float(sr["price_raw"] or 10.0)
            prefill_cap = float(sr["pos_cap"] or 0.10)

    with st.form("add_pos"):
        c1, c2, c3, c4 = st.columns(4)
        code = c1.text_input("股票代码 (6位主板)", value=prefill_code)
        name = c2.text_input("股票名称", value=prefill_name)
        acc_label = c3.selectbox(
            "账户分类",
            ["🧪 短线模拟盘 (SIM_SHORT)", "💰 短线实盘 (LIVE_SHORT)", "🏛️ 长线底仓 (LONG_CORE)"],
        )
        track_label = c4.selectbox(
            "退出纪律轨道",
            [
                "轨一短线模拟 (TRACK1_SIM)",
                "轨一短线实盘 (TRACK1_RELAY)",
                "轨二容量趋势 (TRACK2_CAPACITY)",
                "轨三冰点反转 (TRACK3_REVERSAL)",
                "长线底仓 (LONG_CORE)",
            ],
        )
        b1, b2, b3, b4 = st.columns(4)
        entry_px = b1.number_input("买入均价(元)", min_value=0.01, value=prefill_px, step=0.01)
        shares = b2.number_input("买入股数(整百股)", min_value=0, value=100, step=100)
        pos_pct = b3.number_input("仓位占比(0.10=10%)", min_value=0.01, max_value=1.00, value=min(1.00, prefill_cap), step=0.02)
        entry_date = b4.text_input("建仓交易日", value=latest_td)

        if st.form_submit_button("确认登记开仓", type="primary"):
            if code.strip():
                acc_val = acc_label.split("(")[1].rstrip(")")
                tr_val = track_label.split("(")[1].rstrip(")")
                if acc_val == "LONG_CORE":
                    tr_val = "LONG_CORE"
                ops.execute(
                    """
                    INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, status, updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,'OPEN',?)
                    """,
                    (
                        normalize_code(code),
                        name.strip(),
                        tr_val,
                        acc_val,
                        latest_regime,
                        entry_date.strip(),
                        float(entry_px),
                        int(shares),
                        float(pos_pct),
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ),
                )
                st.success(f"已入库 `{normalize_code(code)} {name.strip()}`（{acc_val} / {tr_val}）！")
                st.rerun()

# --- 3. Open Positions Split by Account Bucket (with Live Quotes) ---
open_pos = ops.query_df("SELECT * FROM positions WHERE status = 'OPEN' ORDER BY entry_date DESC")
live_qmap: dict[str, dict] = {}
if not open_pos.empty:
    try:
        qdf = fetch_auction_batch(open_pos["code"].astype(str).unique().tolist())
        if not qdf.empty:
            live_qmap = qdf.set_index("code").to_dict("index")
    except Exception:
        pass


def _render_open_bucket(df_sub: pd.DataFrame, empty_msg: str) -> None:
    if df_sub.empty:
        st.info(empty_msg)
        return
    for _, p in df_sub.iterrows():
        c = str(p["code"])
        latest_bar = {"close_raw": float(p["entry_price"]), "is_limit_up": 0, "is_limit_down": 0}
        ma5 = None
        if wh.has_table("daily_bars"):
            b = wh.query("SELECT close_raw, adj_factor, is_limit_up, is_limit_down FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 5", [c])
            if not b.empty:
                latest_bar = b.iloc[0].to_dict()
                if len(b) >= 5:
                    cur_af = float(b["adj_factor"].iloc[0]) or 1.0
                    ma5 = float((b["close_raw"] * b["adj_factor"]).mean() / cur_af)
        # Overlay live quote price if available
        if c in live_qmap and float(live_qmap[c].get("last_px") or 0) > 0:
            latest_bar["close_raw"] = float(live_qmap[c]["last_px"])

        adv = evaluate_live_position_exit(p.to_dict(), latest_bar, ma5=ma5)
        cur_px = float(latest_bar["close_raw"])
        pnl_now = (cur_px / float(p["entry_price"]) - 1.0) * 100.0 if float(p["entry_price"]) > 0 else 0.0
        sh = int(p.get("shares") or 0)
        sh_str = f" ｜ `{sh}` 股" if sh > 0 else ""

        with st.container(border=True):
            col1, col2, col3 = st.columns([2.2, 3, 1.4])
            col1.markdown(
                f"**`{c}` {p['name']}**（{p['track']}）\n\n"
                f"建仓 `{p['entry_date']}` @ `{p['entry_price']:.2f}` → 现价 **`{cur_px:.2f}`**（**`{pnl_now:+.2f}%`**）\n\n"
                f"仓位 `{float(p['pos_pct'])*100:.0f}%`{sh_str} ｜ 建仓周期 `{p.get('entry_regime') or '-'}`"
            )
            col2.markdown(f"**退出纪律指令**：`{adv.action}`（紧急度：`{adv.urgency}`）\n\n{adv.reason}")
            with col3:
                exit_px = st.number_input("平仓价", min_value=0.01, value=cur_px, step=0.01, key=f"ex_{p['pos_id']}")
                rev_note = st.text_input("平仓复盘备注", value="", placeholder="如：破均线止损/涨停次日兑现", key=f"rn_{p['pos_id']}")
                if st.button("标记已平仓", key=f"btn_{p['pos_id']}", use_container_width=True):
                    pnl = (exit_px / float(p["entry_price"]) - 1.0) * 100.0
                    ops.execute(
                        "UPDATE positions SET status='CLOSED', exit_date=?, exit_price=?, exit_reason=?, review_note=?, pnl_pct=?, updated_at=? WHERE pos_id=?",
                        (
                            latest_td,
                            float(exit_px),
                            rev_note.strip() or adv.action,
                            rev_note.strip(),
                            round(pnl, 2),
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            int(p["pos_id"]),
                        ),
                    )
                    st.rerun()


t1, t2, t3 = st.tabs([
    f"🧪 短线模拟盘 ({len(open_pos[open_pos['account_type'] == 'SIM_SHORT']) if not open_pos.empty else 0})",
    f"💰 短线实盘 ({len(open_pos[open_pos['account_type'] == 'LIVE_SHORT']) if not open_pos.empty else 0})",
    f"🏛️ 长线底仓 ({len(open_pos[open_pos['account_type'] == 'LONG_CORE']) if not open_pos.empty else 0})",
])
with t1:
    _render_open_bucket(open_pos[open_pos["account_type"] == "SIM_SHORT"] if not open_pos.empty else pd.DataFrame(), "当前无短线模拟盘持仓。")
with t2:
    _render_open_bucket(open_pos[open_pos["account_type"] == "LIVE_SHORT"] if not open_pos.empty else pd.DataFrame(), "当前无短线实盘持仓。")
with t3:
    _render_open_bucket(open_pos[open_pos["account_type"] == "LONG_CORE"] if not open_pos.empty else pd.DataFrame(), "当前无长线底仓持仓。")

# --- 3.5 Intraday Price Alerts & Proactive Feishu Monitoring Console ---
st.divider()
st.subheader("🔔 盘中自动盯盘价格提醒（09:25–11:32 & 13:00–14:58 每 2 分钟自动扫描并推飞书）")
al_c1, al_c2 = st.columns([3.5, 1.2])
with al_c2:
    if st.button("📨 立即推送持仓操作简报到飞书", use_container_width=True):
        from src.bot.live_guardian import send_holdings_brief_card

        ok = send_holdings_brief_card("MANUAL", ops=ops)
        if ok:
            st.success("已推送最新持仓操作简报到飞书！")
        else:
            st.warning("当前无 OPEN 持仓或未配置飞书 Webhook。")

active_alerts = ops.list_price_alerts(active_only=True)
with al_c1:
    if active_alerts.empty:
        st.info("当前无激活的价格提醒。可在下方或飞书群里直接说“给中兴通讯设 26.67 止损和 28.60 止盈提醒”添加。")
    else:
        for _, al in active_alerts.iterrows():
            sym = "≥" if str(al["direction"]).upper() == "GTE" else "≤"
            a1, a2, a3 = st.columns([3.2, 1.5, 0.8])
            a1.markdown(
                f"**`#{int(al['alert_id'])}` `{al['code']}` {al['name']}** — **{sym} `{float(al['trigger_px']):.2f} 元`**（`{al['alert_type']}`）｜ {al['action_text']}"
            )
            a2.caption(f"创建于 {al['created_at']}")
            if a3.button("删除", key=f"del_al_{al['alert_id']}", use_container_width=True):
                ops.delete_price_alert(int(al["alert_id"]))
                st.rerun()

with st.expander("➕ 新增盘中自动价格提醒"):
    with st.form("add_price_alert_form"):
        fa1, fa2, fa3, fa4 = st.columns(4)
        al_code = fa1.text_input("股票代码", value=str(open_pos["code"].iloc[0]) if not open_pos.empty else "")
        al_name = fa2.text_input("名称", value=str(open_pos["name"].iloc[0]) if not open_pos.empty else "")
        al_dir = fa3.selectbox("触发条件", ["LTE (跌破/<=)", "GTE (突破/>=)"])
        al_px_default = float(open_pos["entry_price"].iloc[0]) if not open_pos.empty else 10.0
        al_px = fa4.number_input("触发价(元)", min_value=0.01, value=al_px_default, step=0.01)
        fb1, fb2 = st.columns([1.2, 3.0])
        al_type = fb1.selectbox("类型", ["STOP_LOSS", "TAKE_PROFIT", "REDUCE", "BUY_DIP", "BREAKOUT"])
        al_act = fb2.text_input("触价操作指令", placeholder="如：跌破26.67减200股 / 突破28.60第一档止盈减100股")
        if st.form_submit_button("启用自动提醒", type="primary"):
            if al_code.strip():
                ops.add_price_alert(
                    code=normalize_code(al_code),
                    trigger_px=float(al_px),
                    direction="GTE" if al_dir.startswith("GTE") else "LTE",
                    alert_type=al_type,
                    action_text=al_act.strip() or "按既定纪律执行",
                    name=al_name.strip(),
                )
                st.success("已启用盘中自动提醒！")
                st.rerun()

# --- 4. Closed Trades Ledger ---
closed_all = ops.query_df(
    "SELECT account_type, code, name, track, entry_regime, entry_date, entry_price, shares, exit_date, exit_price, pnl_pct, exit_reason, review_note FROM positions WHERE status='CLOSED' ORDER BY exit_date DESC, pos_id DESC LIMIT 60"
)
if not closed_all.empty:
    st.divider()
    st.subheader("📜 已平仓交割与复盘记录（近 60 笔）")
    rename_c = {
        "account_type": "账户",
        "code": "代码",
        "name": "名称",
        "track": "轨道",
        "entry_regime": "建仓周期",
        "entry_date": "建仓日",
        "entry_price": "成本价",
        "shares": "股数",
        "exit_date": "平仓日",
        "exit_price": "平仓价",
        "pnl_pct": "盈亏(%)",
        "exit_reason": "退出原因",
        "review_note": "复盘备注",
    }
    st.dataframe(closed_all.rename(columns=rename_c), use_container_width=True, hide_index=True)
