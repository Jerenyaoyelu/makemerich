from __future__ import annotations

from datetime import datetime
import json
import math
import threading
import time
from typing import Any

import pandas as pd

from src.collectors.auction_quote import fetch_auction_batch
from src.infra.config import load_settings
from src.infra.http_client import build_session
from src.infra.logger import get_logger
from src.infra.notifier import send_feishu_card
from src.infra.storage import DuckDBWarehouse, OpsDB
from src.strategy.exit_engine import evaluate_live_position_exit

log = get_logger("bot.live_guardian")

# Shared execution lock imported by feishu_ai_bot.py to prevent concurrent post_close/pre_market races!
JOB_EXEC_LOCK = threading.Lock()

_GUARDIAN_STARTED = False
_SCHEDULER_STARTED = False
_CRISIS_STARTED = False
_GUARDIAN_LOCK = threading.Lock()
_SENT_ALERTS: set[tuple[str, str, str]] = set()
_RAN_SLOTS: set[tuple[str, str]] = set()
_SLOT_FAIL_COUNTS: dict[tuple[str, str], int] = {}
_SLOT_LAST_FAIL_TS: dict[tuple[str, str], float] = {}
_SLOT_LOCK_LOG_TS: dict[tuple[str, str], float] = {}
_TRADING_DAY_CACHE: tuple[str, float, bool] = ("", 0.0, False)

# Empirical A-share U-shaped intraday cumulative turnover profile (elapsed trading minutes -> cumulative fraction)
# 0 min = call auction (~1.5% of daily turnover); 5 min = ~9%; 15 min = ~17%; ...
_ASHARE_VOL_CURVE: list[tuple[float, float]] = [
    (0.0, 0.015),
    (5.0, 0.09),
    (15.0, 0.17),
    (30.0, 0.27),
    (60.0, 0.42),
    (90.0, 0.51),
    (120.0, 0.57),
    (150.0, 0.67),
    (180.0, 0.77),
    (210.0, 0.87),
    (240.0, 1.00),
]


def is_today_a_share_trading_day(now: datetime | None = None) -> bool:
    """Verify via live Tencent sh000001 timestamp whether today is an actual A-share trading day.
    Eliminates false alerts on Chinese weekday public holidays (Spring Festival / National Day / May Day)!
    """
    global _TRADING_DAY_CACHE
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    # Live sh000001 only reports TODAY's date; for historical/replay dates (e.g. unit tests),
    # fall back to weekday check instead of falsely flagging past trading days as holidays.
    if now.date() != datetime.now().date():
        return True
    today_ymd = now.strftime("%Y%m%d")
    hhmm = now.strftime("%H:%M")
    if hhmm < "09:16":
        return True
    c_ymd, c_ts, c_open = _TRADING_DAY_CACHE
    now_ts = time.time()
    if c_ymd == today_ymd and (c_open or (now_ts - c_ts) < 180.0):
        return c_open
    try:
        with build_session() as s:
            r = s.get("https://qt.gtimg.cn/q=sh000001", timeout=4)
            r.encoding = "gbk"
            body = r.text.split('="', 1)[1].rstrip('";\r\n')
            parts = body.split("~")
            q_date = str(parts[30])[:8] if len(parts) > 30 else ""
            is_open = q_date == today_ymd
            _TRADING_DAY_CACHE = (today_ymd, now_ts, is_open)
            return is_open
    except Exception as exc:
        log.warning("Trading-day probe failed (%s); conservatively skipping tick", exc)
        return False


def _slot_already_done(ops: OpsDB, today: str, slot_key: str) -> bool:
    if (today, slot_key) in _RAN_SLOTS:
        return True
    val = ops.get_setting(f"sched_slot:{today}:{slot_key}", "")
    if val:
        _RAN_SLOTS.add((today, slot_key))
        return True
    return False


def _mark_slot_done(ops: OpsDB, today: str, slot_key: str) -> None:
    _RAN_SLOTS.add((today, slot_key))
    try:
        ops.set_setting(f"sched_slot:{today}:{slot_key}", datetime.now().strftime("%H:%M:%S"))
    except Exception:
        pass


def _in_guardian_window(now: datetime | None = None) -> tuple[bool, int]:
    """Full A-share trading hours with fast 30s polling during 09:25-10:00 & 14:35-14:58 golden windows."""
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False, 300
    hhmm = now.strftime("%H:%M")
    if "09:25" <= hhmm <= "10:00":
        return True, 30
    if "10:00" < hhmm <= "11:32":
        return True, 90
    if "13:00" <= hhmm < "14:35":
        return True, 90
    if "14:35" <= hhmm <= "14:58":
        return True, 30
    return False, 45


def _u_curve_fraction(elapsed_min: float) -> float:
    m = max(0.0, min(240.0, float(elapsed_min)))
    for i in range(1, len(_ASHARE_VOL_CURVE)):
        m0, f0 = _ASHARE_VOL_CURVE[i - 1]
        m1, f1 = _ASHARE_VOL_CURVE[i]
        if m <= m1:
            t = (m - m0) / max(1e-6, (m1 - m0))
            return f0 + t * (f1 - f0)
    return 1.0


def estimate_intraday_volume_projection(cur_amt_yi: float, now: datetime | None = None) -> tuple[float | None, int]:
    """Estimate projected full-day turnover (亿元) using empirical A-share U-shaped volume curve.
    Uses sub-minute interpolation during 09:30-09:35 so 09:30:14 never divides by an 8% floor
    and falsely underestimates volume by 5-10x!
    """
    now = now or datetime.now()
    if now.weekday() >= 5 or cur_amt_yi <= 0:
        return None, 0
    hhmm = now.hour * 60 + now.minute
    if hhmm < 9 * 60 + 30:
        return None, 0
    sec_frac = now.second / 60.0
    if hhmm < 11 * 60 + 30:
        elapsed_f = max(0.0, (hhmm - (9 * 60 + 30)) + sec_frac)
    elif hhmm <= 11 * 60 + 30:
        elapsed_f = 120.0
    elif hhmm < 13 * 60:
        elapsed_f = 120.0
    elif hhmm < 15 * 60:
        elapsed_f = 120.0 + (hhmm - 13 * 60) + sec_frac
    else:
        elapsed_f = 240.0
    frac = max(0.015, _u_curve_fraction(elapsed_f))
    elapsed_int = max(1, int(round(elapsed_f))) if elapsed_f < 240.0 else 240
    return round(cur_amt_yi / frac, 2), elapsed_int


def get_account_total_yuan(ops: OpsDB | None = None) -> float:
    """Single source of truth for real-account total equity (supports live deposit/withdrawal overrides in ops.db!)."""
    cfg_risk = load_settings().get("risk") or {}
    default_yuan = float(cfg_risk.get("account_total_yuan", 25000))
    try:
        db = ops or OpsDB()
        raw = str(db.get_setting("account_total_yuan", "") or "").strip()
        if raw:
            val = float(raw)
            if val >= 1000.0:
                return val
    except Exception:
        pass
    return default_yuan


def compute_account_cash_summary(ops: OpsDB | None = None) -> dict[str, Any]:
    """Single source of truth for real-account cash & in-flight short-budget accounting (strictly excludes SIM_SHORT!)."""
    ops = ops or OpsDB()
    cfg_risk = load_settings().get("risk") or {}
    total_yuan = get_account_total_yuan(ops)
    open_df = ops.query_df("SELECT track, account_type, shares, entry_price, pos_pct FROM positions WHERE status = 'OPEN'")
    long_yuan = 0.0
    short_yuan = 0.0
    if not open_df.empty:
        for _, pr in open_df.iterrows():
            acc = str(pr.get("account_type") or pr.get("track") or "")
            tr = str(pr.get("track") or "")
            if acc == "SIM_SHORT":
                continue
            sh = int(pr.get("shares") or 0)
            ep = float(pr.get("entry_price") or 0.0)
            cost_yuan = (sh * ep) if (sh > 0 and ep > 0) else (total_yuan * float(pr.get("pos_pct") or 0.0))
            if acc == "LONG_CORE" or tr == "LONG_CORE":
                long_yuan += cost_yuan
            else:
                short_yuan += cost_yuan
    used_yuan = long_yuan + short_yuan
    avail_cash_yuan = max(0.0, total_yuan - used_yuan)

    # Read latest market regime short-term total cap (e.g. S1_ICE_SWITCH -> 0.25)
    regime_state = "UNKNOWN"
    regime_t1_cap = float(cfg_risk.get("track1_default_cap", 0.25))
    try:
        reg_df = ops.query_df("SELECT state, track1_cap FROM regime_history ORDER BY trade_date DESC LIMIT 1")
        if not reg_df.empty:
            regime_state = str(reg_df["state"].iloc[0] or "UNKNOWN")
            if pd.notna(reg_df["track1_cap"].iloc[0]):
                regime_t1_cap = float(reg_df["track1_cap"].iloc[0])
    except Exception:
        pass

    regime_short_cap_yuan = max(0.0, total_yuan * regime_t1_cap)
    remaining_short_budget_yuan = min(avail_cash_yuan, max(0.0, regime_short_cap_yuan - short_yuan))
    released_short_budget_yuan = min(avail_cash_yuan + short_yuan, regime_short_cap_yuan)

    return {
        "total_yuan": total_yuan,
        "long_yuan": long_yuan,
        "short_yuan": short_yuan,
        "used_yuan": used_yuan,
        "avail_cash_yuan": avail_cash_yuan,
        "long_pct": (long_yuan / total_yuan) if total_yuan > 0 else 0.0,
        "short_pct": (short_yuan / total_yuan) if total_yuan > 0 else 0.0,
        "cash_pct": (avail_cash_yuan / total_yuan) if total_yuan > 0 else 0.0,
        "regime_state": regime_state,
        "regime_t1_cap": regime_t1_cap,
        "regime_short_cap_yuan": regime_short_cap_yuan,
        "remaining_short_budget_yuan": remaining_short_budget_yuan,
        "released_short_budget_yuan": released_short_budget_yuan,
    }


DAILY_LOCK_SETTINGS_KEY = "daily_sell_only_lock"
DAILY_DRAWDOWN_LOCK_PCT = 2.0  # ~-560元 for 28k RMB small account
DAILY_CONSEC_LOSS_LOCK_N = 2


def get_default_stop_loss_pct(track: str) -> float:
    """Return deterministic default hard stop-loss threshold (%) for a newly opened live position."""
    tr = str(track or "").strip().upper()
    if tr == "TRACK5_QUIET_TREND":
        return -10.0  # 7-year ablation: tight MA5/MA60 stops destroy Track-5 edge
    if tr == "TRACK3_REVERSAL":
        return -15.0  # matches exit_engine.py panic-reversal wide stop
    if tr == "LONG_CORE":
        return -12.0  # long-term core defensive floor
    return -7.0  # short-swing / relay / second-wave hard stop


def evaluate_and_update_daily_lock(
    ops: OpsDB | None = None,
    today: str | None = None,
) -> tuple[bool, str]:
    """Evaluate today's realized live drawdown (>=2.0%) or consecutive losses (>=2) and lock buys for today."""
    ops = ops or OpsDB()
    day = (today or datetime.now().strftime("%Y-%m-%d"))[:10]

    # Fast path: already locked today
    raw = str(ops.get_setting(DAILY_LOCK_SETTINGS_KEY, "") or "").strip()
    if raw:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and str(obj.get("date") or "")[:10] == day:
                return True, str(obj.get("reason") or "当日亏损封盘锁已生效（今日只卖不买）")
        except Exception:
            pass

    closed_df = ops.query_df(
        """
        SELECT pos_id, code, name, shares, entry_price, exit_price, pnl_pct, account_type, track
        FROM positions
        WHERE status = 'CLOSED' AND substr(exit_date, 1, 10) = ?
        ORDER BY pos_id ASC
        """,
        (day,),
    )
    if closed_df.empty:
        return False, ""

    realized_yuan = 0.0
    consec_losses = 0
    max_consec_losses = 0
    for _, r in closed_df.iterrows():
        acc = str(r.get("account_type") or r.get("track") or "").upper()
        if acc == "SIM_SHORT":
            continue
        sh = int(r.get("shares") or 0)
        ep = float(r.get("entry_price") or 0.0)
        xp = float(r.get("exit_price") or 0.0)
        pnl_p = float(r.get("pnl_pct") or 0.0)
        if sh > 0 and ep > 0 and xp > 0:
            leg_yuan = (xp - ep) * sh
        else:
            leg_yuan = 0.0
        realized_yuan += leg_yuan
        if pnl_p < -0.01 or leg_yuan < -1.0:
            consec_losses += 1
            max_consec_losses = max(max_consec_losses, consec_losses)
        else:
            consec_losses = 0

    cur_eq = get_account_total_yuan(ops)
    start_eq = max(1000.0, cur_eq - realized_yuan) if realized_yuan < 0 else max(1000.0, cur_eq)
    dd_pct = (-realized_yuan / start_eq * 100.0) if realized_yuan < 0 else 0.0

    reasons: list[str] = []
    if dd_pct >= DAILY_DRAWDOWN_LOCK_PCT:
        reasons.append(f"当日实盘已实现亏损 {realized_yuan:.0f} 元（回撤 {dd_pct:.2f}% ≥ {DAILY_DRAWDOWN_LOCK_PCT:.1f}%）")
    if max_consec_losses >= DAILY_CONSEC_LOSS_LOCK_N:
        reasons.append(f"当日连续亏损 {max_consec_losses} 笔（≥ {DAILY_CONSEC_LOSS_LOCK_N} 笔）")

    if not reasons:
        return False, ""

    reason_txt = "；".join(reasons)
    payload = {
        "date": day,
        "reason": reason_txt,
        "realized_pnl_yuan": round(realized_yuan, 2),
        "dd_pct": round(dd_pct, 2),
        "consec_losses": max_consec_losses,
        "locked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        ops.set_setting(DAILY_LOCK_SETTINGS_KEY, json.dumps(payload, ensure_ascii=False))
    except Exception as exc:
        log.warning("Failed to persist daily_sell_only_lock: %s", exc)
    return True, reason_txt


def is_daily_sell_only_locked(
    ops: OpsDB | None = None,
    today: str | None = None,
) -> tuple[bool, str]:
    """Return (locked, reason) for today's deterministic sell-only circuit breaker."""
    return evaluate_and_update_daily_lock(ops=ops, today=today)


def build_holdings_brief_markdown(
    stage: str = "OPEN_AUCTION",
    ops: OpsDB | None = None,
    now: datetime | None = None,
) -> tuple[str, str, str] | None:
    """Build actionable Feishu card (title, color, markdown) for all OPEN positions."""
    ops = ops or OpsDB()
    wh = DuckDBWarehouse()
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")

    pos_df = ops.query_df("SELECT * FROM positions WHERE status = 'OPEN' ORDER BY account_type ASC, pos_id ASC")
    if pos_df.empty:
        return None

    # Crisp 3-line 14:45 pre-close decision card: silent when flat or all positions are T+1 locked with no urgent exit!
    if stage == "PRE_CLOSE":
        codes_pc = list(dict.fromkeys(pos_df["code"].astype(str).tolist()))
        quotes_pc = fetch_auction_batch(codes_pc)
        qmap_pc = quotes_pc.set_index("code").to_dict("index") if (not quotes_pc.empty and "code" in quotes_pc.columns) else {}
        alerts_pc = ops.list_price_alerts(active_only=True)
        card_blocks: list[str] = []
        has_sell_signal = False

        for _, p in pos_df.iterrows():
            c = str(p["code"])
            nm = str(p.get("name") or c)
            track = str(p.get("track") or "TRACK1_SIM")
            entry_dt = str(p.get("entry_date") or "")[:10]
            entry_px = float(p.get("entry_price") or 0.0)
            shares = int(p.get("shares") or 0)
            is_sellable_today = (not entry_dt) or (entry_dt < today)

            q = qmap_pc.get(c, {})
            last_px = float(q.get("last_px") or q.get("open_px") or entry_px)
            pre_c = float(q.get("pre_close") or entry_px)
            vwap_px = float(q.get("vwap") or 0.0)
            chg_pct = ((last_px / pre_c) - 1.0) * 100.0 if pre_c > 0 else 0.0
            pnl_pct = ((last_px / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0

            ma5 = None
            if wh.has_table("daily_bars"):
                b_ma = wh.query(
                    "SELECT close_raw, adj_factor FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 5",
                    [c],
                )
                if len(b_ma) >= 5:
                    cur_af = float(b_ma["adj_factor"].iloc[0] or 1.0)
                    ma5 = float((b_ma["close_raw"] * b_ma["adj_factor"]).mean() / cur_af)

            latest_bar = {
                "close_raw": last_px,
                "is_limit_up": int(chg_pct >= 9.7),
                "is_limit_down": int(chg_pct <= -9.7),
            }
            adv = evaluate_live_position_exit(
                p.to_dict(),
                latest_bar,
                ma5=ma5,
                vwap=vwap_px if vwap_px > 0 else None,
                now=now,
            )

            c_alerts = alerts_pc[alerts_pc["code"] == c] if not alerts_pc.empty else pd.DataFrame()
            stop_px = 0.0
            alert_hit_reason = ""
            if not c_alerts.empty:
                lte_df = c_alerts[c_alerts["direction"].str.upper() == "LTE"]
                if not lte_df.empty:
                    stop_px = float(lte_df["trigger_px"].max())
                for _, al in c_alerts.iterrows():
                    tpx = float(al["trigger_px"])
                    dire = str(al["direction"]).upper()
                    if dire == "LTE" and last_px <= tpx:
                        alert_hit_reason = f"已破防守线 {tpx:.2f}（{al.get('action_text') or '止损'}）"
                        break
                    if dire == "GTE" and last_px >= tpx:
                        alert_hit_reason = f"已达止盈线 {tpx:.2f}（{al.get('action_text') or '兑现'}）"
                        break

            # Skip T+1 locked positions bought today unless an urgent alert was hit
            if not is_sellable_today and not alert_hit_reason:
                continue

            should_exit = bool(alert_hit_reason) or str(adv.action).startswith("SELL") or adv.urgency in ("HIGH", "CRITICAL")
            if should_exit:
                has_sell_signal = True

            stop_s = (
                f"距止损 `{stop_px:.2f}`(`{(last_px / stop_px - 1.0) * 100.0:+.1f}%`)"
                if stop_px > 0
                else f"默认止损 `{get_default_stop_loss_pct(track):.0f}%`"
            )
            ma5_s = f"MA5 `{ma5:.2f}`({'站上' if last_px >= ma5 else '⚠️破位'})" if ma5 else "MA5 `-`"
            hold_days_s = f"建仓 `{entry_dt}`" if entry_dt else "老仓"
            verdict_tag = "🔴 走（尾盘离场/兑现）" if should_exit else "🟢 留（持仓过夜）"
            verdict_reason = alert_hit_reason or adv.reason
            if not is_sellable_today:
                verdict_tag = "⏳ T+1锁仓（明早09:15预案）"

            card_blocks.append(
                f"### `{c}` {nm}（{shares}股｜{track}）\n"
                f"1. **盈亏**：现价 **`{last_px:.2f}`**（今日 `{chg_pct:+.2f}%`｜浮盈 **`{pnl_pct:+.2f}%`**）\n"
                f"2. **防守与窗口**：{stop_s} ｜ {ma5_s} ｜ {hold_days_s}\n"
                f"3. **14:45 决断**：**{verdict_tag}** — {verdict_reason}"
            )

        if not card_blocks:
            return None

        title_pc = f"⏰ 14:45 尾盘持仓生死签（{len(card_blocks)} 只可处置）"
        color_pc = "red" if has_sell_signal else "orange"
        md_pc = f"**时间**：`{now.strftime('%Y-%m-%d %H:%M')}`（距收盘 15 分钟，最后 T+1 逃生/兑现窗）\n\n" + "\n\n".join(card_blocks)
        return title_pc, color_pc, md_pc

    codes = list(dict.fromkeys(pos_df["code"].astype(str).tolist()))
    quotes = fetch_auction_batch(codes)
    qmap = quotes.set_index("code").to_dict("index") if (not quotes.empty and "code" in quotes.columns) else {}
    alerts_df = ops.list_price_alerts(active_only=True)

    stage_meta = {
        "OPEN_AUCTION": ("🔔 持仓开盘操作指引（09:26 竞价定盘）", "blue"),
        "MIDDAY": ("☀️ 午盘持仓量价体检（11:31）", "wathet"),
        "PRE_CLOSE": ("⏰ 尾盘持仓决策提醒（14:45）", "orange"),
        "MANUAL": ("🛡️ 持仓实时操作与监控简报", "blue"),
    }
    title, color = stage_meta.get(stage, stage_meta["MANUAL"])
    has_urgent = False

    lines: list[str] = [f"**时间**：`{now.strftime('%Y-%m-%d %H:%M')}` ｜ 当前 OPEN 持仓 `{len(pos_df)}` 只"]

    for _, p in pos_df.iterrows():
        c = str(p["code"])
        nm = str(p.get("name") or c)
        track = str(p.get("track") or "TRACK1_SIM")
        acc = str(p.get("account_type") or track)
        entry_px = float(p.get("entry_price") or 0.0)
        shares = int(p.get("shares") or 0)
        pos_pct = float(p.get("pos_pct") or 0.0)
        rnote = str(p.get("review_note") or "").strip()
        q = qmap.get(c, {})

        last_px = float(q.get("last_px") or q.get("open_px") or entry_px)
        open_px = float(q.get("open_px") or last_px)
        high_px = float(q.get("high_px") or last_px)
        vwap_px = float(q.get("vwap") or 0.0)
        pre_c = float(q.get("pre_close") or entry_px)
        cur_amt_yi = float(q.get("auc_amt_yi") or 0.0)

        # Strictly query bars BEFORE today (trade_date < today) so post-close MANUAL brief never compares today against itself (1.00x)!
        prev_amt_yi = 0.0
        ma5 = None
        ma20 = None
        if wh.has_table("daily_bars"):
            b_prev = wh.query(
                "SELECT trade_date, close_raw, adj_factor, amount FROM daily_bars WHERE code = ? AND trade_date < ? ORDER BY trade_date DESC LIMIT 20",
                [c, today],
            )
            if not b_prev.empty:
                prev_amt_yi = float(b_prev["amount"].iloc[0] or 0.0) / 1e8
            b_ma = wh.query(
                "SELECT close_raw, adj_factor FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 20",
                [c],
            )
            if not b_ma.empty:
                cur_af = float(b_ma["adj_factor"].iloc[0] or 1.0)
                if len(b_ma) >= 5:
                    ma5 = float((b_ma["close_raw"].head(5) * b_ma["adj_factor"].head(5)).mean() / cur_af)
                if len(b_ma) >= 20:
                    ma20 = float((b_ma["close_raw"].head(20) * b_ma["adj_factor"].head(20)).mean() / cur_af)

        chg_pct = ((last_px / pre_c) - 1.0) * 100.0 if pre_c > 0 else 0.0
        pnl_pct = ((last_px / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0
        pullback_from_hi = ((last_px / high_px) - 1.0) * 100.0 if high_px > 0 and last_px < high_px else 0.0

        # Volume analysis (U-shaped intraday curve vs strict prior-day FULL turnover)
        hhmm_brief = now.strftime("%H:%M")
        is_trading_day = (now.weekday() < 5) and (
            hhmm_brief < "09:16" or is_today_a_share_trading_day(now)
        )
        is_pre_auction = (not is_trading_day) or (hhmm_brief < "09:15")
        is_auction_matching = is_trading_day and ("09:15" <= hhmm_brief < "09:25")
        is_auction_settled = is_trading_day and ("09:25" <= hhmm_brief < "09:30")
        proj_yi, mins = (
            estimate_intraday_volume_projection(cur_amt_yi, now)
            if is_trading_day
            else (None, 0)
        )
        live_vr: float | None = None
        if not is_trading_day:
            vol_str = f"上一收盘成交 `{cur_amt_yi:.2f}亿`（休市日，显示上一交易日收盘数据）"
        elif is_pre_auction and stage != "OPEN_AUCTION":
            # Before 09:15 call auction starts, live quote returns prior trading day's FULL turnover — NEVER call it today's auction!
            vol_str = f"上一收盘成交 `{cur_amt_yi:.2f}亿`（今日集合竞价尚未开始，非今日竞价额）"
        elif is_auction_matching:
            # 09:15-09:24 pre-match call auction has no settled turnover yet
            vol_str = f"集合竞价撮合中（09:25 定盘前尚无成交额｜昨全天 `{prev_amt_yi:.2f}亿`）"
        elif is_auction_settled or (stage == "OPEN_AUCTION" and hhmm_brief < "09:30") or (mins == 0 and hhmm_brief >= "09:25"):
            auc_ratio_pct = (cur_amt_yi / prev_amt_yi * 100.0) if prev_amt_yi > 0 else 0.0
            vol_str = f"竞价额 `{cur_amt_yi:.2f}亿`（昨全天 `{prev_amt_yi:.2f}亿`，占比 `{auc_ratio_pct:.1f}%`）"
        elif mins >= 240 and prev_amt_yi > 0:
            live_vr = cur_amt_yi / prev_amt_yi
            vol_str = f"全天成交 `{cur_amt_yi:.2f}亿`（vs 昨全天 `{prev_amt_yi:.2f}亿`，量比 `{live_vr:.2f}x`）"
        elif proj_yi is not None and prev_amt_yi > 0:
            live_vr = proj_yi / prev_amt_yi
            vol_str = f"已成交 `{cur_amt_yi:.2f}亿`（U型曲线折算全天≈`{proj_yi:.1f}亿` vs 昨全天 `{prev_amt_yi:.2f}亿`，量比 `{live_vr:.2f}x`）"
        else:
            vol_str = f"成交 `{cur_amt_yi:.2f}亿`（昨全天 `{prev_amt_yi:.2f}亿`）"

        latest_bar = {
            "close_raw": last_px,
            "is_limit_up": int(chg_pct >= 9.7),
            "is_limit_down": int(chg_pct <= -9.7),
        }
        adv = evaluate_live_position_exit(
            p.to_dict(),
            latest_bar,
            ma5=ma5,
            vwap=vwap_px if vwap_px > 0 else None,
            vol_ratio=live_vr,
            now=now,
        )

        # Evaluate active price alerts with strict severity priority (never let mild alert overwrite severe stop!)
        c_alerts = alerts_df[alerts_df["code"] == c] if not alerts_df.empty else pd.DataFrame()
        alert_notes: list[str] = []
        triggered_cues: list[tuple[int, str]] = []  # (severity_rank: lower is more urgent, text)
        if not c_alerts.empty:
            for _, al in c_alerts.iterrows():
                tpx = float(al["trigger_px"])
                dire = str(al["direction"]).upper()
                dist_pct = ((tpx / last_px) - 1.0) * 100.0 if last_px > 0 else 0.0
                if dire == "LTE" and last_px <= tpx:
                    has_urgent = True
                    # Lower trigger_px on LTE = deeper/more severe stop-loss -> higher priority (lower rank)!
                    sev = int(tpx * 100)
                    triggered_cues.append((sev, f"🚨 **已触发下方防守 `{tpx:.2f}`**：{al['action_text'] or '立即按防守纪律执行'}"))
                    alert_notes.append(f"🔴 已破 `{tpx:.2f}`({al['action_text']})")
                elif dire == "GTE" and last_px >= tpx:
                    has_urgent = True
                    # Higher trigger_px on GTE = higher take-profit tier -> higher priority among GTE
                    sev = 1_000_000 - int(tpx * 100)
                    triggered_cues.append((sev, f"🎯 **已触发上方止盈 `{tpx:.2f}`**：{al['action_text'] or '按阶梯兑现利润'}"))
                    alert_notes.append(f"🟢 已达 `{tpx:.2f}`({al['action_text']})")
                else:
                    arrow = "↑" if dire == "GTE" else "↓"
                    alert_notes.append(f"{arrow}`{tpx:.2f}`({dist_pct:+.1f}% · {str(al['action_text'])[:18]})")

        # Always evaluate track-level urgency even when untriggered alerts exist!
        if triggered_cues:
            triggered_cues.sort(key=lambda x: x[0])
            cue = triggered_cues[0][1]
            if len(triggered_cues) > 1:
                cue += f"（同时触发共 {len(triggered_cues)} 条价位）"
        else:
            cue = f"纪律指令 `{adv.action}`：{adv.reason}"
            if track == "LONG_CORE":
                if chg_pct <= -3.0:
                    has_urgent = True
                    cue = f"⚠️ **长线盘中偏弱（{chg_pct:+.2f}%）**，紧盯下方防守位与 30 分钟收回情况，禁止下跌加仓"
                elif chg_pct >= 2.5:
                    cue = f"📈 **盘中走强（{chg_pct:+.2f}%）**，对照上方止盈阶梯准备分批兑现"
            elif track == "TRACK3_REVERSAL":
                if pnl_pct <= -15.0 or adv.action == "SELL_TIME_STOP":
                    has_urgent = True
            else:
                if chg_pct <= -4.0 or pnl_pct <= -6.0 or adv.urgency in ("HIGH", "CRITICAL"):
                    has_urgent = True

        vwap_str = ""
        if vwap_px > 0 and last_px > 0:
            v_tag = "均线上方" if last_px >= vwap_px else "⚠️跌破分时均线"
            vwap_str = f" ｜ 分时均线 `{vwap_px:.2f}`({v_tag})"
        pb_str = f" ｜ 距日高回落 `{pullback_from_hi:.1f}%`" if pullback_from_hi <= -2.5 else ""
        ma_str = f"MA5 `{ma5:.2f}`" + (f" / MA20 `{ma20:.2f}`" if ma20 else "") if ma5 else "-"
        sh_str = f"{shares}股 / " if shares > 0 else ""

        px_day_lbl = (
            "上一收盘"
            if ((not is_trading_day) or (is_pre_auction and stage != "OPEN_AUCTION") or is_auction_matching)
            else "今日"
        )
        lines.append(
            f"\n### `{c}` {nm}（{acc} · {sh_str}{pos_pct*100:.0f}%）\n"
            f"- **盘口**：现价 **`{last_px:.2f}`**（{px_day_lbl} `{chg_pct:+.2f}%`｜开 `{open_px:.2f}`｜昨收 `{pre_c:.2f}`｜成本 `{entry_px:.2f}` 浮盈 **`{pnl_pct:+.2f}%`**）{pb_str}\n"
            f"- **量价与均线**：{vol_str} ｜ {ma_str}{vwap_str}\n"
            f"- **今日操作建议**：{cue}"
        )
        if rnote:
            lines.append(f"- **已定纪律备注**：{rnote[:400]}")
        # Check recent 48h negative announcements for every OPEN holding (prevents overnight black-swan blindspot on 09:26 card!)
        try:
            if wh.has_table("announcements"):
                since_48h = (now - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
                na_h = wh.query(
                    "SELECT publish_ts, title FROM announcements WHERE code = ? AND is_neg_veto = 1 AND substr(publish_ts, 1, 10) >= ? ORDER BY publish_ts DESC LIMIT 3",
                    [c, since_48h],
                )
                if not na_h.empty:
                    has_urgent = True
                    color = "red"
                    titles_h = "；".join(f"[{str(nr['publish_ts'])[:16]}] {str(nr['title'])[:48]}" for _, nr in na_h.iterrows())
                    lines.append(f"- 🚨 **近 48h 持仓负面公告警报**：{titles_h}（**严禁补仓，防范低开或一字跌停**）")
        except Exception:
            pass
        if alert_notes:
            lines.append("- **已设监控价位**：" + " ｜ ".join(alert_notes[:5]))

    # Unified single-source-of-truth cash & in-flight short-budget accounting footer!
    try:
        ci = compute_account_cash_summary(ops)
        rem_s = ci["remaining_short_budget_yuan"]
        rel_s = ci["released_short_budget_yuan"]
        cap_s = ci["regime_short_cap_yuan"]
        fee_warn = "（⚠️<2,000元单笔佣金门槛，现有短线平仓前暂不宜新开短线仓）" if 0 < rem_s < 2000 else ""
        lines.append("\n---")
        lines.append(
            f"💰 **资金池与短线剩余额度（统一核算口径）**\n"
            f"- 总资产 `{ci['total_yuan']:.0f}` 元 ｜ 长线底仓已用 `{ci['long_yuan']:.0f}` 元（`{ci['long_pct']*100:.1f}%`） ｜ 实盘短线已用 `{ci['short_yuan']:.0f}` 元（`{ci['short_pct']*100:.1f}%`） ｜ **真实可用现金 `{ci['avail_cash_yuan']:.0f}` 元（`{ci['cash_pct']*100:.1f}%`）**\n"
            f"- 当前情绪 `{ci['regime_state']}` 短线总上限 `{ci['regime_t1_cap']*100:.0f}%`（`{cap_s:.0f}` 元）："
            f"继续持有现有短线时**剩余可新开短线预算仅 `{rem_s:.0f}` 元**{fee_warn}；"
            f"若现有短线止损/平仓释放后，短线可开额度恢复至 **`{rel_s:.0f}` 元**。（*注：卖出/止损现有持仓属回笼现金，不占用可用资金*）"
        )
    except Exception as exc:
        log.warning("Cash summary footer skipped in holdings brief: %s", exc)

    # Append Track-4 (Monster Stock Second-Wave) compact status only for MANUAL inspections (not morning/preclose bloat)
    if stage == "MANUAL":
        try:
            from src.strategy.second_wave import evaluate_second_wave_pool, format_second_wave_markdown_lines

            sw_items = evaluate_second_wave_pool(
                ops=ops,
                wh=wh,
                include_live_quotes=True,
                auto_discover=True,
                now=now,
            )
            if sw_items:
                lines.append("\n---")
                lines.extend(format_second_wave_markdown_lines(sw_items, compact=True))
        except Exception as exc:
            log.warning("Track-4 summary skipped in holdings brief: %s", exc)

    if has_urgent:
        color = "red"
    return title, color, "\n".join(lines)


def build_morning_combined_card(
    ops: OpsDB | None = None,
    now: datetime | None = None,
) -> tuple[str, str, str]:
    """P1 Decoupled Single Morning Card (09:26): merges pure 09:25 auction results + holdings open brief + active crisis seal."""
    ops = ops or OpsDB()
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")

    sections: list[str] = []
    color = "blue"

    locked, lock_reason = is_daily_sell_only_locked(ops=ops, today=today)
    if locked:
        color = "red"
        sections.append(f"🔒 **当日亏损封盘锁生效中（今日只卖不买）**：{lock_reason}")

    # 1. Pure 09:25 auction decisions already persisted by job_auction_0925
    dec = ops.query_df(
        "SELECT code, name, track, decision, open_pct, auc_amt_yi, reason FROM auction_decisions WHERE trade_date = ? ORDER BY decision ASC",
        (today,),
    )
    if not dec.empty:
        go_df = dec[dec["decision"] == "GO"]
        pass_df = dec[dec["decision"] != "GO"]
        auc_lines = [f"### ⚡ 09:25 竞价定盘（GO `{len(go_df)}` ｜ PASS `{len(pass_df)}`）"]
        if not go_df.empty and not locked:
            color = "green" if color != "red" else color
            for _, r in go_df.iterrows():
                auc_lines.append(
                    f"- ✅ **GO `{r['code']}` {r['name']}**（{r['track']}｜开 `{float(r.get('open_pct') or 0):+.2f}%`｜竞价 `{float(r.get('auc_amt_yi') or 0):.2f}亿`）：{r.get('reason') or ''}"
                )
        elif not go_df.empty and locked:
            auc_lines.append("- 🔒 当日只卖不买锁生效，今日 GO 信号已自动屏蔽。")
        if not pass_df.empty:
            pass_names = "、".join(f"`{r['code']}`{r['name']}" for _, r in pass_df.head(6).iterrows())
            auc_lines.append(f"- ❌ PASS（`{len(pass_df)}`只）：{pass_names}")
        sections.append("\n".join(auc_lines))
    else:
        sections.append("### ⚡ 09:25 竞价定盘\n- ⚪ 今日无通过硬门禁的短线竞价候选，专注持仓防守或等待轨五/轨三盘后信号。")

    # 2. Active crisis target 09:25 seal snapshot (if any enabled)
    try:
        from src.bot.crisis_monitor import build_crisis_morning_snippet

        c_lines = build_crisis_morning_snippet(ops=ops, now=now)
        if c_lines:
            sections.append("\n".join(c_lines))
            if any("跌停封死" in ln for ln in c_lines):
                color = "red"
    except Exception as exc:
        log.warning("Crisis morning snippet skipped: %s", exc)

    # 3. OPEN holdings open-auction guidance
    built_h = build_holdings_brief_markdown(stage="OPEN_AUCTION", ops=ops, now=now)
    if built_h:
        _, h_color, h_md = built_h
        if h_color == "red":
            color = "red"
        sections.append("---\n" + h_md)
    else:
        sections.append("---\n🛡️ **当前空仓**：无实盘 OPEN 持仓，按纪律耐心等待高胜率信号。")

    title = f"🔔 09:26 早盘作战总卡（{today}）"
    return title, color, "\n\n".join(sections)


def send_morning_combined_card(
    ops: OpsDB | None = None,
    now: datetime | None = None,
) -> bool:
    title, color, md = build_morning_combined_card(ops=ops, now=now)
    return send_feishu_card(title, md, header_color=color)


def send_holdings_brief_card(
    stage: str = "OPEN_AUCTION",
    ops: OpsDB | None = None,
    now: datetime | None = None,
) -> bool:
    built = build_holdings_brief_markdown(stage=stage, ops=ops, now=now)
    if not built:
        return False
    title, color, md = built
    return send_feishu_card(title, md, header_color=color)


def build_intraday_breakout_radar_markdown(
    ops: OpsDB | None = None,
    now: datetime | None = None,
    limit: int = 5,
    stage: str = "CONFIRM_1005",
) -> tuple[str, str, str] | None:
    """Proactive Intraday Mainline Breakout Radar (09:40 early sector ignition + 10:05 confirmation).
    Scans 3,100+ Main-Board stocks live without hiding high-price or sealed limit-up leaders (tags risks transparently!).
    """
    from src.bot.quant_tools import (
        _compute_snapshot_breadth_and_industries,
        _get_live_market_snapshot_bundle,
        _get_live_ths_intraday_pool,
        get_daily_primary_battlefield,
    )
    from src.features.theme_cluster import cluster_daily_themes
    from src.strategy.market_screener import screen_full_market_mainboard

    ops = ops or OpsDB()
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")

    snap, snap_as_of, _, _ = _get_live_market_snapshot_bundle(force_fresh=True)
    if snap.empty:
        return None
    stats = _compute_snapshot_breadth_and_industries(snap)
    ci = compute_account_cash_summary(ops)
    rem_short = float(ci["remaining_short_budget_yuan"])
    avail_cash = float(ci["avail_cash_yuan"])

    ind_hot = (
        stats["ind_lu_df"][stats["ind_lu_df"]["lu_main_cnt"] >= 2].head(5)
        if (not stats["ind_lu_df"].empty and "lu_main_cnt" in stats["ind_lu_df"].columns)
        else pd.DataFrame()
    )
    hot_str = (
        "、".join(f"{r['industry']}(主板{int(r['lu_main_cnt'])}家)" for _, r in ind_hot.iterrows())
        if not ind_hot.empty
        else "暂无≥2家涨停主线"
    )

    concept_str = ""
    try:
        live_ths, _ = _get_live_ths_intraday_pool(today)
        if not live_ths.empty:
            _, sm_live = cluster_daily_themes(live_ths)
            if not sm_live.empty:
                concept_str = "；".join(
                    f"{r['theme']}[{int(r['theme_cnt'])}家|梯队{r['ladder']}]"
                    for _, r in sm_live.head(3).iterrows()
                )
    except Exception:
        concept_str = ""

    lines: list[str] = [
        get_daily_primary_battlefield(str(ci["regime_state"])),
        f"**时间**：`{snap_as_of}` ｜ **实时广度**：涨 `{stats['up_cnt']}` / 跌 `{stats['dn_cnt']}` ｜ 中位 `{stats['med_pct']:+.2f}%` ｜ 主板非ST涨停 `{stats['lu_main_non_st']}` 家 / 跌停 `{stats['ld_main_non_st']}` 家",
        f"- **轨B实时情绪**：{stats['intraday_sentiment']}",
        f"- **今日概念主线（同花顺口径·优先）**：{concept_str or '暂未形成概念梯队'}",
        f"- **今日行业热度（申万口径）**：{hot_str}",
    ]

    # 1. Live承接 check on today's 09:25 GO stocks
    dec = ops.query_df("SELECT code, name, open_px, open_pct FROM auction_decisions WHERE trade_date = ? AND decision = 'GO'", (today,))
    if not dec.empty:
        gq = fetch_auction_batch(dec["code"].astype(str).tolist())
        qmap = gq.set_index("code").to_dict("index") if (not gq.empty and "code" in gq.columns) else {}
        go_lines: list[str] = []
        for _, dr in dec.iterrows():
            c_g = str(dr["code"])
            q = qmap.get(c_g, {})
            lpx = float(q.get("last_px") or 0.0)
            vwap = float(q.get("vwap") or 0.0)
            opx = float(dr.get("open_px") or 0.0)
            if lpx > 0:
                ok = (vwap <= 0 or lpx >= vwap * 0.997) and (opx <= 0 or lpx >= opx * 0.985)
                tag = "✅站稳均线" if ok else "❌高开回落/破均线放弃"
                go_lines.append(f"`{c_g}` {dr['name']} 开{opx:.2f}→现**{lpx:.2f}**(均{vwap:.2f}) {tag}")
        if go_lines:
            lines.append("- **09:25 GO 盘中承接复核**：" + " ｜ ".join(go_lines))

    # 2. Full-market live Main-Board breakout scan (no capital hard-filtering; sealed limit-up leaders shown in separate block!)
    eff_min_ind_lu = 2 if stage == "EARLY_0940" else 3
    res = screen_full_market_mainboard(
        mode="intraday_breakout",
        min_ind_lu=eff_min_ind_lu,
        max_one_lot_yuan=0.0,
        exclude_limit_up=True,
        live_snap=snap,
        snap_as_of=snap_as_of,
        limit=int(limit),
        now=now,
    )
    items = res.get("items") or []
    sealed_leaders = res.get("sealed_lu_leaders") or []
    is_meltdown = "退潮" in str(stats.get("intraday_sentiment") or "")
    lines.append("\n---")
    if is_meltdown:
        lines.append("🛑 **当前轨B处于盘中退潮/分歧偏弱期，按纪律仅观察不追高！**")
    elif not items:
        lines.append(f"⚪ **全主板主线共振（同行业主板涨停≥{eff_min_ind_lu}家）未封板启动股当前命中 `0` 只**，继续空等不硬买杂毛。")
    else:
        # Enrich top candidates with live VWAP via Tencent so we flag any stock already below intraday VWAP!
        cand_codes = [x["code"] for x in items]
        cq = fetch_auction_batch(cand_codes)
        cmap = cq.set_index("code").to_dict("index") if (not cq.empty and "code" in cq.columns) else {}
        single_cap = ci["total_yuan"] * 0.12
        lines.append(
            f"**🌐 盘中板块热度与未封板跟风观察（仅观察板块热度，⚠️ 7年4,423笔回测证实追买未封板跟风股为负期望，严禁直接当买点追高！命中 `{res['matched']}` 只，参考前 `{len(items)}` 只）**："
        )
        for idx, x in enumerate(items, 1):
            c_q = cmap.get(x["code"], {})
            vw = float(c_q.get("vwap") or 0.0)
            r_stat = str(x.get("risk_status") or "PASS")
            r_badge = str(x.get("risk_badge") or "✅通过")
            r_line = str(x.get("risk_one_liner") or "")
            vw_tag = ""
            if vw > 0:
                if x["price"] >= vw:
                    # Never stamp positive ✅ on YELLOW / UNVERIFIED risky stocks!
                    vw_tag = "｜✅站上均线" if r_stat == "PASS" else "｜均线上方(⚠️排雷未全绿)"
                else:
                    vw_tag = f"｜⚠️破均线({vw:.2f})"
            cyq_s = f"｜获利盘`{x['profit_ratio_pct']:.0f}%`" if x.get("profit_ratio_pct") is not None else ""
            vr1_s = f"｜vs昨量比`{x['vol_ratio_1d']:.2f}x`" if x.get("vol_ratio_1d") is not None else ""
            lot_y = int(x["one_lot_yuan"])
            lot_warn = ""
            if lot_y > single_cap and single_cap > 0:
                lot_warn = "🏷️高价标的单手超上限"
            elif 0 < lot_y < 2000:
                min_l = math.ceil(2000 / lot_y)
                max_l = int(single_cap // lot_y)
                lot_warn = "⚠️佣金-上限死区" if min_l > max_l else f"(起买≥{min_l}手)"
            risk_row = f"\n   🛡️ {r_line}" if r_line else f"\n   🛡️ 排雷：`{r_badge}`"
            lines.append(
                f"{idx}. **`{x['code']}` {x['name']}**（{x['industry']}·主板涨停`{x['ind_lu_cnt']}`家｜1手`{lot_y}元`{(' ' + lot_warn) if lot_warn else ''}）\n"
                f"   现价 `{x['price']:.2f}`(`{x['pct']:+.2f}%`){vw_tag}｜折算换手`{x['turn_pct']:.1f}%`{vr1_s}｜60日`{x['gain60_pct']:+.1f}%`{cyq_s}{risk_row}"
            )
        rv_cnt = int(res.get("risk_vetoed_cnt") or 0)
        if rv_cnt > 0:
            rv_s = "、".join((res.get("risk_vetoed_samples") or [])[:5])
            lines.append(f"🛡️ **前置排雷硬闸门已自动剔除 `{rv_cnt}` 只高危/高质押/负面公告股**：{rv_s}")
        lines.append("*🛑 重要纪律：以上未封板股仅用于观察资金流向，**不要看到涨了就冲进去追**（7年历史数据显示盘中追跟风股十次亏六次）。真要出手请优先等大盘冰点反转或过完排雷的稳健波段，且必须先发 `分析 代码` 做最终核验。*")
    if sealed_leaders:
        sl_txt = "；".join(
            f"`{s['code']}`{s['name']}({s['industry']}{s['ind_lu_cnt']}家·{s['price']:.2f}·1手{s['one_lot_yuan']}元·⚠️已封涨停)"
            for s in sealed_leaders[:4]
        )
        lines.append(f"\n🔥 **主线已封涨停前排（仅展示提醒，不隐藏）**：{sl_txt}")

    # 3. Unified remaining short budget anchor (warning only, never hides candidates above!)
    lines.append("\n---")
    if rem_short < 2000:
        lines.append(
            f"💰 **短线预算提醒（仅提醒、不隐藏候选）**：总资产 `{ci['total_yuan']:.0f}` 元｜可用现金 `{avail_cash:.0f}` 元｜剩余可新开短线额度 **`{rem_short:.0f}` 元**（<2,000元佣金门槛/已达上限），平仓释放额度前须谨慎评估。"
        )
    else:
        lines.append(
            f"💰 **短线预算**：总资产 `{ci['total_yuan']:.0f}` 元｜可用现金 `{avail_cash:.0f}` 元｜当前可新开短线额度 **`{rem_short:.0f}` 元**（单笔≥2,000元摊薄佣金，10:30 后未确认买点关闸）。"
        )

    color = "red" if is_meltdown else "blue"
    title = (
        f"📡 09:40 盘中热点观察雷达·仅看不追（{today}）"
        if stage == "EARLY_0940"
        else f"📡 10:05 盘中热点观察雷达·仅看不追（{today}）"
    )
    return title, color, "\n".join(lines)


def send_intraday_breakout_radar_card(
    ops: OpsDB | None = None,
    now: datetime | None = None,
    stage: str = "CONFIRM_1005",
) -> bool:
    built = build_intraday_breakout_radar_markdown(ops=ops, now=now, stage=stage)
    if not built:
        return False
    title, color, md = built
    return send_feishu_card(title, md, header_color=color)


def _format_intraday_drop_vol_note(
    code: str,
    cur_amt_yi: float,
    today: str,
    now: datetime,
    prev_amt_yi_override: float | None = None,
) -> tuple[str, str]:
    """Classify intraday sharp drop (-4%) by projected full-day volume ratio vs prior trading day.
    Returns (extra_markdown_line, title_prefix). Never relaxes any hard stop-loss threshold!
    """
    if cur_amt_yi <= 0:
        return "", ""
    proj_yi, mins = estimate_intraday_volume_projection(cur_amt_yi, now)
    if proj_yi is None or mins <= 0:
        return "", ""
    prev_amt_yi = float(prev_amt_yi_override or 0.0)
    if prev_amt_yi <= 0:
        try:
            wh = DuckDBWarehouse()
            if wh.has_table("daily_bars"):
                b = wh.query(
                    "SELECT amount FROM daily_bars WHERE code = ? AND trade_date < ? ORDER BY trade_date DESC LIMIT 1",
                    [code, today],
                )
                if not b.empty and pd.notna(b["amount"].iloc[0]):
                    prev_amt_yi = float(b["amount"].iloc[0]) / 1e8
        except Exception:
            prev_amt_yi = 0.0
    if prev_amt_yi <= 0:
        return "", ""
    vr = proj_yi / prev_amt_yi
    if vr >= 1.30:
        return (
            f"\n- 🚨 **放量杀跌高危（折算量比 `{vr:.2f}x ≥ 1.3x`｜7年实证PF=0.68）**：属主力集中派发，请果断离场，**严禁幻想洗盘或下跌抄底**！",
            "【放量高危】",
        )
    if vr <= 0.60:
        return (
            f"\n- 📉 **极度缩量急跌（折算量比 `{vr:.2f}x ≤ 0.6x`）**：抛压较轻，若尚未触及硬止损线可先紧盯 5–10 分钟分时承接（一旦破硬止损仍无条件离场）。",
            "",
        )
    return (
        f"\n- 📊 **实时量能参考**：已成交 `{cur_amt_yi:.2f}亿`（折算全天≈`{proj_yi:.1f}亿` vs 昨全天 `{prev_amt_yi:.2f}亿`，量比 `{vr:.2f}x`）。",
        "",
    )


def run_guardian_tick(ops: OpsDB | None = None, now: datetime | None = None) -> list[dict[str, str]]:
    """Single lightweight scan of OPEN positions + custom price_alerts + watchlist target dip-buy prices."""
    ops = ops or OpsDB()
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")

    pos_df = ops.query_df("SELECT * FROM positions WHERE status = 'OPEN'")
    alerts_df = ops.list_price_alerts(active_only=True)
    wl_df = ops.list_watchlist()
    wl_targets = (
        wl_df[wl_df["target_buy_px"].notna() & (wl_df["target_buy_px"] > 0)]
        if (not wl_df.empty and "target_buy_px" in wl_df.columns)
        else pd.DataFrame()
    )

    codes = list(
        dict.fromkeys(
            (pos_df["code"].astype(str).tolist() if not pos_df.empty else [])
            + (alerts_df["code"].astype(str).tolist() if not alerts_df.empty else [])
            + (wl_targets["code"].astype(str).tolist() if not wl_targets.empty else [])
        )
    )
    if not codes:
        return []

    quotes = fetch_auction_batch(codes)
    if quotes.empty or "code" not in quotes.columns:
        return []
    qmap = quotes.set_index("code").to_dict("index")
    triggered: list[dict[str, str]] = []

    def _emit(code: str, alert_key: str, title: str, md: str, color: str = "red") -> bool:
        sig = (today, code, alert_key)
        if sig in _SENT_ALERTS:
            return False
        persist_k = f"guardian_sent:{today}:{code}:{alert_key}"
        if ops.get_setting(persist_k, ""):
            _SENT_ALERTS.add(sig)
            return False
        _SENT_ALERTS.add(sig)
        try:
            ops.set_setting(persist_k, now.strftime("%H:%M:%S"))
        except Exception:
            pass
        send_feishu_card(title, md, header_color=color)
        triggered.append({"code": code, "key": alert_key, "title": title})
        return True

    # Identify positions that are 100% bought today (T+1 locked: cannot sell until next trading day)
    t1_locked_codes: set[str] = set()
    if not pos_df.empty and "entry_date" in pos_df.columns:
        for code_k, grp in pos_df.groupby(pos_df["code"].astype(str)):
            edates = [str(x or "")[:10] for x in grp["entry_date"].tolist()]
            if edates and all(ed == today for ed in edates):
                t1_locked_codes.add(str(code_k))

    # 1. Monitor custom user-configured price_alerts (suppress BUY_DIP/BREAKOUT alerts during daily sell-only lock!)
    locked_today_early, _ = is_daily_sell_only_locked(ops=ops, today=today)
    for _, al in alerts_df.iterrows():
        aid = int(al["alert_id"])
        c = str(al["code"])
        q = qmap.get(c)
        if not q:
            continue
        last_px = float(q.get("last_px") or q.get("open_px") or 0.0)
        pre_c = float(q.get("pre_close") or 0.0)
        tpx = float(al["trigger_px"])
        dire = str(al["direction"]).upper()
        if last_px <= 0 or tpx <= 0 or pd.isna(last_px):
            continue
        hit = (dire == "LTE" and last_px <= tpx) or (dire == "GTE" and last_px >= tpx)
        if not hit:
            continue

        atype = str(al.get("alert_type") or "CUSTOM").upper()
        if locked_today_early and atype in ("BUY_DIP", "BREAKOUT"):
            continue

        chg_pct = ((last_px / pre_c) - 1.0) * 100.0 if pre_c > 0 else 0.0
        nm = str(al.get("name") or q.get("name") or c)
        act_txt = str(al.get("action_text") or "请按既定交易纪律执行")
        if atype == "BUY_DIP":
            icon, color, verb = "💰", "green", "回踩触及目标低吸位"
        elif atype == "BREAKOUT":
            icon, color, verb = "🚀", "green", "突破右侧确认观察位"
        elif atype in ("STOP_LOSS", "REDUCE") or dire == "LTE":
            icon, color, verb = "🚨", "red", "跌破/触及下方警戒位"
        elif atype in ("TAKE_PROFIT", "PROFIT"):
            icon, color, verb = "🎯", "green", "突破/触及上方止盈位"
        else:
            icon, color, verb = "🔔", "orange", "触及预设监控价位"

        is_sell_alert = atype in ("STOP_LOSS", "REDUCE", "TAKE_PROFIT", "PROFIT")
        defer_for_t1 = is_sell_alert and (c in t1_locked_codes)
        t1_note = (
            f"\n- ⚠️ **T+1 锁仓自动顺延**：该股为今日（`{today}`）新建仓，今日无法卖出；"
            f"本提醒今日仅预警一次并保持 **`ACTIVE`**，下交易日开盘竞价自动继续生效！"
            if defer_for_t1
            else ""
        )

        sent = _emit(
            c,
            f"CUSTOM_ALERT_{aid}",
            f"{icon} 价格触发提醒 · {c} {nm}",
            f"**现价**：**`{last_px:.2f}` 元**（今日 `{chg_pct:+.2f}%`），已{verb} **`{tpx:.2f}` 元**！\n"
            f"- **预设指令**：**{act_txt}**\n"
            f"- **触发时间**：`{now.strftime('%H:%M:%S')}`（提醒编号 `#{aid}`）{t1_note}",
            color=color,
        )
        if sent and int(al.get("one_shot") or 1) == 1 and not defer_for_t1:
            ops.mark_price_alert_triggered(aid)

    # 2. Monitor OPEN positions built-in guardrails
    for _, p in pos_df.iterrows():
        c = str(p["code"])
        q = qmap.get(c)
        if not q:
            continue
        last_px = float(q.get("last_px") or 0.0)
        high_px = float(q.get("high_px") or last_px)
        pre_c = float(q.get("pre_close") or 0.0)
        entry_px = float(p.get("entry_price") or 0.0)
        if last_px <= 0 or pre_c <= 0 or entry_px <= 0 or pd.isna(last_px):
            continue
        chg_pct = (last_px / pre_c - 1.0) * 100.0
        pnl_pct = (last_px / entry_px - 1.0) * 100.0
        nm = str(p.get("name") or q.get("name") or c)
        track = str(p.get("track") or "TRACK1_SIM")

        if track == "LONG_CORE":
            if pnl_pct <= -18.0:
                _emit(
                    c,
                    "LONG_DD_18",
                    f"⚠️ 长线底仓深度回撤提醒 · {c} {nm}",
                    f"现价 **`{last_px:.2f}`**（今日 `{chg_pct:+.2f}%`｜相对成本 `{entry_px:.2f}` 浮盈 **`{pnl_pct:+.1f}%`**）。\n"
                    f"已触发长线 -18% 基本面复核线，请核查财报与公告逻辑（不按短线 MA5 盲砍）。",
                    color="orange",
                )
            continue

        if track == "TRACK3_REVERSAL":
            # 8-year 25k backtest proved tight -4%/-7% intraday stops whipsaw Track 3 out at panic trough!
            # Only catastrophe -15% alert + >=+10% upside harvest alert.
            if pnl_pct <= -15.0:
                _emit(
                    c,
                    "T3_CATASTROPHE_15",
                    f"🚨 轨三反转黑天鹅止损警报 · {c} {nm}",
                    f"现价 **`{last_px:.2f}`**（相对成本 `{entry_px:.2f}` 浮盈 **`{pnl_pct:+.1f}%`**），已触及 -15% 极端风控线！",
                    color="red",
                )
            elif pnl_pct >= 10.0:
                _emit(
                    c,
                    "T3_HARVEST_10",
                    f"🎯 轨三反转波段达到 +10% 收割区 · {c} {nm}",
                    f"现价 **`{last_px:.2f}`**（今日 `{chg_pct:+.2f}%`｜浮盈 **`{pnl_pct:+.1f}%`**），可结合分时承接考虑分批兑现或守满 5 交易日！",
                    color="green",
                )
            continue

        if track == "TRACK5_QUIET_TREND":
            # 7-year ablation proved tight -4%/-7% stops destroy Track-5 edge; enforce wide -10% stop & +15% harvest!
            if pnl_pct <= -10.0:
                _emit(
                    c,
                    "T5_HARD_STOP_10",
                    f"🚨 轨五低波趋势触发 -10% 硬止损 · {c} {nm}",
                    f"现价 **`{last_px:.2f}`**（相对成本 `{entry_px:.2f}` 浮盈 **`{pnl_pct:+.1f}%`**），已触及轨五 -10% 宽止损红线，请果断离场！",
                    color="red",
                )
            elif pnl_pct >= 15.0:
                _emit(
                    c,
                    "T5_HARVEST_15",
                    f"🎯 轨五低波趋势达到 +15% 兑现区 · {c} {nm}",
                    f"现价 **`{last_px:.2f}`**（今日 `{chg_pct:+.2f}%`｜浮盈 **`{pnl_pct:+.1f}%`**），可分批兑现或沿 MA20 移动止盈。",
                    color="green",
                )
            continue

        # Intraday abnormal independent crash detector (suspected undisclosed black-swan / insider leak!)
        # Triggers when holding drops <= -6.0% with projected volume ratio >= 1.8x AND lags its Shenwan industry by >= 5.0pt
        if chg_pct <= -6.0:
            try:
                cur_amt_yi_c = float(q.get("auc_amt_yi") or 0.0)
                proj_yi_c, mins_c = estimate_intraday_volume_projection(cur_amt_yi_c, now)
                prev_amt_c = 0.0
                ind_c = ""
                wh_c = DuckDBWarehouse()
                if wh_c.has_table("daily_bars"):
                    bc = wh_c.query(
                        "SELECT amount, industry FROM daily_bars WHERE code = ? AND trade_date < ? ORDER BY trade_date DESC LIMIT 1",
                        [c, today],
                    )
                    if not bc.empty:
                        prev_amt_c = float(bc["amount"].iloc[0] or 0.0) / 1e8
                        ind_c = str(bc["industry"].iloc[0] or "")
                vr_c = (proj_yi_c / prev_amt_c) if (proj_yi_c and prev_amt_c > 0) else 0.0
                ind_avg_c: float | None = None
                if vr_c >= 1.80 and ind_c:
                    from src.bot.quant_tools import _get_live_market_snapshot_bundle

                    snap_c, _, _, _ = _get_live_market_snapshot_bundle(force_fresh=False)
                    if snap_c is not None and not snap_c.empty and "industry" in snap_c.columns:
                        sub_i = snap_c[snap_c["industry"] == ind_c]
                        if not sub_i.empty:
                            ind_avg_c = float(pd.to_numeric(sub_i["pct"], errors="coerce").mean())
                if vr_c >= 1.80 and (ind_avg_c is None or (ind_avg_c - chg_pct) >= 5.0):
                    lag_s = f"（申万[{ind_c}]均涨 `{ind_avg_c:+.2f}%`，个股独立跑输 **`{ind_avg_c - chg_pct:.1f}` 个百分点**）" if ind_avg_c is not None else ""
                    _emit(
                        c,
                        "SUSPECTED_BLACK_SWAN_CRASH",
                        f"🚨 疑似未披露重大利空/资金抢跑警报 · {c} {nm}",
                        f"现价 **`{last_px:.2f}`**（今日 **`{chg_pct:+.2f}%`**｜折算量比 **`{vr_c:.2f}x`**）{lag_s}。\n"
                        f"⚠️ **A 股黑天鹅硬纪律**：板块平稳但个股放巨量独立闪崩，第一假设为**存在未披露重大利空或知情资金抢跑**！\n"
                        f"- **严禁**自我安慰“利空已出尽/错杀”或“明天大概率反抽”；\n"
                        f"- **严禁**任何形式的下跌补仓摊平；\n"
                        f"- 若今日可卖请果断离场，若 T+1 锁仓请提前按“防范次日一字跌停”做好 09:15 抢跑预案！",
                        color="red",
                    )
            except Exception as crash_exc:
                log.debug("Abnormal crash check skipped for %s: %s", c, crash_exc)

        # Short-term relay / capacity positions (TRACK1 / TRACK2 / SIM)
        if chg_pct <= -9.5:
            _emit(
                c,
                "NEAR_LIMIT_DOWN",
                f"🔴 持仓逼近跌停警报 · {c} {nm}",
                f"现价 **`{last_px:.2f}`**（今日 **`{chg_pct:+.2f}%`**｜持仓浮盈 `{pnl_pct:+.1f}%`）。\n"
                f"若封死跌停切勿盲目补仓，按纪律做好流动性风控或晚间隔夜挂单准备！",
                color="red",
            )
        elif chg_pct <= -4.0:
            cur_amt_yi = float(q.get("auc_amt_yi") or 0.0)
            vol_note, vol_tag = _format_intraday_drop_vol_note(c, cur_amt_yi, today, now)
            if track == "SHORT_SWING":
                # SHORT_SWING follows user's custom stop-loss + volume-price logic (NOT mechanical limit-up -4% rule!)
                c_sl = (
                    alerts_df[(alerts_df["code"] == c) & (alerts_df["direction"] == "LTE")]
                    if not alerts_df.empty
                    else pd.DataFrame()
                )
                sl_px_s = f"`{float(c_sl['trigger_px'].max()):.2f}元`" if not c_sl.empty else "已设硬止损线"
                if vol_tag == "【放量高危】":
                    _emit(
                        c,
                        "INTRADAY_DROP_4",
                        f"🚨 短线波段放量急跌预警{vol_tag} · {c} {nm}",
                        f"现价 **`{last_px:.2f}`**（今日 **`{chg_pct:+.2f}%`**｜相对成本 `{entry_px:.2f}` 浮盈 `{pnl_pct:+.1f}%`）。{vol_note}\n"
                        f"**短线波段风控提醒**：虽不机械套用连板 -4% 规则，但当前已出现**放量杀跌**（原设价格止损 {sl_px_s}），"
                        f"若反弹逻辑已证伪建议主动逻辑止损离场，严禁下跌补仓摊平！",
                        color="red",
                    )
                else:
                    _emit(
                        c,
                        "INTRADAY_DROP_4",
                        f"⚠️ 短线波段盘中回撤提醒 · {c} {nm}",
                        f"现价 **`{last_px:.2f}`**（今日 **`{chg_pct:+.2f}%`**｜相对成本 `{entry_px:.2f}` 浮盈 `{pnl_pct:+.1f}%`）。{vol_note}\n"
                        f"**短线波段说明**：不机械套用连板 5 分钟 -4% 强砍规则，请紧盯分时均线与预设硬止损位（{sl_px_s}），破线无条件离场、严禁补仓。",
                        color="orange",
                    )
            else:
                _emit(
                    c,
                    "INTRADAY_DROP_4",
                    f"🚨 持仓盘中急跌风控预警{vol_tag} · {c} {nm}",
                    f"现价 **`{last_px:.2f}`**（今日 **`{chg_pct:+.2f}%`**｜相对成本 `{entry_px:.2f}` 浮盈 `{pnl_pct:+.1f}%`）。{vol_note}\n"
                    f"**短线纪律提醒**：开盘/盘中急跌 `<= -4%` 若 5 分钟内无法快速翻红承接，请果断按纪律减仓或止损，严禁硬扛大面！",
                    color="red",
                )
        elif pnl_pct <= -7.0:
            _emit(
                c,
                "HARD_STOP_7",
                f"🚨 持仓触及 -7% 硬止损线 · {c} {nm}",
                f"现价 **`{last_px:.2f}`**（成本 `{entry_px:.2f}`｜当前浮盈 **`{pnl_pct:+.1f}%`**）。\n"
                f"已触及短线硬止损红线，请严格执行风控离场，严禁下跌补仓摊低成本！",
                color="red",
            )
        # Upside profit-lock guardrail: hit limit-up then opened (炸板) or high-to-last drop >= 4% while profitable
        if high_px > 0 and pre_c > 0 and ((high_px / pre_c - 1.0) * 100.0 >= 9.6) and (chg_pct <= 7.5):
            _emit(
                c,
                "LIMIT_UP_BROKEN",
                f"⚠️ 持仓炸板预警 · {c} {nm}",
                f"日内曾触及涨停 `{high_px:.2f}`，现回落至 **`{last_px:.2f}`**（`{chg_pct:+.2f}%`｜浮盈 `{pnl_pct:+.1f}%`）。若 10 分钟无法回封，建议果断兑现利润！",
                color="orange",
            )

    # 3. Monitor watchlist target dip-buy prices (suppressed during daily sell-only lock; Track-4 active intraday buy push retired as 0-weight gauge)
    locked_today, _ = is_daily_sell_only_locked(ops=ops, today=today)
    if not locked_today:
        for _, w in wl_targets.iterrows():
            c = str(w["code"])
            q = qmap.get(c)
            if not q:
                continue
            last_px = float(q.get("last_px") or 0.0)
            pre_c = float(q.get("pre_close") or 0.0)
            target_px = float(w["target_buy_px"])
            if last_px > 0 and last_px <= target_px:
                chg_pct = ((last_px / pre_c - 1.0) * 100.0) if pre_c > 0 else 0.0
                nm = str(w.get("name") or q.get("name") or c)
                b_cn = "🏛️长线底仓" if str(w.get("bucket")).upper() == "LONG" else "🔥短线自选"
                _emit(
                    c,
                    "TARGET_BUY_HIT",
                    f"🎯 自选标的价格到位提醒 · {c} {nm}",
                    f"[{b_cn}] 现价 **`{last_px:.2f}`**（今日 `{chg_pct:+.2f}%`）已触及你设定的目标低吸价 **`{target_px:.2f} 元`**！\n"
                    f"备注：{w.get('note') or '分批观察建仓'}（下单前请核对实时分时与大盘情绪，长线切忌一次性满仓）。",
                    color="green",
                )

    return triggered


def sweep_holdings_negative_announcements(
    ops: OpsDB | None = None,
    now: datetime | None = None,
    slot_label: str = "晚间巡检",
) -> list[str]:
    """24h black-swan announcement sentinel (08:35 / 20:15 / 22:30):
    Sweeps live Eastmoney announcements for ALL OPEN positions + user watchlist,
    persists into parquet warehouse, and immediately pushes a standalone RED Feishu alert
    on any brand-new is_neg_veto=1 filing (never misses 19:52-style surprise filings!).
    """
    from src.collectors.em_announcements import fetch_announcements_for_codes
    from src.infra.storage import write_partitioned_by_year

    ops = ops or OpsDB()
    wh = DuckDBWarehouse()
    now = now or datetime.now()
    since_48h = (now - pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    pos_df = ops.query_df("SELECT code, name, shares, entry_price FROM positions WHERE status = 'OPEN'")
    wl_df = ops.list_watchlist()
    pos_codes = set(pos_df["code"].astype(str).tolist()) if not pos_df.empty else set()
    wl_codes = set(wl_df["code"].astype(str).tolist()) if not wl_df.empty else set()
    scan_codes = sorted(pos_codes | wl_codes)
    if not scan_codes:
        return []

    idx_df = wh.query("SELECT trade_date FROM index_bars WHERE index_key='sh_main' ORDER BY trade_date") if wh.has_table("index_bars") else None
    sh_dates = idx_df["trade_date"].tolist() if idx_df is not None and not idx_df.empty else None
    ann = fetch_announcements_for_codes(scan_codes, trading_dates=sh_dates, workers=4, page_size=15)
    if ann is None or ann.empty:
        return []

    try:
        write_partitioned_by_year(ann, "announcements", date_col="effective_trade_date", dedup_keys=["ann_id"])
    except Exception as exc:
        log.debug("Holding sentinel parquet persist skipped: %s", exc)

    neg_df = ann[(ann["publish_ts"].str[:10] >= since_48h) & (ann["is_neg_veto"] == 1)]
    if neg_df.empty:
        return []

    name_map: dict[str, str] = {}
    if not pos_df.empty:
        name_map.update(dict(zip(pos_df["code"].astype(str), pos_df["name"].astype(str))))
    if not wl_df.empty:
        for _, wr in wl_df.iterrows():
            name_map.setdefault(str(wr["code"]), str(wr.get("name") or wr["code"]))

    hold_lines: list[str] = []
    wl_lines: list[str] = []
    sent_ids: list[str] = []
    for _, r in neg_df.iterrows():
        aid = str(r.get("ann_id") or "")
        if aid and ops.get_setting(f"holding_neg_sent:{aid}", ""):
            continue
        c = str(r["code"])
        nm = name_map.get(c, c)
        line = f"- **`{c}` {nm}** `[{str(r['publish_ts'])[:16]}]`：{r['title']}"
        if c in pos_codes:
            hold_lines.append(line)
        elif c in wl_codes:
            wl_lines.append(line)
        if aid:
            sent_ids.append(aid)

    alerted: list[str] = []
    if hold_lines:
        md = (
            f"**{slot_label}（{now.strftime('%Y-%m-%d %H:%M')}）捕获以下 `OPEN 持仓` 重大负面公告：**\n"
            + "\n".join(hold_lines[:8])
            + "\n\n🚨 **紧急风控预案**：\n"
            + "- 若属立案调查/监管处罚/退市风险/违规担保，**严禁补仓、严禁幻想反抽**；\n"
            + "- 防范下一交易日一字跌停锁死流动性，请提前评估 **09:15 集合竞价第一时间按跌停价挂单抢跑**。"
        )
        if send_feishu_card(f"🚨 持仓突发重大利空警报（{slot_label}）", md, header_color="red"):
            alerted.append(f"HOLDINGS_NEG:{len(hold_lines)}")

    if wl_lines:
        md_w = (
            f"**{slot_label}（{now.strftime('%Y-%m-%d %H:%M')}）捕获以下自选池负面排雷公告（次日禁买）：**\n"
            + "\n".join(wl_lines[:8])
        )
        if send_feishu_card(f"⚠️ 自选池负面排雷警报（{slot_label}）", md_w, header_color="orange"):
            alerted.append(f"WATCHLIST_NEG:{len(wl_lines)}")

    if alerted:
        ts_now = now.strftime("%Y-%m-%d %H:%M:%S")
        for aid in sent_ids:
            try:
                ops.set_setting(f"holding_neg_sent:{aid}", ts_now)
            except Exception:
                pass
    return alerted


def _job_already_ran_today(ops: OpsDB, job_name: str, today: str) -> bool:
    """Check whether `job_name` already succeeded cleanly (non-degraded, non-empty) for `trade_date == today`.
    Prevents morning catch-up (`trade_date=T-1`) or degraded/0-limit-up poison runs from blocking today's slot!
    """
    df = ops.query_df(
        """
        SELECT 1 FROM job_runs
        WHERE job_name = ? AND trade_date = ? AND status = 'OK'
          AND COALESCE(degraded, 0) = 0
          AND COALESCE(message, '') != '0 limit-ups'
        LIMIT 1
        """,
        (job_name, today),
    )
    return not df.empty


def run_scheduler_tick(now: datetime | None = None, ops: OpsDB | None = None) -> list[str]:
    """Run due weekday scheduled jobs & holding check-ins inside the bot process (holiday-safe, lock-safe, retry-safe)."""
    now = now or datetime.now()
    if now.weekday() >= 5:
        return []
    ops = ops or OpsDB()
    today = now.strftime("%Y-%m-%d")
    hhmmss = now.strftime("%H:%M:%S")
    executed: list[str] = []

    if hhmmss >= "09:16:00" and not is_today_a_share_trading_day(now):
        return []

    if _RAN_SLOTS and any(d != today for d, _ in _RAN_SLOTS):
        _RAN_SLOTS.clear()
        _SLOT_FAIL_COUNTS.clear()
        _SLOT_LAST_FAIL_TS.clear()
        _SLOT_LOCK_LOG_TS.clear()

    def _once(slot_key: str, fn: Any, use_job_lock: bool = False) -> None:
        if _slot_already_done(ops, today, slot_key):
            return
        fail_key = (today, slot_key)
        if _SLOT_FAIL_COUNTS.get(fail_key, 0) >= 3:
            return
        last_fail = _SLOT_LAST_FAIL_TS.get(fail_key, 0.0)
        if last_fail and (time.time() - last_fail) < 120.0:
            return
        if use_job_lock:
            if not JOB_EXEC_LOCK.acquire(blocking=False):
                now_ts_log = time.time()
                if now_ts_log - _SLOT_LOCK_LOG_TS.get(fail_key, 0.0) >= 180.0:
                    _SLOT_LOCK_LOG_TS[fail_key] = now_ts_log
                    log.info("Built-in scheduler waiting for [%s] because another job holds JOB_EXEC_LOCK", slot_key)
                return
        try:
            fn()
            # Mark done ONLY after success so transient network errors can auto-retry up to 3 times!
            _mark_slot_done(ops, today, slot_key)
            executed.append(slot_key)
            log.info("Built-in scheduler executed slot [%s] at %s", slot_key, hhmmss)
        except Exception as exc:
            _SLOT_FAIL_COUNTS[fail_key] = _SLOT_FAIL_COUNTS.get(fail_key, 0) + 1
            _SLOT_LAST_FAIL_TS[fail_key] = time.time()
            log.warning(
                "Built-in scheduler slot [%s] failed (attempt %d/3, 120s backoff): %s",
                slot_key,
                _SLOT_FAIL_COUNTS[fail_key],
                exc,
            )
        finally:
            if use_job_lock:
                JOB_EXEC_LOCK.release()

    if "08:35:00" <= hhmmss <= "08:44:30":
        _once("holdings_ann_premarket_0835", lambda: sweep_holdings_negative_announcements(ops=ops, now=now, slot_label="08:35 盘前补漏"))

    if "08:45:00" <= hhmmss <= "09:10:00" and not _job_already_ran_today(ops, "pre_market", today):
        from src.jobs.job_pre_market import run_pre_market

        _once("pre_market", lambda: run_pre_market(today), use_job_lock=True)

    if "09:25:15" <= hhmmss <= "09:28:30" and not _job_already_ran_today(ops, "auction_0925", today):
        from src.jobs.job_auction_0925 import run_auction_0925
        from src.jobs.job_pre_market import run_pre_market

        def _do_auc() -> None:
            if not _job_already_ran_today(ops, "pre_market", today):
                run_pre_market(today)
            # Keep job_auction_0925 pure (<2s) & silent here; _sched_loop merges results into 1 morning card at 09:26!
            run_auction_0925(trade_date=today, push_feishu=False)

        _once("auction_0925", _do_auc, use_job_lock=True)

    def _send_morning_strict() -> None:
        if not send_morning_combined_card(ops=ops, now=now):
            raise RuntimeError("morning combined card send returned False")

    def _send_preclose_strict() -> None:
        built = build_holdings_brief_markdown("PRE_CLOSE", ops=ops, now=now)
        if not built:
            # Intentional silence when flat or all positions are T+1 locked today
            return
        title_p, color_p, md_p = built
        if not send_feishu_card(title_p, md_p, header_color=color_p):
            raise RuntimeError("preclose 14:45 decision card send returned False")

    # Wait for auction_0925 to complete cleanly (or fallback after 09:28:40) so a retrying auction never gets swallowed!
    if "09:26:15" <= hhmmss <= "09:34:00" and (_job_already_ran_today(ops, "auction_0925", today) or hhmmss >= "09:28:40"):
        _once("holdings_open", _send_morning_strict)

    # NOTE (P0 Red-Team Audit):
    # - 09:40 & 10:05 intraday breakout radars RETIRED (7-year 4,423-trade backtest proved negative expectancy -0.83%, lose 6 of 10).
    # - 11:31 midday routine card SILENCED (30s/90s intraday guardian already fires immediately on real risk/alerts).
    # - 14:45 pre-close 3-line decision card KEPT (silent when flat/all T+1 locked; mandatory whenever today-sellable positions exist).
    if "14:45:00" <= hhmmss <= "14:52:00":
        _once("holdings_preclose", _send_preclose_strict)

    if "15:35:00" <= hhmmss <= "16:15:00" and not _job_already_ran_today(ops, "post_close", today):
        from src.jobs.job_post_close import run_post_close

        _once("post_close", lambda: run_post_close(trade_date=today), use_job_lock=True)

    if "18:15:00" <= hhmmss <= "19:00:00" and not _job_already_ran_today(ops, "evening_enrich", today):
        from src.jobs.job_evening_enrich import run_evening_enrich

        _once("evening_enrich", lambda: run_evening_enrich(trade_date=today), use_job_lock=True)

    if "20:15:00" <= hhmmss <= "20:55:00":
        _once("holdings_ann_evening_2015", lambda: sweep_holdings_negative_announcements(ops=ops, now=now, slot_label="20:15 晚间高峰巡检"))

    if "22:30:00" <= hhmmss <= "23:15:00":
        _once("holdings_ann_night_2230", lambda: sweep_holdings_negative_announcements(ops=ops, now=now, slot_label="22:30 晚间终扫"))

    return executed


def start_intraday_guardian() -> None:
    """Start full-session intraday guardian + built-in weekday job scheduler + crisis monitor inside Feishu bot (idempotent)."""
    global _GUARDIAN_STARTED, _SCHEDULER_STARTED, _CRISIS_STARTED
    with _GUARDIAN_LOCK:
        if not _GUARDIAN_STARTED:
            _GUARDIAN_STARTED = True

            def _guardian_loop() -> None:
                log.info("Intraday guardian watchdog started (09:25-10:00 & 14:35-14:58 every 30s; mid-session every 90s; holiday & restart safe).")
                while True:
                    try:
                        now = datetime.now()
                        today = now.strftime("%Y-%m-%d")
                        if _SENT_ALERTS and any(x[0] != today for x in _SENT_ALERTS):
                            _SENT_ALERTS.clear()
                        active, sleep_s = _in_guardian_window(now)
                        if active and is_today_a_share_trading_day(now):
                            run_guardian_tick(now=now)
                        time.sleep(sleep_s)
                    except Exception as exc:
                        log.warning("Intraday guardian tick error: %s", exc)
                        time.sleep(60)

            threading.Thread(target=_guardian_loop, daemon=True).start()

        if not _SCHEDULER_STARTED:
            _SCHEDULER_STARTED = True

            def _sched_loop() -> None:
                log.info("Built-in weekday scheduler started (08:35 ann / 08:45 pre_market / 09:25 auction / 09:26 open brief / 14:45 preclose decision / 15:35 post_close / 18:15 evening / 20:15&22:30 ann).")
                while True:
                    try:
                        run_scheduler_tick()
                    except Exception as exc:
                        log.warning("Built-in scheduler tick error: %s", exc)
                    time.sleep(25)

            threading.Thread(target=_sched_loop, daemon=True).start()

        if not _CRISIS_STARTED:
            _CRISIS_STARTED = True

            def _crisis_loop() -> None:
                from src.bot.crisis_monitor import run_crisis_monitor_tick

                log.info("Crisis stock real-time monitor started (08:00-23:30 announcements/news + 09:15-15:02 L1 limit-down seal & open-board watchdog).")
                while True:
                    try:
                        now = datetime.now()
                        hhmm = now.strftime("%H:%M")
                        if "08:00" <= hhmm <= "23:30":
                            run_crisis_monitor_tick(now=now)
                        if now.weekday() < 5 and ("09:05" <= hhmm <= "10:00" or "14:30" <= hhmm <= "15:02"):
                            time.sleep(30)
                        elif now.weekday() < 5 and ("10:00" < hhmm <= "11:32" or "12:58" <= hhmm < "14:30" or "15:02" < hhmm <= "16:10"):
                            time.sleep(60)
                        elif "08:00" <= hhmm <= "23:30":
                            time.sleep(120)
                        else:
                            time.sleep(300)
                    except Exception as exc:
                        log.warning("Crisis monitor tick error: %s", exc)
                        time.sleep(60)

            threading.Thread(target=_crisis_loop, daemon=True).start()
