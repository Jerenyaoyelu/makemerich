from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import pandas as pd


def count_trading_days_held(entry_dt_str: str, now: datetime | None = None) -> int:
    """Count actual A-share trading days elapsed strictly AFTER entry_date (excluding weekends/holidays).
    Uses local `index_bars` calendar when available, with a weekday-only fallback.
    """
    if not entry_dt_str:
        return 0
    now = now or datetime.now()
    entry_ymd = str(entry_dt_str)[:10]
    today_ymd = now.strftime("%Y-%m-%d")
    if entry_ymd >= today_ymd:
        return 0
    try:
        from src.infra.storage import DuckDBWarehouse

        wh = DuckDBWarehouse()
        if wh.has_table("index_bars"):
            df = wh.query(
                "SELECT DISTINCT trade_date FROM index_bars WHERE index_key = 'sh_main' AND trade_date > ? AND trade_date <= ? ORDER BY trade_date",
                [entry_ymd, today_ymd],
            )
            dates = set(df["trade_date"].astype(str).tolist()) if not df.empty else set()
            # Pre-09:25 on today_ymd: today's trading session hasn't opened yet, so never count today_ymd
            if now.strftime("%H:%M") < "09:25":
                dates.discard(today_ymd)
            # During an actual active A-share trading day (>= 09:25, holiday-safe!), include today if not yet in index_bars
            if now.weekday() < 5 and now.strftime("%H:%M") >= "09:25" and today_ymd > entry_ymd and today_ymd not in dates:
                is_open_today = True
                try:
                    mx_df = wh.query("SELECT MAX(trade_date) AS d FROM index_bars WHERE index_key = 'sh_main'")
                    max_idx_d = str(mx_df["d"].iloc[0]) if not mx_df.empty and pd.notna(mx_df["d"].iloc[0]) else ""
                    if max_idx_d and today_ymd <= max_idx_d:
                        # Historical calendar already covers today_ymd -> absent from index_bars means public holiday!
                        is_open_today = False
                    elif today_ymd == datetime.now().strftime("%Y-%m-%d"):
                        from src.bot.live_guardian import is_today_a_share_trading_day

                        is_open_today = bool(is_today_a_share_trading_day(now))
                except Exception:
                    pass
                if is_open_today:
                    dates.add(today_ymd)
            return len(dates)
    except Exception:
        pass
    try:
        d0 = datetime.strptime(entry_ymd, "%Y-%m-%d").date()
        d1 = now.date()
        cnt = 0
        cur = d0 + timedelta(days=1)
        while cur <= d1:
            if cur.weekday() < 5:
                cnt += 1
            cur += timedelta(days=1)
        return cnt
    except Exception:
        return 0


@dataclass
class ExitAdvice:
    code: str
    action: str  # LOCK_LIMIT_UP / HOLD / SELL_OPEN / SELL_INTRADAY_WEAK / OVERNIGHT_LIMIT_DOWN_QUEUE
    urgency: str  # LOW / MEDIUM / HIGH / CRITICAL
    reason: str


def evaluate_live_position_exit(
    pos: dict[str, Any],
    latest_bar: dict[str, Any],
    ma5: float | None = None,
    vwap: float | None = None,
    vol_ratio: float | None = None,
    now: datetime | None = None,
) -> ExitAdvice:
    """Monster-stock dedicated exit discipline (strictly separated from +8%/+12% trend caps!).
    Rules:
      1. Closed limit-up today -> LOCK_LIMIT_UP (unconditional hold, ride the fat right tail!)
      2. Closed limit-down today -> OVERNIGHT_LIMIT_DOWN_QUEUE (queue overnight limit-down sell)
      3. Track 1 broke limit-up -> next morning hard exit discipline (open <= -4% or fail to break prev high)
      4. Track 2 below MA5 -> SELL_OPEN next morning
    """
    code = str(pos["code"])
    track = str(pos.get("track", "TRACK1_RELAY"))
    entry_px = float(pos["entry_price"])
    close_px = float(latest_bar.get("close_raw", 0.0))
    is_lu = int(latest_bar.get("is_limit_up", 0))
    is_ld = int(latest_bar.get("is_limit_down", 0))
    pnl = (close_px / entry_px - 1.0) * 100.0 if entry_px > 0 and close_px > 0 else 0.0

    if is_lu == 1:
        return ExitAdvice(
            code=code,
            action="LOCK_LIMIT_UP",
            urgency="LOW",
            reason=f"收盘封死涨停(浮盈{pnl:+.1f}%)→无条件锁仓，严禁+8%/+12%提前卖飞右尾",
        )

    if is_ld == 1:
        return ExitAdvice(
            code=code,
            action="OVERNIGHT_LIMIT_DOWN_QUEUE",
            urgency="CRITICAL",
            reason=f"跌停封死(浮盈{pnl:+.1f}%)→20:00清算后立即挂隔夜跌停单；次日9:25若封单骤减>70%翘板则反抽减仓",
        )

    if track == "LONG_CORE":
        if round(pnl, 4) <= -18.0:
            return ExitAdvice(
                code=code,
                action="REVIEW_FUNDAMENTALS",
                urgency="MEDIUM",
                reason=f"长线底仓回撤较深(浮盈{pnl:+.1f}%)→触发估值与基本面复核（核查业绩增速/PB锚与公告，勿按短线MA5盲砍）",
            )
        return ExitAdvice(
            code=code,
            action="HOLD_LONG",
            urgency="LOW",
            reason=f"长线底仓持有中(浮盈{pnl:+.1f}%)→按估值安全边际与财报逻辑管理，不适用短线MA5/-7%止损",
        )

    if track == "TRACK3_REVERSAL":
        # 8-year 25k portfolio backtest proved tight MA5 / -7%/-8% stops whipsaw out at trough!
        # Only -15% catastrophe stop + 5-trading-day time-stop exit.
        if round(pnl, 4) <= -15.0:
            return ExitAdvice(
                code=code,
                action="SELL_OPEN",
                urgency="HIGH",
                reason=f"轨三冰点反转触发极端黑天鹅保护(浮盈{pnl:+.1f}%<=-15%)→风控离场",
            )
        entry_dt_str = str(pos.get("entry_date") or "")[:10]
        hold_note = ""
        if entry_dt_str:
            td_held = count_trading_days_held(entry_dt_str, now=now)
            if td_held >= 5:
                return ExitAdvice(
                    code=code,
                    action="SELL_TIME_STOP",
                    urgency="MEDIUM",
                    reason=f"轨三反转已满{td_held}个交易日时间窗(浮盈{pnl:+.1f}%)→按8年实证纪律收盘/反抽兑现离场",
                )
            hold_note = f"（已持{td_held}个交易日，5交易日满窗兑现）"
        return ExitAdvice(
            code=code,
            action="HOLD_SWING",
            reason=f"轨三冰点反转持有期(浮盈{pnl:+.1f}%){hold_note}→禁止用MA5/-7%洗盘止损，耐心持有至T+5反抽兑现",
            urgency="LOW",
        )

    if track == "SHORT_SWING":
        # Non-limit-up short swing / trial trade: follow user's custom stop/take-profit alerts & trading-day window
        if round(pnl, 4) <= -5.0:
            return ExitAdvice(
                code=code,
                action="SELL_STOP_LOSS",
                urgency="HIGH",
                reason=f"短线波段触发硬防守(浮盈{pnl:+.1f}%<=-5%)→按纪律止损离场，严禁拖成被迫长线",
            )
        entry_dt_str = str(pos.get("entry_date") or "")[:10]
        if entry_dt_str:
            td_held = count_trading_days_held(entry_dt_str, now=now)
            if td_held >= 3:
                above_vwap = bool(vwap and vwap > 0 and close_px >= vwap)
                above_ma5 = bool(ma5 and ma5 > 0 and close_px >= ma5)
                is_shrinking_weak = vol_ratio is not None and vol_ratio < 0.80 and pnl < 0.0
                # Profitable positions (>=0%) keep objective grace window; underwater positions only get
                # a day-3 grace when genuinely holding above VWAP+MA5 without shrinking volume.
                # Once held >=4 trading days and STILL underwater, enforce SELL_TIME_STOP consistently!
                allow_grace = (pnl >= 0.0) or (td_held == 3 and above_vwap and above_ma5 and not is_shrinking_weak)
                if allow_grace:
                    return ExitAdvice(
                        code=code,
                        action="REVIEW_TIME_WINDOW",
                        urgency="MEDIUM",
                        reason=(
                            f"短线波段已满{td_held}个交易日(浮盈{pnl:+.1f}%)，但当前已翻红或站稳均线→"
                            f"不机械按天数强砍，可结合放量与MA20/分时均线设客观宽限条件(至多延1–2日，破硬止损立即离场)"
                        ),
                    )
                vr_s = f"、量比{vol_ratio:.2f}x缩量" if is_shrinking_weak else ""
                return ExitAdvice(
                    code=code,
                    action="SELL_TIME_STOP",
                    urgency="MEDIUM",
                    reason=f"短线波段已满{td_held}个交易日且仍浮亏偏弱(浮盈{pnl:+.1f}%{vr_s})→未见资金转强则择机离场，腾出短线弹药",
                )
        return ExitAdvice(
            code=code,
            action="HOLD_SHORT_SWING",
            urgency="LOW",
            reason=f"短线波段持有中(浮盈{pnl:+.1f}%)→严格执行已设止损/止盈提醒与量价纪律，不套用连板-4%规则",
        )

    if track == "TRACK4_SECOND_WAVE":
        if round(pnl, 4) <= -7.0:
            return ExitAdvice(
                code=code,
                action="SELL_STOP_LOSS",
                urgency="HIGH",
                reason=f"轨四二波触发防守止损(浮盈{pnl:+.1f}%<=-7%)→立即认错离场",
            )
        return ExitAdvice(
            code=code,
            action="HOLD_SECOND_WAVE",
            urgency="LOW",
            reason=f"轨四二波持有中(浮盈{pnl:+.1f}%)→以启动K线最低点为止损，二波预期为首波30~50%(2~3板分批兑现)",
        )

    if track == "TRACK5_QUIET_TREND":
        if round(pnl, 4) <= -10.0:
            return ExitAdvice(
                code=code,
                action="SELL_STOP_LOSS",
                urgency="HIGH",
                reason=f"轨五低波趋势触发硬防守(浮盈{pnl:+.1f}%<=-10%)→波段逻辑破坏，按7年实证宽止损纪律离场",
            )
        entry_dt_str = str(pos.get("entry_date") or "")[:10]
        if entry_dt_str:
            td_held = count_trading_days_held(entry_dt_str, now=now)
            if td_held >= 20:
                return ExitAdvice(
                    code=code,
                    action="SELL_TIME_STOP",
                    urgency="MEDIUM",
                    reason=f"轨五低波波段已满{td_held}个交易日时间窗(浮盈{pnl:+.1f}%)→按实证纪律兑现或沿MA20移动止盈",
                )
        return ExitAdvice(
            code=code,
            action="HOLD_QUIET_TREND",
            urgency="LOW",
            reason=f"轨五低波强趋势波段持有中(浮盈{pnl:+.1f}%)→耐心持有15–20交易日，仅用-10%宽止损，严禁被MA5/小幅震荡洗飞",
        )

    if track in ("TRACK1_RELAY", "TRACK1_SIM"):
        return ExitAdvice(
            code=code,
            action="SELL_INTRADAY_WEAK",
            urgency="HIGH",
            reason=(
                f"轨一断板(浮盈{pnl:+.1f}%)→次日竞价<=-4%则开盘5分不翻红无条件市价清仓；"
                "红盘冲高不破前高且10:00破分时均线立即清仓；仅10:30前反包>=+5%保留"
            ),
        )

    # Track 2 Capacity Core: MA5 trend exit + hard stop -7%
    if ma5 is not None and close_px > 0 and close_px < ma5:
        return ExitAdvice(
            code=code,
            action="SELL_OPEN",
            urgency="HIGH",
            reason=f"轨二收盘跌破MA5({close_px:.2f}<{ma5:.2f}, 浮盈{pnl:+.1f}%)→次日开盘/反抽无条件清仓",
        )
    if round(pnl, 4) <= -7.0:
        return ExitAdvice(
            code=code,
            action="SELL_OPEN",
            urgency="HIGH",
            reason=f"触及轨二硬止损线({pnl:+.1f}%<=-7%)→次日开盘止损离场，严禁补仓",
        )
    return ExitAdvice(
        code=code,
        action="HOLD",
        urgency="LOW",
        reason=f"轨二趋势保持(MA5上方, 浮盈{pnl:+.1f}%)→继续持有观察板块共振",
    )
