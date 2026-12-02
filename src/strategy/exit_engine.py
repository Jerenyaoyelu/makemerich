from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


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
        if pnl <= -18.0:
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
        if pnl <= -15.0:
            return ExitAdvice(
                code=code,
                action="SELL_OPEN",
                urgency="HIGH",
                reason=f"轨三冰点反转触发极端黑天鹅保护(浮盈{pnl:+.1f}%<=-15%)→风控离场",
            )
        entry_dt_str = str(pos.get("entry_date") or "")[:10]
        hold_note = ""
        if entry_dt_str:
            try:
                from datetime import datetime as _dt

                cal_days = (_dt.now() - _dt.strptime(entry_dt_str, "%Y-%m-%d")).days
                if cal_days >= 7:
                    return ExitAdvice(
                        code=code,
                        action="SELL_TIME_STOP",
                        urgency="MEDIUM",
                        reason=f"轨三反转已满5个交易日时间窗(浮盈{pnl:+.1f}%)→按8年实证纪律收盘/反抽兑现离场",
                    )
                hold_note = f"（已持约{cal_days}自然日，5交易日满窗兑现）"
            except Exception:
                pass
        return ExitAdvice(
            code=code,
            action="HOLD_SWING",
            reason=f"轨三冰点反转持有期(浮盈{pnl:+.1f}%){hold_note}→禁止用MA5/-7%洗盘止损，耐心持有至T+5反抽兑现",
            urgency="LOW",
        )

    if track == "SHORT_SWING":
        # Non-limit-up short swing / trial trade: follow user's custom stop/take-profit alerts & 3-day time-stop (not -4% relay rule!)
        if pnl <= -5.0:
            return ExitAdvice(
                code=code,
                action="SELL_STOP_LOSS",
                urgency="HIGH",
                reason=f"短线波段触发硬防守(浮盈{pnl:+.1f}%<=-5%)→按纪律止损离场，严禁拖成被迫长线",
            )
        entry_dt_str = str(pos.get("entry_date") or "")[:10]
        if entry_dt_str:
            try:
                from datetime import datetime as _dt

                cal_days = (_dt.now() - _dt.strptime(entry_dt_str, "%Y-%m-%d")).days
                if cal_days >= 5:
                    return ExitAdvice(
                        code=code,
                        action="SELL_TIME_STOP",
                        urgency="MEDIUM",
                        reason=f"短线波段已达时间止损窗(持仓{cal_days}自然日，浮盈{pnl:+.1f}%)→未达止盈目标则主动离场，腾出短线弹药",
                    )
            except Exception:
                pass
        return ExitAdvice(
            code=code,
            action="HOLD_SHORT_SWING",
            urgency="LOW",
            reason=f"短线波段持有中(浮盈{pnl:+.1f}%)→严格执行已设止损/止盈提醒与3交易日时间止损，不套用连板-4%规则",
        )

    if track == "TRACK4_SECOND_WAVE":
        if pnl <= -7.0:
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
        if pnl <= -8.0:
            return ExitAdvice(
                code=code,
                action="SELL_STOP_LOSS",
                urgency="HIGH",
                reason=f"轨五低波趋势触发硬防守(浮盈{pnl:+.1f}%<=-8%)→波段逻辑破坏，按纪律离场",
            )
        entry_dt_str = str(pos.get("entry_date") or "")[:10]
        if entry_dt_str:
            try:
                from datetime import datetime as _dt

                cal_days = (_dt.now() - _dt.strptime(entry_dt_str, "%Y-%m-%d")).days
                if cal_days >= 28:
                    return ExitAdvice(
                        code=code,
                        action="SELL_TIME_STOP",
                        urgency="MEDIUM",
                        reason=f"轨五低波波段已满约20交易日时间窗(浮盈{pnl:+.1f}%)→按实证纪律兑现或沿MA20移动止盈",
                    )
            except Exception:
                pass
        return ExitAdvice(
            code=code,
            action="HOLD_QUIET_TREND",
            urgency="LOW",
            reason=f"轨五低波强趋势波段持有中(浮盈{pnl:+.1f}%)→耐心持有10–20交易日，跌破MA60或-8%止损，不用MA5洗盘出局",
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
    if pnl <= -7.0:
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
