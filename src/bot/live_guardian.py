from __future__ import annotations

from datetime import datetime
import threading
import time

import pandas as pd

from src.collectors.auction_quote import fetch_auction_batch
from src.infra.logger import get_logger
from src.infra.notifier import send_feishu_card
from src.infra.storage import OpsDB

log = get_logger("bot.live_guardian")

_GUARDIAN_STARTED = False
_GUARDIAN_LOCK = threading.Lock()
_SENT_ALERTS: set[tuple[str, str, str]] = set()


def _in_guardian_window(now: datetime | None = None) -> tuple[bool, int]:
    """Return (is_active, sleep_seconds). Active during 09:30-10:35 (120s) and 14:40-14:56 (180s) weekdays."""
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False, 300
    hhmm = now.strftime("%H:%M")
    if "09:30" <= hhmm <= "10:35":
        return True, 120
    if "14:40" <= hhmm <= "14:56":
        return True, 180
    return False, 60


def run_guardian_tick(ops: OpsDB | None = None, now: datetime | None = None) -> list[dict[str, str]]:
    """Single lightweight scan of OPEN positions + watchlist target dip-buy prices. Returns triggered alerts."""
    ops = ops or OpsDB()
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")

    pos_df = ops.query_df("SELECT * FROM positions WHERE status = 'OPEN'")
    wl_df = ops.list_watchlist()
    wl_targets = (
        wl_df[wl_df["target_buy_px"].notna() & (wl_df["target_buy_px"] > 0)]
        if (not wl_df.empty and "target_buy_px" in wl_df.columns)
        else pd.DataFrame()
    )

    codes = list(
        dict.fromkeys(
            (pos_df["code"].astype(str).tolist() if not pos_df.empty else [])
            + (wl_targets["code"].astype(str).tolist() if not wl_targets.empty else [])
        )
    )
    if not codes:
        return []

    quotes = fetch_auction_batch(codes)
    if quotes.empty:
        return []
    qmap = quotes.set_index("code").to_dict("index")
    triggered: list[dict[str, str]] = []

    def _emit(code: str, alert_key: str, title: str, md: str, color: str = "red") -> None:
        sig = (today, code, alert_key)
        if sig in _SENT_ALERTS:
            return
        _SENT_ALERTS.add(sig)
        send_feishu_card(title, md, header_color=color)
        triggered.append({"code": code, "key": alert_key, "title": title})

    # 1. Monitor OPEN positions
    for _, p in pos_df.iterrows():
        c = str(p["code"])
        q = qmap.get(c)
        if not q:
            continue
        last_px = float(q.get("last_px") or 0.0)
        pre_c = float(q.get("pre_close") or 0.0)
        entry_px = float(p.get("entry_price") or 0.0)
        if last_px <= 0 or pre_c <= 0 or entry_px <= 0:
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

        # Short-term positions (TRACK1 / TRACK2 / SIM)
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
            _emit(
                c,
                "INTRADAY_DROP_4",
                f"🚨 持仓盘中急跌风控预警 · {c} {nm}",
                f"现价 **`{last_px:.2f}`**（今日 **`{chg_pct:+.2f}%`**｜相对成本 `{entry_px:.2f}` 浮盈 `{pnl_pct:+.1f}%`）。\n"
                f"**轨一纪律提醒**：开盘/盘中急跌 `<= -4%` 若 5 分钟内无法快速翻红承接，请果断按纪律减仓或止损，严禁硬扛大面！",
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

    # 2. Monitor watchlist target dip-buy prices (especially LONG_CORE stocks!)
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


def start_intraday_guardian() -> None:
    """Start the lightweight trading-hours background guardian thread inside Feishu bot (idempotent)."""
    global _GUARDIAN_STARTED
    with _GUARDIAN_LOCK:
        if _GUARDIAN_STARTED:
            return
        _GUARDIAN_STARTED = True

    def _loop() -> None:
        log.info("Intraday guardian watchdog started (active 09:30-10:35 & 14:40-14:56 weekdays).")
        while True:
            try:
                now = datetime.now()
                # Clear previous day's dedup cache cleanly
                today = now.strftime("%Y-%m-%d")
                if _SENT_ALERTS and any(x[0] != today for x in _SENT_ALERTS):
                    _SENT_ALERTS.clear()
                active, sleep_s = _in_guardian_window(now)
                if active:
                    run_guardian_tick(now=now)
                time.sleep(sleep_s)
            except Exception as exc:
                log.warning("Intraday guardian tick error: %s", exc)
                time.sleep(120)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
