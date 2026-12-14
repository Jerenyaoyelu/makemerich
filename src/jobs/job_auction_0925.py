from __future__ import annotations

import argparse
from datetime import datetime
import os
import time
import uuid

from src.collectors.auction_quote import fetch_auction_batch
from src.infra.logger import get_logger
from src.infra.notifier import format_auction_card_markdown, send_feishu_card
from src.infra.storage import OpsDB
from src.strategy.auction_rules import evaluate_auction_0925

log = get_logger("jobs.auction_0925")


def run_auction_0925(trade_date: str | None = None, push_feishu: bool = True) -> dict:
    """09:25:10 Ultra-fast (<2s) static auction decision job."""
    t0 = time.time()
    ops = OpsDB()
    run_id = f"auc0925_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not trade_date:
        today_str = datetime.now().strftime("%Y-%m-%d")
        # Never silently fall back to yesterday's stale watchlist_0925 and overwrite yesterday's auction_decisions!
        r = ops.query_df("SELECT MAX(trade_date) AS d FROM watchlist_0925 WHERE trade_date = ?", (today_str,))
        trade_date = str(r["d"].iloc[0]) if not r.empty and r["d"].iloc[0] else today_str

    wl = ops.query_df("SELECT * FROM watchlist_0925 WHERE trade_date = ?", (trade_date,))
    # Detect stale watchlist_0925 against BOTH regime_history (covers S0_MELTDOWN 0-signal days!) and daily_signals
    stale_wl = False
    if not wl.empty:
        latest_reg_df = ops.query_df(
            "SELECT MAX(trade_date) AS d FROM regime_history WHERE trade_date < ?",
            (trade_date,),
        )
        latest_sig_df = ops.query_df(
            "SELECT MAX(trade_date) AS d FROM daily_signals WHERE trade_date < ?",
            (trade_date,),
        )
        reg_td = str(latest_reg_df["d"].iloc[0]) if not latest_reg_df.empty and latest_reg_df["d"].iloc[0] else ""
        sig_td = str(latest_sig_df["d"].iloc[0]) if not latest_sig_df.empty and latest_sig_df["d"].iloc[0] else ""
        latest_ref_td = max(reg_td, sig_td)
        frozen_sig_td = ops.get_setting(f"pre_market_sig_date:{trade_date}", "")
        if latest_ref_td:
            if frozen_sig_td and frozen_sig_td < latest_ref_td:
                stale_wl = True
            elif not frozen_sig_td:
                # Legacy watchlist without setting stamp: verify active candidates match latest_ref_td (including 0-signal S0 lockout!)
                sig_codes_df = ops.query_df(
                    "SELECT code FROM daily_signals WHERE trade_date = ? AND neg_flag = 0",
                    (latest_ref_td,),
                )
                wl_trade_codes = set(
                    wl[wl["track"].isin(["TRACK1_RELAY", "TRACK2_CAPACITY"])]["code"].astype(str).tolist()
                )
                expected_codes = set(sig_codes_df["code"].astype(str).tolist()) if not sig_codes_df.empty else set()
                if wl_trade_codes != expected_codes:
                    stale_wl = True
    if wl.empty or stale_wl:
        log.warning(
            "watchlist_0925 for %s is %s; auto-refreshing via run_pre_market()",
            trade_date,
            "stale vs latest regime/signals" if stale_wl else "empty",
        )
        try:
            from src.jobs.job_pre_market import run_pre_market

            run_pre_market(trade_date)
            wl = ops.query_df("SELECT * FROM watchlist_0925 WHERE trade_date = ?", (trade_date,))
        except Exception as exc:
            log.warning("Auto-recovery pre_market failed: %s", exc)
            if stale_wl:
                # Fail-closed: NEVER evaluate stale T-2 watchlist if refresh failed!
                log.error("FAIL-CLOSED: Aborting auction_0925 for %s rather than evaluating stale watchlist!", trade_date)
                wl = wl.iloc[0:0]
    if wl.empty:
        ops.execute(
            "INSERT OR REPLACE INTO job_runs VALUES (?,?,?,?,?,?,?,?,?)",
            (run_id, "auction_0925", trade_date, started, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "OK", 0, 0, "empty watchlist (0 candidates)"),
        )
        if push_feishu:
            send_feishu_card(
                f"[makemerich 09:25 竞价定盘 {trade_date}] 今日空仓观望",
                "⚪ 今日监控白名单为空（昨日无通过硬门禁的候选标的），09:25 无需操作，空仓观望。",
                header_color="grey",
            )
        return {"trade_date": trade_date, "go": 0, "pass": 0}

    quotes = fetch_auction_batch(wl["code"].tolist())
    decisions = evaluate_auction_0925(trade_date, wl, quotes)

    ops.execute("DELETE FROM auction_decisions WHERE trade_date = ?", (trade_date,))
    if not decisions.empty:
        ops.upsert_df("auction_decisions", decisions)

    go_cnt = int((decisions["decision"] == "GO").sum()) if not decisions.empty else 0
    pass_cnt = int((decisions["decision"] == "PASS").sum()) if not decisions.empty else 0
    elapsed = time.time() - t0

    ops.execute(
        "INSERT OR REPLACE INTO job_runs VALUES (?,?,?,?,?,?,?,?,?)",
        (run_id, "auction_0925", trade_date, started, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "OK", 0, len(decisions), f"GO={go_cnt}, PASS={pass_cnt} in {elapsed:.2f}s"),
    )
    log.info("09:25 Auction %s done in %.2fs: GO=%d, PASS=%d", trade_date, elapsed, go_cnt, pass_cnt)

    if not decisions.empty:
        lines = [f"[makemerich 09:25 竞价定盘 {trade_date}] GO={go_cnt} / PASS={pass_cnt} ({elapsed:.2f}s)"]
        for _, r in decisions.iterrows():
            icon = "✅ GO" if r["decision"] == "GO" else "❌ PASS"
            lines.append(f"{icon} {r['code']} {r['name']} ({r['track']}): {r['reason']}")
        print("\n".join(lines))

    if push_feishu:
        dash_url = os.getenv("MAKEMERICH_DASHBOARD_URL", "").strip()
        sw_lines: list[str] = []
        try:
            from src.strategy.second_wave import evaluate_second_wave_pool, format_second_wave_markdown_lines

            sw_items = evaluate_second_wave_pool(ops=ops, include_live_quotes=True, auto_discover=True)
            sw_lines = format_second_wave_markdown_lines(sw_items, compact=True)
        except Exception as exc:
            log.warning("Track-4 second-wave check skipped in 09:25 card: %s", exc)
        title, color, md = format_auction_card_markdown(
            trade_date,
            decisions,
            elapsed,
            dashboard_url=dash_url,
            second_wave_lines=sw_lines,
        )
        send_feishu_card(title, md, header_color=color)
    return {"trade_date": trade_date, "go": go_cnt, "pass": pass_cnt, "elapsed": elapsed, "decisions": decisions}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--delay-sec", type=int, default=0, help="Wait seconds before querying (e.g. 15s after 09:25:00 trigger)")
    parser.add_argument("--force", action="store_true", help="Bypass 09:24-09:33 scheduled window guard")
    args = parser.parse_args()
    now = datetime.now()
    if not args.force and not args.date:
        hhmm = now.strftime("%H:%M")
        if now.weekday() >= 5 or not ("09:24" <= hhmm <= "09:33"):
            log.warning("Skipping scheduled auction_0925 outside 09:24-09:33 window (%s)", now.strftime("%Y-%m-%d %H:%M"))
            return
    if args.delay_sec > 0:
        time.sleep(args.delay_sec)
    try:
        run_auction_0925(args.date)
    except Exception as exc:
        log.exception("job_auction_0925 failed")
        send_feishu_card("🚨 09:25 竞价任务失败告警", f"自动竞价任务运行异常：`{exc}`\n请检查网络或在飞书群发送 `立刻拉竞价` 重试。", header_color="red")
        raise


if __name__ == "__main__":
    main()
