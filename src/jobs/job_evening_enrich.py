from __future__ import annotations

import argparse
from datetime import datetime
import os
import uuid

from src.collectors.em_announcements import fetch_announcements_for_codes
from src.collectors.em_lhb import fetch_lhb_day
from src.infra.logger import get_logger
from src.infra.notifier import format_evening_card_markdown, send_feishu_card
from src.infra.storage import DuckDBWarehouse, OpsDB, write_partitioned_by_year

log = get_logger("jobs.evening_enrich")


def run_evening_enrich(trade_date: str | None = None) -> dict:
    """18:15 Evening enrichment: fetch LHB + post-close/evening announcements to veto negative filings."""
    ops = OpsDB()
    wh = DuckDBWarehouse()
    run_id = f"evening_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    degraded = False

    if not trade_date:
        sig_dates = ops.query_df("SELECT MAX(trade_date) AS d FROM daily_signals")
        trade_date = str(sig_dates["d"].iloc[0]) if not sig_dates.empty and sig_dates["d"].iloc[0] else datetime.now().strftime("%Y-%m-%d")

    # 1. Dragon-Tiger List
    lhb_cnt = 0
    try:
        lhb = fetch_lhb_day(trade_date)
        if not lhb.empty:
            write_partitioned_by_year(lhb, "lhb_seats", date_col="trade_date", dedup_keys=["trade_date", "code"])
            lhb_cnt = len(lhb)
    except Exception as exc:
        log.warning("LHB fetch degraded on %s: %s", trade_date, exc)
        degraded = True

    # 2. Re-check evening announcements for today's daily_signals + open positions
    sigs = ops.query_df("SELECT code FROM daily_signals WHERE trade_date = ?", (trade_date,))
    pos = ops.query_df("SELECT code FROM positions WHERE status = 'OPEN'")
    codes = list(set(sigs["code"].tolist() + pos["code"].tolist()))

    vetoed = 0
    if codes:
        idx_df = wh.query("SELECT trade_date FROM index_bars WHERE index_key='sh_main' ORDER BY trade_date") if wh.has_table("index_bars") else None
        sh_dates = idx_df["trade_date"].tolist() if idx_df is not None and not idx_df.empty else None
        ann = fetch_announcements_for_codes(codes, trading_dates=sh_dates, workers=6, page_size=15)
        if not ann.empty:
            write_partitioned_by_year(ann, "announcements", date_col="effective_trade_date", dedup_keys=["ann_id"])
            # Flag any fresh negative evening announcement issued today
            today_neg = ann[(ann["publish_ts"].str[:10] == trade_date) & (ann["is_neg_veto"] == 1)]
            for code in today_neg["code"].unique():
                ops.execute(
                    "UPDATE daily_signals SET neg_flag = 1, action_note = '🚨 晚间负面公告一票否决! 明日禁买 | ' || action_note WHERE trade_date = ? AND code = ?",
                    (trade_date, code),
                )
                vetoed += 1

    ops.execute(
        "INSERT OR REPLACE INTO job_runs VALUES (?,?,?,?,?,?,?,?,?)",
        (run_id, "evening_enrich", trade_date, started, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "OK", int(degraded), lhb_cnt, f"lhb={lhb_cnt}, vetoed={vetoed}"),
    )
    log.info("Evening enrich %s done: lhb=%d, evening_neg_vetoed=%d", trade_date, lhb_cnt, vetoed)

    # 2.5 Nightly sleep-time memory consolidation (expire stale theses, decay, merge)
    try:
        from src.bot.memory_manager import run_memory_consolidation

        mem_res = run_memory_consolidation(ops=ops)
        log.info("Evening memory consolidation: %s", mem_res)
    except Exception as exc:
        log.warning("Evening memory consolidation skipped: %s", exc)

    # 3. Push final post-close Action Card to Feishu bot
    reg_df = ops.query_df("SELECT * FROM regime_history WHERE trade_date = ?", (trade_date,))
    if not reg_df.empty:
        final_sigs = ops.query_df("SELECT * FROM daily_signals WHERE trade_date = ? ORDER BY capital_score DESC", (trade_date,))
        dash_url = os.getenv("MAKEMERICH_DASHBOARD_URL", "").strip()
        title, color, md = format_evening_card_markdown(
            trade_date, reg_df.iloc[0].to_dict(), final_sigs, lhb_cnt, vetoed, dashboard_url=dash_url
        )
        send_feishu_card(title, md, header_color=color)

    return {"trade_date": trade_date, "lhb": lhb_cnt, "vetoed": vetoed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None)
    args = parser.parse_args()
    run_evening_enrich(args.date)


if __name__ == "__main__":
    main()
