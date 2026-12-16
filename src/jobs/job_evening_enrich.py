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

    # 2. Re-check evening announcements for today's daily_signals + open positions + user's bot_watchlist!
    sigs = ops.query_df("SELECT code FROM daily_signals WHERE trade_date = ?", (trade_date,))
    pos = ops.query_df("SELECT * FROM positions WHERE status = 'OPEN'")
    wl_user = ops.list_watchlist()
    wl_codes = wl_user["code"].astype(str).tolist() if not wl_user.empty else []
    codes = list(set(sigs["code"].tolist() + pos["code"].tolist() + wl_codes))

    vetoed = 0
    watchlist_veto_lines: list[str] = []
    holding_veto_lines: list[str] = []
    pos_codes_set = set(pos["code"].astype(str).tolist()) if not pos.empty else set()
    pos_name_map = dict(zip(pos["code"].astype(str), pos["name"].astype(str))) if not pos.empty else {}
    if codes:
        idx_df = wh.query("SELECT trade_date FROM index_bars WHERE index_key='sh_main' ORDER BY trade_date") if wh.has_table("index_bars") else None
        sh_dates = idx_df["trade_date"].tolist() if idx_df is not None and not idx_df.empty else None
        ann = fetch_announcements_for_codes(codes, trading_dates=sh_dates, workers=6, page_size=15)
        if not ann.empty:
            write_partitioned_by_year(ann, "announcements", date_col="effective_trade_date", dedup_keys=["ann_id"])
            # Catch announcements published on OR after trade_date (includes Friday night / weekend filings!)
            today_neg = ann[(ann["publish_ts"].str[:10] >= trade_date) & (ann["is_neg_veto"] == 1)]
            for code in today_neg["code"].unique():
                ops.execute(
                    "UPDATE daily_signals SET neg_flag = 1, action_note = '🚨 晚间负面公告一票否决! 明日禁买 | ' || action_note WHERE trade_date = ? AND code = ? AND neg_flag = 0",
                    (trade_date, code),
                )
                if code in set(sigs["code"].tolist()):
                    vetoed += 1
                if code in pos_codes_set:
                    sub_h = today_neg[today_neg["code"] == code]
                    for _, hr in sub_h.head(3).iterrows():
                        aid = str(hr.get("ann_id") or "")
                        holding_veto_lines.append(f"- 🚨 **`{code}` {pos_name_map.get(code, code)}** `[{str(hr['publish_ts'])[:16]}]`：{hr['title']}")
                        if aid:
                            try:
                                ops.set_setting(f"holding_neg_sent:{aid}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                            except Exception:
                                pass
                if code in set(wl_codes):
                    titles = "；".join(today_neg[today_neg["code"] == code]["title"].head(2).tolist())
                    nm = str(wl_user[wl_user["code"] == code]["name"].iloc[0]) if not wl_user[wl_user["code"] == code].empty else ""
                    watchlist_veto_lines.append(f"- `{code}` {nm}：{titles}")

    if holding_veto_lines:
        send_feishu_card(
            f"🚨 晚间持仓突发重大利空警报（{trade_date}）",
            "**以下 OPEN 持仓盘后突发负面排雷公告，请立即评估风险：**\n"
            + "\n".join(holding_veto_lines)
            + "\n\n**铁律**：若属立案/处罚/重大利空，严禁补仓摊平，防范次日一字跌停并提前评估 09:15 挂单抢跑。",
            header_color="red",
        )

    # Evaluate OPEN positions for tomorrow's exit discipline
    open_pos_lines: list[str] = []
    if holding_veto_lines:
        open_pos_lines.append("⚠️ **【持仓晚间负面公告红警】**")
        open_pos_lines.extend(holding_veto_lines)
    if not pos.empty:
        from src.strategy.exit_engine import evaluate_live_position_exit

        for _, p in pos.iterrows():
            latest_bar = {"close_raw": float(p["entry_price"]), "is_limit_up": 0, "is_limit_down": 0}
            ma5 = None
            if wh.has_table("daily_bars"):
                b = wh.query(
                    "SELECT close_raw, adj_factor, is_limit_up, is_limit_down FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 5",
                    [p["code"]],
                )
                if not b.empty:
                    latest_bar = b.iloc[0].to_dict()
                    if len(b) >= 5:
                        cur_af = float(b["adj_factor"].iloc[0]) or 1.0
                        ma5 = float((b["close_raw"] * b["adj_factor"]).mean() / cur_af)
            adv = evaluate_live_position_exit(p.to_dict(), latest_bar, ma5=ma5)
            open_pos_lines.append(f"- **`{p['code']}` {p['name']}**（{p['track']}｜成本 `{p['entry_price']}`）→ `{adv.action}`：{adv.reason}")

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

    # 3. Push final post-close Action Card to Feishu bot (including Track-4 second-wave pool & available cash check)
    reg_df = ops.query_df("SELECT * FROM regime_history WHERE trade_date = ?", (trade_date,))
    if not reg_df.empty:
        final_sigs = ops.query_df("SELECT * FROM daily_signals WHERE trade_date = ? ORDER BY capital_score DESC", (trade_date,))
        rev_sigs = ops.query_df("SELECT * FROM reversal_signals WHERE trade_date = ? ORDER BY score DESC", (trade_date,))
        dash_url = os.getenv("MAKEMERICH_DASHBOARD_URL", "").strip()
        sw_lines: list[str] = []
        try:
            from src.strategy.second_wave import (
                evaluate_second_wave_pool,
                format_second_wave_markdown_lines,
                sync_second_wave_price_alerts,
            )

            sync_second_wave_price_alerts(ops=ops, wh=wh)
            sw_items = evaluate_second_wave_pool(ops=ops, wh=wh, include_live_quotes=False, auto_discover=True)
            sw_lines = format_second_wave_markdown_lines(sw_items, compact=True)
        except Exception as exc:
            log.warning("Track-4 second-wave evaluation skipped in evening card: %s", exc)
        rps_lines: list[str] = []
        try:
            from src.strategy.rps_trend import format_rps_trend_markdown_lines, scan_quiet_rps_trend_candidates

            rps_res = scan_quiet_rps_trend_candidates(wh=wh, max_price=48.0, limit=3)
            rps_lines = format_rps_trend_markdown_lines(rps_res, compact=True)
        except Exception as exc:
            log.warning("Track-5 quiet RPS trend scan skipped in evening card: %s", exc)
        avail_cash: float | None = None
        try:
            from src.bot.quant_tools import _compute_account_cash_summary

            avail_cash = _compute_account_cash_summary(ops)["avail_cash_yuan"]
        except Exception:
            avail_cash = None
        title, color, md = format_evening_card_markdown(
            trade_date,
            reg_df.iloc[0].to_dict(),
            final_sigs,
            lhb_cnt,
            vetoed,
            dashboard_url=dash_url,
            open_pos_lines=open_pos_lines,
            watchlist_veto_lines=watchlist_veto_lines,
            reversal_df=rev_sigs,
            second_wave_lines=sw_lines,
            rps_trend_lines=rps_lines,
            avail_cash_yuan=avail_cash,
        )
        try:
            from src.bot.quant_tools import get_daily_primary_battlefield
            from src.bot.prediction_tracker import format_prediction_calibration_oneliner

            bf_line = get_daily_primary_battlefield(str(reg_df["state"].iloc[0]))
            cal_line = format_prediction_calibration_oneliner(ops=ops)
            md = f"{bf_line}\n\n{md}"
            if cal_line:
                md = f"{md}\n\n---\n{cal_line}"
        except Exception:
            pass
        send_feishu_card(title, md, header_color=color)

    return {"trade_date": trade_date, "lhb": lhb_cnt, "vetoed": vetoed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None)
    args = parser.parse_args()
    run_evening_enrich(args.date)


if __name__ == "__main__":
    main()
