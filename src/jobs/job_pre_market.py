from __future__ import annotations

import argparse
from datetime import datetime
import uuid

import pandas as pd

from src.collectors.em_announcements import fetch_announcements_for_codes
from src.infra.config import load_settings
from src.infra.logger import get_logger
from src.infra.notifier import send_feishu_card
from src.infra.storage import DuckDBWarehouse, OpsDB, write_partitioned_by_year

log = get_logger("jobs.pre_market")


def run_pre_market(next_trade_date: str | None = None) -> dict:
    """08:45 Pre-market job (~10s):
      1. Catch overnight announcements on Action Card & open positions
      2. Freeze <= 80-stock focused watchlist for ultra-fast 09:25:10 batch auction check
    """
    ops = OpsDB()
    wh = DuckDBWarehouse()
    cfg = load_settings()["auction"]
    run_id = f"pre_mkt_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    target_td = next_trade_date or datetime.now().strftime("%Y-%m-%d")
    # Derive prev_td from regime_history (< target_td) first so S0_MELTDOWN (0 daily_signals on T-1) NEVER resurrects T-2 signals!
    last_reg_row = ops.query_df("SELECT MAX(trade_date) AS d FROM regime_history WHERE trade_date < ?", (target_td,))
    prev_td = str(last_reg_row["d"].iloc[0]) if not last_reg_row.empty and last_reg_row["d"].iloc[0] else None
    if not prev_td:
        last_sig_row = ops.query_df("SELECT MAX(trade_date) AS d FROM daily_signals WHERE trade_date < ?", (target_td,))
        prev_td = str(last_sig_row["d"].iloc[0]) if not last_sig_row.empty and last_sig_row["d"].iloc[0] else None

    if not prev_td:
        log.warning("No prior regime_history/daily_signals found to freeze watchlist.")
        return {"trade_date": target_td, "watchlist": 0}

    sigs = ops.query_df("SELECT * FROM daily_signals WHERE trade_date = ? AND neg_flag = 0", (prev_td,))
    pos = ops.query_df("SELECT code, name, track FROM positions WHERE status = 'OPEN'")

    # Re-check overnight negative announcements for candidates + OPEN positions + user's watchlist!
    wl_user = ops.list_watchlist()
    pos_codes = pos["code"].astype(str).tolist() if not pos.empty else []
    scan_codes = list(
        set(
            (sigs["code"].astype(str).tolist() if not sigs.empty else [])
            + pos_codes
            + (wl_user["code"].astype(str).tolist() if not wl_user.empty else [])
        )
    )
    if scan_codes:
        try:
            idx_df = wh.query("SELECT trade_date FROM index_bars WHERE index_key='sh_main' ORDER BY trade_date") if wh.has_table("index_bars") else None
            sh_dates = idx_df["trade_date"].tolist() if idx_df is not None and not idx_df.empty else None
            ann = fetch_announcements_for_codes(scan_codes, trading_dates=sh_dates, workers=4, page_size=12)
            if not ann.empty:
                try:
                    write_partitioned_by_year(ann, "announcements", date_col="effective_trade_date", dedup_keys=["ann_id"])
                except Exception as w_exc:
                    log.debug("Pre-market announcement parquet persist skipped: %s", w_exc)
                fresh_neg_df = ann[(ann["publish_ts"].str[:10] >= prev_td) & (ann["is_neg_veto"] == 1)]
                fresh_neg = fresh_neg_df["code"].unique()
                for c in fresh_neg:
                    ops.execute(
                        "UPDATE daily_signals SET neg_flag = 1, action_note = '🚨 早盘前补漏负面公告否决 | ' || action_note WHERE trade_date = ? AND code = ? AND neg_flag = 0",
                        (prev_td, c),
                    )
                if not sigs.empty:
                    sigs = sigs[~sigs["code"].isin(fresh_neg)].copy()
                # Immediate high-priority red card if any OPEN position received an overnight negative filing!
                pos_neg_lines: list[str] = []
                pos_name_map = dict(zip(pos["code"].astype(str), pos["name"].astype(str))) if not pos.empty else {}
                for c in set(pos_codes) & set(fresh_neg):
                    sub_n = fresh_neg_df[fresh_neg_df["code"] == c]
                    for _, nr in sub_n.head(3).iterrows():
                        aid = str(nr.get("ann_id") or "")
                        if aid and ops.get_setting(f"holding_neg_sent:{aid}", ""):
                            continue
                        pos_neg_lines.append(f"- **`{c}` {pos_name_map.get(c, c)}** `[{str(nr['publish_ts'])[:16]}]`：{nr['title']}")
                        if aid:
                            try:
                                ops.set_setting(f"holding_neg_sent:{aid}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                            except Exception:
                                pass
                if pos_neg_lines:
                    send_feishu_card(
                        f"🚨 盘前持仓突发重大利空警报（{target_td}）",
                        "**以下 OPEN 持仓在盘前/隔夜出现负面排雷公告，请立即核查并防范开盘低开或一字跌停：**\n"
                        + "\n".join(pos_neg_lines)
                        + "\n\n**铁律**：若属立案/处罚/重大利空，切勿幻想反抽、严禁补仓，评估 09:15 集合竞价第一时间挂单抢流动性。",
                        header_color="red",
                    )
        except Exception as ann_exc:
            log.warning("Pre-market overnight announcement sweep degraded (%s); continuing watchlist freeze", ann_exc)

    # Load prev_amount & is_yizi from daily_bars
    bars = wh.query("SELECT code, close_raw, amount, is_yizi_up FROM daily_bars WHERE trade_date = ?", [prev_td]) if wh.has_table("daily_bars") else pd.DataFrame()
    bar_map = bars.set_index("code").to_dict("index") if not bars.empty else {}

    wl_rows = []
    seen = set()
    for _, r in sigs.iterrows():
        c = r["code"]
        seen.add(c)
        b = bar_map.get(c, {})
        is_yizi = int(b.get("is_yizi_up", 0))
        if r["track"] == "TRACK1_RELAY":
            omin = float(cfg["track1_yizi_open_min"] if is_yizi else cfg["track1_turnover_open_min"])
            omax = float(cfg["track1_yizi_open_max"] if is_yizi else cfg["track1_turnover_open_max"])
        else:
            omin, omax = float(cfg["track2_open_min"]), float(cfg["track2_open_max"])
        wl_rows.append(
            {
                "trade_date": target_td,
                "code": c,
                "name": r["name"],
                "role": r["role"],
                "track": r["track"],
                "prev_close": float(b.get("close_raw", r["price_raw"])),
                "prev_amount": float(b.get("amount", 0.0)),
                "pit_free_yi": float(r["pit_free_yi"]),
                "main_theme": r["main_theme"],
                "is_yizi_prev": is_yizi,
                "open_min_pct": omin,
                "open_max_pct": omax,
            }
        )

    # Also monitor open positions & theme leaders from yesterday's pool (for nuclear veto!)
    for _, r in pos.iterrows():
        if r["code"] in seen:
            continue
        seen.add(r["code"])
        b = bar_map.get(r["code"], {})
        wl_rows.append(
            {
                "trade_date": target_td,
                "code": r["code"],
                "name": r["name"],
                "role": "POSITION",
                "track": "POSITION_MONITOR",
                "prev_close": float(b.get("close_raw", 0.0)),
                "prev_amount": float(b.get("amount", 0.0)),
                "pit_free_yi": 0.0,
                "main_theme": "",
                "is_yizi_prev": 0,
                "open_min_pct": -10.0,
                "open_max_pct": 10.0,
            }
        )

    if wh.has_table("limit_up_pool") and len(wl_rows) < int(cfg["watchlist_max_size"]):
        from src.features.theme_cluster import cluster_daily_themes

        pool = wh.query("SELECT * FROM limit_up_pool WHERE trade_date = ?", [prev_td])
        if not pool.empty:
            # Pass true PIT free float & prioritize SPACE_LEADER > CAPACITY_CORE > boards before truncating to 80!
            float_map = {}
            if wh.has_table("daily_bars"):
                fb = wh.query("SELECT code, mktcap_float_yi FROM daily_bars WHERE trade_date = ?", [prev_td])
                if not fb.empty:
                    if wh.has_table("holders_pit"):
                        hp = wh.query(
                            """
                            SELECT code, free_float_locked_pct FROM (
                                SELECT code, free_float_locked_pct,
                                       ROW_NUMBER() OVER (PARTITION BY code ORDER BY effective_date DESC) AS rn
                                FROM holders_pit WHERE effective_date <= ?
                            ) WHERE rn = 1
                            """,
                            [prev_td],
                        )
                        fb = fb.merge(hp, on="code", how="left")
                    locked = fb["free_float_locked_pct"].fillna(35.0).clip(0.0, 85.0) if "free_float_locked_pct" in fb.columns else 35.0
                    fb["pit_free_yi"] = fb["mktcap_float_yi"].fillna(0.0) * (1.0 - locked / 100.0)
                    float_map = fb.set_index("code")["pit_free_yi"].to_dict()

            clustered, _ = cluster_daily_themes(pool, float_map=float_map)
            role_ord = {"SPACE_LEADER": 0, "CAPACITY_CORE": 1, "ELASTIC_20CM": 2, "MID_ACTIVE": 3, "SOLO": 4, "TAIL_FOLLOWER": 5}
            clustered["_rord"] = clustered["role"].map(role_ord).fillna(4)
            clustered = clustered.sort_values(["_rord", "boards", "order_amount"], ascending=[True, False, False])

            for _, r in clustered.head(int(cfg["watchlist_max_size"]) - len(wl_rows)).iterrows():
                if r["code"] in seen:
                    continue
                seen.add(r["code"])
                b = bar_map.get(r["code"], {})
                wl_rows.append(
                    {
                        "trade_date": target_td,
                        "code": r["code"],
                        "name": r["name"],
                        "role": str(r.get("role", "MID_ACTIVE")),
                        "track": "PEER_MONITOR",
                        "prev_close": float(b.get("close_raw", 0.0)),
                        "prev_amount": float(b.get("amount", 0.0)),
                        "pit_free_yi": float(float_map.get(r["code"], 0.0)),
                        "main_theme": str(r.get("main_theme", "独立/无主线")),
                        "is_yizi_prev": int(b.get("is_yizi_up", 0)),
                        "open_min_pct": -10.0,
                        "open_max_pct": 10.0,
                    }
                )

    wl_df = pd.DataFrame(wl_rows)
    ops.execute("DELETE FROM watchlist_0925 WHERE trade_date = ?", (target_td,))
    if not wl_df.empty:
        ops.upsert_df("watchlist_0925", wl_df)
    try:
        ops.set_setting(f"pre_market_sig_date:{target_td}", prev_td)
    except Exception:
        pass

    ops.execute(
        "INSERT OR REPLACE INTO job_runs VALUES (?,?,?,?,?,?,?,?,?)",
        (run_id, "pre_market", target_td, started, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "OK", 0, len(wl_df), f"frozen {len(wl_df)} watchlist codes (sig_date={prev_td})"),
    )
    log.info("Pre-market %s froze %d stocks into watchlist_0925 (from daily_signals %s)", target_td, len(wl_df), prev_td)
    return {"trade_date": target_td, "watchlist": len(wl_df), "sig_date": prev_td}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None)
    args = parser.parse_args()
    run_pre_market(args.date)


if __name__ == "__main__":
    main()
