from __future__ import annotations

from datetime import datetime, timedelta
import threading
from typing import Any

import pandas as pd

from src.collectors.em_kline import fetch_kline_batch
from src.collectors.em_lhb import fetch_lhb_day
from src.collectors.ths_pool import fetch_limit_up_pool_safe
from src.infra.config import get_parquet_dir
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB, write_parquet_atomic, write_partitioned_by_year

log = get_logger("jobs.catchup_sync")

_STARTUP_SYNC_LOCK = threading.Lock()
MIN_MAINBOARD_ROWS_PER_DAY = 2500
MIN_COMPLETENESS_RATIO = 0.75


def _is_intraday_now(now: datetime | None = None) -> bool:
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    hhmm = now.strftime("%H:%M")
    return "09:15" <= hhmm <= "15:02"


def detect_missing_trade_dates(
    lookback_days: int = 12,
    refresh_index: bool = False,
) -> dict[str, Any]:
    """Compare authoritative Shanghai Composite calendar vs local Parquet tables."""
    wh = DuckDBWarehouse()
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")

    if refresh_index:
        try:
            from src.collectors.em_kline import fetch_benchmark_indices

            idx_df = fetch_benchmark_indices(beg="20180901", end=now.strftime("%Y%m%d"))
            if not idx_df.empty and "index_key" in idx_df.columns and int((idx_df["index_key"] == "sh_main").sum()) >= 200:
                write_parquet_atomic(idx_df, get_parquet_dir("index_bars") / "indices.parquet")
        except Exception as exc:
            log.warning("Refresh benchmark indices failed during catch-up check: %s", exc)

    if not wh.has_table("index_bars"):
        return {
            "latest_index_date": "",
            "latest_bars_date": "",
            "missing_bars": [],
            "missing_pool": [],
            "missing_lhb": [],
        }

    idx_dates_df = wh.query("SELECT DISTINCT trade_date FROM index_bars WHERE index_key = 'sh_main' ORDER BY trade_date")
    all_idx = idx_dates_df["trade_date"].astype(str).tolist()
    # Never treat today's unfinished intraday session as a missing closed date
    if _is_intraday_now(now):
        all_idx = [d for d in all_idx if d < today]
    if not all_idx:
        return {"latest_index_date": "", "latest_bars_date": "", "missing_bars": [], "missing_pool": [], "missing_lhb": []}

    recent_idx = all_idx[-int(lookback_days) :]
    latest_idx = all_idx[-1]

    bars_dates: set[str] = set()
    partial_bars: list[str] = []
    latest_bars = ""
    if wh.has_table("daily_bars"):
        bd = wh.query(
            "SELECT trade_date, COUNT(*) AS cnt FROM daily_bars WHERE trade_date >= ? GROUP BY trade_date ORDER BY trade_date",
            [recent_idx[0]],
        )
        for _, br in bd.iterrows():
            td_s = str(br["trade_date"])
            cnt_n = int(br["cnt"] or 0)
            if cnt_n >= MIN_MAINBOARD_ROWS_PER_DAY:
                bars_dates.add(td_s)
            else:
                partial_bars.append(f"{td_s}({cnt_n}行)")
        mx = wh.query(
            "SELECT MAX(trade_date) AS d FROM (SELECT trade_date, COUNT(*) AS cnt FROM daily_bars GROUP BY trade_date HAVING COUNT(*) >= ?)",
            [MIN_MAINBOARD_ROWS_PER_DAY],
        )
        if not mx.empty and pd.notna(mx["d"].iloc[0]):
            latest_bars = str(mx["d"].iloc[0])
        if partial_bars:
            log.warning("Detected incomplete daily_bars date(s) requiring re-heal: %s", partial_bars)

    pool_dates: set[str] = set()
    if wh.has_table("limit_up_pool"):
        pd_df = wh.query("SELECT DISTINCT trade_date FROM limit_up_pool WHERE trade_date >= ?", [recent_idx[0]])
        pool_dates = set(pd_df["trade_date"].astype(str).tolist())

    lhb_dates: set[str] = set()
    lhb_window = recent_idx[-min(5, len(recent_idx)) :]
    if wh.has_table("lhb_seats"):
        ld_df = wh.query("SELECT DISTINCT trade_date FROM lhb_seats WHERE trade_date >= ?", [lhb_window[0]])
        lhb_dates = set(ld_df["trade_date"].astype(str).tolist())

    return {
        "latest_index_date": latest_idx,
        "latest_bars_date": latest_bars,
        "missing_bars": [d for d in recent_idx if d not in bars_dates],
        "missing_pool": [d for d in recent_idx[-min(5, len(recent_idx)) :] if d not in pool_dates],
        "missing_lhb": [d for d in lhb_window if d not in lhb_dates],
    }


def run_catchup_sync(
    lookback_days: int = 10,
    refresh_index: bool = True,
    max_bar_gap_days: int = 10,
) -> dict[str, Any]:
    """Automatically heal missed trading days in Main-Board daily_bars, limit_up_pool, and lhb_seats."""
    gap = detect_missing_trade_dates(lookback_days=lookback_days, refresh_index=refresh_index)
    missing_bars = gap["missing_bars"][-max_bar_gap_days:]
    missing_pool = gap["missing_pool"]
    missing_lhb = gap["missing_lhb"]

    healed_bars_rows = 0
    healed_bars_days: list[str] = []
    incomplete_bars_days: list[str] = []
    healed_pool_days = 0
    healed_lhb_days = 0

    wh = DuckDBWarehouse()

    # 1. Heal missing Main-Board daily_bars via Eastmoney incremental K-line batch
    if missing_bars:
        log.info("Catch-up sync healing %d missing daily_bars days: %s", len(missing_bars), missing_bars)
        snap_path = get_parquet_dir("daily_bars").parent / "latest_snapshot.parquet"
        meta_df = pd.DataFrame()
        if snap_path.exists():
            snap = pd.read_parquet(snap_path)
            valid_mask = snap["board"].isin(["sh_main", "sz_main"]) & (pd.to_numeric(snap["close_raw"], errors="coerce").fillna(0) > 0)
            meta_df = snap[valid_mask][
                ["code", "name", "board", "is_st", "industry", "close_raw", "mktcap_float_yi"]
            ].drop_duplicates(subset=["code"])
        elif wh.has_table("daily_bars") and gap["latest_bars_date"]:
            meta_df = wh.query(
                "SELECT code, name, board, is_st, industry, close_raw, mktcap_float_yi FROM daily_bars WHERE trade_date = ?",
                [gap["latest_bars_date"]],
            )

        if not meta_df.empty:
            beg_dt = datetime.strptime(missing_bars[0], "%Y-%m-%d") - timedelta(days=25)
            beg_ymd = beg_dt.strftime("%Y%m%d")
            end_ymd = missing_bars[-1].replace("-", "")
            meta_map = meta_df.set_index("code").to_dict("index")

            kdf = fetch_kline_batch(
                meta_df[["code", "name", "industry"]],
                beg=beg_ymd,
                end=end_ymd,
                workers=10,
                required_dates=missing_bars,
            )
            if not kdf.empty:
                target_set = set(missing_bars)
                # Anchor each stock's adj_factor seamlessly onto its latest existing bar BEFORE missing_bars[0]!
                anchor_map: dict[str, tuple[float, float]] = {}
                if wh.has_table("daily_bars"):
                    prev_anchor = wh.query(
                        """
                        SELECT code, trade_date, close_raw, adj_factor
                        FROM (
                            SELECT code, trade_date, close_raw, adj_factor,
                                   ROW_NUMBER() OVER (PARTITION BY code ORDER BY trade_date DESC) AS rn
                            FROM daily_bars
                            WHERE trade_date < ?
                        )
                        WHERE rn = 1
                        """,
                        [missing_bars[0]],
                    )
                    if not prev_anchor.empty:
                        for _, ar in prev_anchor.iterrows():
                            anchor_map[str(ar["code"])] = (
                                str(ar["trade_date"]),
                                float(ar["adj_factor"] or 1.0),
                            )

                if anchor_map:
                    # Rescale each stock's local window adj_factor so its anchor date matches warehouse adj_factor
                    scales: dict[str, float] = {}
                    for code, grp in kdf.groupby("code", sort=False):
                        anc = anchor_map.get(str(code))
                        if not anc:
                            continue
                        anc_date, anc_af = anc
                        match = grp[grp["trade_date"] == anc_date]
                        if not match.empty and float(match["adj_factor"].iloc[0]) > 0:
                            scales[str(code)] = anc_af / float(match["adj_factor"].iloc[0])
                        else:
                            pre = grp[grp["trade_date"] < missing_bars[0]]
                            if not pre.empty and float(pre["adj_factor"].iloc[-1]) > 0:
                                scales[str(code)] = anc_af / float(pre["adj_factor"].iloc[-1])
                    if scales:
                        kdf["adj_factor"] = kdf["adj_factor"] * kdf["code"].map(lambda c: scales.get(str(c), 1.0))

                sub = kdf[kdf["trade_date"].isin(target_set)].copy()
                if not sub.empty:
                    # Fail-Closed completeness gate: never write partial/corrupted daily_bars that poison regime_history!
                    min_req = max(int(len(meta_df) * MIN_COMPLETENESS_RATIO), min(MIN_MAINBOARD_ROWS_PER_DAY, len(meta_df)))
                    valid_days: list[str] = []
                    for td_chk in missing_bars:
                        cnt_td = int((sub["trade_date"] == td_chk).sum())
                        if cnt_td >= min_req:
                            valid_days.append(td_chk)
                        else:
                            incomplete_bars_days.append(f"{td_chk}({cnt_td}/{len(meta_df)})")
                            log.error(
                                "FAIL-CLOSED: Refusing to write incomplete daily_bars for %s (%d/%d rows < threshold %d)!",
                                td_chk,
                                cnt_td,
                                len(meta_df),
                                min_req,
                            )
                    sub = sub[sub["trade_date"].isin(set(valid_days))].copy()
                if not sub.empty:
                    sub["name"] = sub["code"].map(lambda c: meta_map.get(c, {}).get("name", ""))
                    sub["board"] = sub["code"].map(lambda c: meta_map.get(c, {}).get("board", "sz_main"))
                    sub["is_st"] = sub["code"].map(lambda c: int(meta_map.get(c, {}).get("is_st", 0)))
                    sub["industry"] = sub["code"].map(lambda c: meta_map.get(c, {}).get("industry", "UNKNOWN"))
                    # Estimate float mktcap using constant float shares from latest snapshot
                    def _est_fmc(row: Any) -> float:
                        m = meta_map.get(row["code"], {})
                        ref_c = float(m.get("close_raw") or 0.0)
                        ref_fmc = float(m.get("mktcap_float_yi") or 0.0)
                        if ref_c > 0 and ref_fmc > 0:
                            return round(ref_fmc * (float(row["close_raw"]) / ref_c), 3)
                        return ref_fmc

                    sub["mktcap_float_yi"] = sub.apply(_est_fmc, axis=1)
                    keep_cols = [
                        "trade_date", "code", "name", "board", "is_st", "industry",
                        "open_raw", "high_raw", "low_raw", "close_raw", "adj_factor",
                        "pct", "vol", "amount", "turnover", "pre_close_raw", "mktcap_float_yi",
                        "is_limit_up", "is_limit_down", "is_yizi_up", "is_yizi_down", "streak_days",
                    ]
                    write_partitioned_by_year(
                        sub[keep_cols], "daily_bars", date_col="trade_date", dedup_keys=["trade_date", "code"]
                    )
                    healed_bars_rows = len(sub)
                    healed_bars_days = sorted(sub["trade_date"].unique().tolist())
                    log.info("Healed %d Main-Board daily_bars rows for %s", healed_bars_rows, healed_bars_days)

        # Fail-Closed outer guard: ANY missing date not healed (including empty kdf or empty meta_df!) MUST be flagged!
        healed_set = set(healed_bars_days)
        for td_chk in missing_bars:
            if td_chk not in healed_set and not any(x.startswith(f"{td_chk}(") for x in incomplete_bars_days):
                incomplete_bars_days.append(f"{td_chk}(0/{len(meta_df)})")
                log.error(
                    "FAIL-CLOSED: No valid daily_bars healed for %s (meta=%d); blocking downstream post_close!",
                    td_chk,
                    len(meta_df),
                )

    # 2. Heal missing limit_up_pool dates
    for d in missing_pool:
        try:
            pool_df, _ = fetch_limit_up_pool_safe(d)
            if not pool_df.empty:
                write_partitioned_by_year(pool_df, "limit_up_pool", date_col="trade_date", dedup_keys=["trade_date", "code"])
                healed_pool_days += 1
        except Exception as exc:
            log.warning("Catch-up limit_up_pool failed for %s: %s", d, exc)

    # 3. Heal missing lhb_seats dates
    for d in missing_lhb:
        try:
            lhb_df = fetch_lhb_day(d)
            if not lhb_df.empty:
                write_partitioned_by_year(lhb_df, "lhb_seats", date_col="trade_date", dedup_keys=["trade_date", "code"])
                healed_lhb_days += 1
        except Exception as exc:
            log.warning("Catch-up lhb_seats failed for %s: %s", d, exc)

    return {
        "latest_index_date": gap["latest_index_date"],
        "missing_bars": missing_bars,
        "healed_bars_rows": healed_bars_rows,
        "healed_bars_days": healed_bars_days,
        "incomplete_bars": incomplete_bars_days,
        "healed_pool_days": healed_pool_days,
        "healed_lhb_days": healed_lhb_days,
    }


def check_data_freshness(ops: OpsDB | None = None) -> tuple[bool, str]:
    """Return (is_fresh, warning_banner) so Bot and Web visibly flag stale local warehouse data."""
    ops = ops or OpsDB()
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    reg = ops.query_df("SELECT MAX(trade_date) AS d FROM regime_history")
    latest_td = str(reg["d"].iloc[0]) if not reg.empty and pd.notna(reg["d"].iloc[0]) else ""
    if not latest_td:
        return False, "🚨 [数仓预警] 本地尚无情绪周期与日线记录，请先执行盘后更新。"

    if now.weekday() < 5 and now.strftime("%H:%M") >= "15:45" and latest_td < today:
        is_open_today = True
        try:
            from src.bot.live_guardian import is_today_a_share_trading_day

            is_open_today = is_today_a_share_trading_day(now)
        except Exception:
            is_open_today = True
        if is_open_today:
            return (
                False,
                f"🚨 [数据过期警告] 当前已过 15:45 盘后更新窗口，但本地数仓仍停留在 {latest_td}（可能电脑关机或任务中断），"
                f"请发 `立刻跑盘后` 或在网页第 5 页点击一键补齐。",
            )
    try:
        latest_dt = datetime.strptime(latest_td, "%Y-%m-%d").date()
        gap_days = (now.date() - latest_dt).days
        # Count elapsed weekdays (Mon-Fri) strictly between latest_td and today so weekends are NEVER miscounted as missing trading days!
        missing_weekdays = 0
        cur_d = latest_dt + timedelta(days=1)
        end_d = now.date() if (now.weekday() < 5 and now.strftime("%H:%M") >= "15:45") else (now.date() - timedelta(days=1))
        while cur_d <= end_d:
            if cur_d.weekday() < 5:
                missing_weekdays += 1
            cur_d += timedelta(days=1)
        if missing_weekdays >= 1 and gap_days >= 2:
            return (
                False,
                f"⚠️ [数仓较久未更新] 本地最新已收盘数据为 {latest_td}（不含周末约缺 {missing_weekdays} 个交易日，距今 {gap_days} 个自然日），若非节假日请执行一次缺日补齐。",
            )
    except Exception:
        pass
    return True, ""


def maybe_auto_catchup_on_startup() -> None:
    """Run safe one-shot startup freshness check in background (if PC booted after 15:40 on a missed trading day)."""
    def _worker() -> None:
        if not _STARTUP_SYNC_LOCK.acquire(blocking=False):
            return
        try:
            now = datetime.now()
            if _is_intraday_now(now):
                return
            gap = detect_missing_trade_dates(lookback_days=6, refresh_index=True)
            latest_idx = gap.get("latest_index_date") or ""
            ops = OpsDB()
            reg = ops.query_df("SELECT MAX(trade_date) AS d FROM regime_history")
            latest_reg = str(reg["d"].iloc[0]) if not reg.empty and pd.notna(reg["d"].iloc[0]) else ""

            if not latest_idx:
                return
            # If latest closed index date is newer than our local regime_history or daily_bars, heal & run post-close!
            if gap["missing_bars"] or latest_reg < latest_idx:
                from src.bot.live_guardian import JOB_EXEC_LOCK

                # Wait up to 180s if scheduler's 08:45 pre_market currently holds the lock so startup catchup NEVER silently aborts!
                if not JOB_EXEC_LOCK.acquire(timeout=180):
                    log.info("Startup auto-catchup timed out waiting for JOB_EXEC_LOCK")
                    return
                try:
                    # Re-check latest_reg after acquiring lock in case another job already healed it
                    reg_chk = ops.query_df("SELECT MAX(trade_date) AS d FROM regime_history")
                    latest_reg_now = str(reg_chk["d"].iloc[0]) if not reg_chk.empty and pd.notna(reg_chk["d"].iloc[0]) else ""
                    if not gap["missing_bars"] and latest_reg_now >= latest_idx:
                        return
                    log.info("Startup auto-catchup triggered: latest_idx=%s, latest_reg=%s, missing_bars=%s", latest_idx, latest_reg_now, gap["missing_bars"])
                    sync_res = run_catchup_sync(lookback_days=8, refresh_index=False)
                    if any(latest_idx in item for item in (sync_res.get("incomplete_bars") or [])):
                        log.error(
                            "Startup auto-catchup aborted post_close for %s because daily_bars heal was incomplete: %s",
                            latest_idx,
                            sync_res.get("incomplete_bars"),
                        )
                        try:
                            from src.infra.notifier import send_feishu_card

                            send_feishu_card(
                                f"🚨 缺日补齐未通过完整度门禁（{latest_idx}）",
                                f"开机自动补齐 `{latest_idx}` 主板日线失败（残缺：`{', '.join(sync_res.get('incomplete_bars') or [])}`），已触发 **Fail-Closed 拒绝入库**，避免污染情绪状态机。\n请稍后发送 `补齐数据` 重试。",
                                header_color="red",
                            )
                        except Exception:
                            pass
                        return
                    from src.jobs.job_evening_enrich import run_evening_enrich
                    from src.jobs.job_post_close import run_post_close

                    r1 = run_post_close(trade_date=latest_idx, skip_fetch=True)
                    run_evening_enrich(r1["trade_date"])
                    # Only refresh pre_market during 08:45-09:24 so early boots (<08:45) do NOT suppress the 08:45 overnight announcement sweep!
                    now_after = datetime.now()
                    if now_after.weekday() < 5 and "08:45" <= now_after.strftime("%H:%M") < "09:25":
                        try:
                            from src.jobs.job_pre_market import run_pre_market

                            td_today = now_after.strftime("%Y-%m-%d")
                            run_pre_market(td_today)
                            ops.set_setting(f"sched_slot:{td_today}:pre_market", now_after.strftime("%H:%M:%S"))
                            log.info("Startup auto-catchup refreshed pre_market watchlist for %s", td_today)
                        except Exception as pm_exc:
                            log.warning("Startup auto-catchup pre_market refresh skipped: %s", pm_exc)
                    log.info("Startup auto-catchup completed for %s", latest_idx)
                finally:
                    JOB_EXEC_LOCK.release()
        except Exception as exc:
            log.warning("Startup auto-catchup skipped due to error: %s", exc)
        finally:
            _STARTUP_SYNC_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
