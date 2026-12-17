from __future__ import annotations

import argparse
from datetime import datetime
import uuid

import numpy as np
import pandas as pd

from src.collectors.em_announcements import (
    SERIOUS_NEG_PATTERN,
    classify_announcement_title,
    fetch_announcements_for_codes,
)
from src.collectors.em_kline import compute_limit_and_streak_cols, fetch_benchmark_indices
from src.collectors.em_market import fetch_full_market_snapshot
from src.collectors.ths_pool import fetch_em_zt_fallback, fetch_limit_up_pool_safe
from src.features.capital_score import compute_pure_pit_capital_score
from src.features.market_regime import check_personal_cooldown, compute_market_regime_history
from src.features.reg_pressure import compute_reg_pressure_series
from src.features.theme_cluster import cluster_daily_themes
from src.infra.config import get_parquet_dir, load_settings
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB, write_parquet_atomic, write_partitioned_by_year
from src.strategy.funnel import build_daily_action_card
from src.strategy.reversal_scanner import scan_reversal_candidates

log = get_logger("jobs.post_close")


def run_post_close(trade_date: str | None = None, skip_fetch: bool = False) -> dict:
    """15:35 Post-close fast job (~25s):
      1. Update benchmark indices + full market snapshot (health gate >= 4500 stocks)
      2. Fetch THS limit-up pool (auto fallback to EM getTopicZTPool)
      3. Run MarketRegimeEngine (S0-S3) + ThemeClusterEngine + RegPressureEngine + PIT CapitalScore
      4. Fetch announcements for today's limit-up pool (positive catalyst + negative veto)
      5. Output <= 3 Action Card candidates into ops.db
    """
    ops = OpsDB()
    wh = DuckDBWarehouse()
    run_id = f"post_close_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    degraded = False

    if not skip_fetch:
        # 1. Refresh indices up to today (graceful fallback to existing indices.parquet if push2his briefly drops)
        end_ymd = datetime.now().strftime("%Y%m%d")
        idx_path = get_parquet_dir("index_bars") / "indices.parquet"
        try:
            idx_df = fetch_benchmark_indices(beg="20180901", end=end_ymd)
            if idx_df.empty or "index_key" not in idx_df.columns or int((idx_df["index_key"] == "sh_main").sum()) < 200:
                raise RuntimeError(f"fetch_benchmark_indices returned incomplete data (rows={len(idx_df)})")
            write_parquet_atomic(idx_df, idx_path)
        except Exception as exc:
            if idx_path.exists():
                log.warning("fetch_benchmark_indices failed (%s); falling back to cached indices.parquet", exc)
                idx_df = pd.read_parquet(idx_path)
                if idx_df.empty or "index_key" not in idx_df.columns:
                    raise RuntimeError("Cached indices.parquet is also empty/corrupted") from exc
                degraded = True
            else:
                raise
        sh_dates = sorted(idx_df[idx_df["index_key"] == "sh_main"]["trade_date"].unique().tolist())
        td = trade_date or sh_dates[-1]

        # 2. Fetch today's full market snapshot (fast ~5s) and append incrementally to daily_bars!
        snap = fetch_full_market_snapshot(td)
        if len(snap) < 4500:
            raise RuntimeError(f"Health gate failed: snapshot returned only {len(snap)} rows (<4500)")
        write_parquet_atomic(snap, get_parquet_dir("daily_bars").parent / "latest_snapshot.parquet")

        # Incrementally append today's valid Main-Board bars into partitioned daily_bars (computing limit/yizi/streak from yesterday)
        full_mkt_amt_tril = float(snap["amount"].fillna(0.0).sum()) / 1e12
        valid_snap = snap[(snap["close_raw"].notna()) & (snap["close_raw"] > 0) & (snap["board"].isin(["sh_main", "sz_main"]))].copy()
        if not valid_snap.empty and wh.has_table("daily_bars"):
            prev_td_df = wh.query("SELECT MAX(trade_date) AS d FROM daily_bars WHERE trade_date < ?", [td])
            prev_td = str(prev_td_df["d"].iloc[0]) if not prev_td_df.empty and prev_td_df["d"].iloc[0] else None
            # Auto-heal missed intermediate trading days if PC was off on prior weekday(s)!
            if prev_td and td in sh_dates and prev_td in sh_dates:
                gap_cnt = sh_dates.index(td) - sh_dates.index(prev_td) - 1
                if 1 <= gap_cnt <= 10:
                    try:
                        from src.jobs.catchup_sync import run_catchup_sync

                        log.info("Detected %d missed trading day(s) before %s; auto-healing local warehouse...", gap_cnt, td)
                        sync_r = run_catchup_sync(lookback_days=gap_cnt + 2, refresh_index=False)
                        if sync_r.get("incomplete_bars"):
                            degraded = True
                            log.error("Intermediate gap auto-heal incomplete (%s); marking run degraded!", sync_r.get("incomplete_bars"))
                        prev_td_df = wh.query("SELECT MAX(trade_date) AS d FROM daily_bars WHERE trade_date < ?", [td])
                        prev_td = str(prev_td_df["d"].iloc[0]) if not prev_td_df.empty and prev_td_df["d"].iloc[0] else prev_td
                    except Exception as exc:
                        log.warning("Intermediate gap auto-heal failed (continuing with today): %s", exc)
            prev_map = {}
            # Query EACH stock's latest prior bar (not just trade_date = prev_td) so suspended-resumed stocks never reset adj_factor to 1.0!
            prev_bars = wh.query(
                """
                SELECT code, close_raw, adj_factor, streak_days, trade_date AS prev_date
                FROM (
                    SELECT code, close_raw, adj_factor, streak_days, trade_date,
                           ROW_NUMBER() OVER (PARTITION BY code ORDER BY trade_date DESC) AS rn
                    FROM daily_bars
                    WHERE trade_date < ?
                )
                WHERE rn = 1
                """,
                [td],
            )
            if not prev_bars.empty:
                prev_map = prev_bars.set_index("code").to_dict("index")

            from src.infra.calendar import limit_down_price, limit_pct_threshold, limit_up_price

            lu_list, ld_list, yu_list, yd_list, st_list, af_list = [], [], [], [], [], []
            for _, r in valid_snap.iterrows():
                code = r["code"]
                board = r["board"]
                is_st = bool(r["is_st"])
                pc = float(r["pre_close_raw"]) if pd.notna(r["pre_close_raw"]) and r["pre_close_raw"] > 0 else float(r["close_raw"])
                o, h, l, c = float(r["open_raw"]), float(r["high_raw"]), float(r["low_raw"]), float(r["close_raw"])
                pct = float(r["pct"]) if pd.notna(r["pct"]) else 0.0
                vol_val = float(r["vol"]) if pd.notna(r["vol"]) else 0.0
                thresh = limit_pct_threshold(board, is_st) * 100.0 - 0.35
                up_px = limit_up_price(pc, board, is_st)
                dn_px = limit_down_price(pc, board, is_st)
                # Strict half-cent tolerance + vol > 0 prevents blown boards (e.g. 2.01 vs 2.02) and zombie 0-vol stocks from false is_limit_up!
                hit_up = (vol_val > 0) and (
                    (c >= up_px - 0.005 and abs(c - h) <= 0.005)
                    or (pct >= thresh and abs(c - h) <= 0.005)
                )
                hit_dn = (vol_val > 0) and (
                    (c <= dn_px + 0.005 and abs(c - l) <= 0.005)
                    or (pct <= -thresh and abs(c - l) <= 0.005)
                )
                prev_info = prev_map.get(code, {})
                prev_streak = int(prev_info.get("streak_days", 0)) if prev_info.get("prev_date") == prev_td else 0
                prev_c = float(prev_info.get("close_raw") or 0.0)
                prev_af = float(prev_info.get("adj_factor") or 1.0)
                if prev_c > 0 and pc > 0 and abs(pc - prev_c) > 0.005:
                    # Official exchange ex-rights / ex-dividend / split / rights-issue day!
                    af = prev_af * (prev_c / pc)
                elif prev_c > 0:
                    # Normal trading day: strictly constant adj_factor (zero rounding drift!)
                    af = prev_af
                else:
                    af = 1.0
                lu_list.append(int(hit_up))
                ld_list.append(int((not hit_up) and hit_dn))
                yu_list.append(int(hit_up and abs(o - h) <= 0.005 and abs(l - h) <= 0.005))
                yd_list.append(int((not hit_up) and hit_dn and abs(o - l) <= 0.005 and abs(h - l) <= 0.005))
                st_list.append(prev_streak + 1 if hit_up else 0)
                af_list.append(af)

            valid_snap["adj_factor"] = af_list
            valid_snap["is_limit_up"] = lu_list
            valid_snap["is_limit_down"] = ld_list
            valid_snap["is_yizi_up"] = yu_list
            valid_snap["is_yizi_down"] = yd_list
            valid_snap["streak_days"] = st_list
            keep_cols = [
                "trade_date", "code", "name", "board", "is_st", "industry",
                "open_raw", "high_raw", "low_raw", "close_raw", "adj_factor",
                "pct", "vol", "amount", "turnover", "pre_close_raw", "mktcap_float_yi",
                "is_limit_up", "is_limit_down", "is_yizi_up", "is_yizi_down", "streak_days",
            ]
            write_partitioned_by_year(valid_snap[keep_cols], "daily_bars", date_col="trade_date", dedup_keys=["trade_date", "code"])
            log.info("Appended %d incremental daily_bars for %s into Parquet warehouse", len(valid_snap), td)

        # Fetch today's limit-up pool (THS + EM coverage top-up if THS drops >5% of Main-Board limit-ups!)
        pool_df, pool_deg = fetch_limit_up_pool_safe(td)
        degraded = degraded or pool_deg
        try:
            mb_lu_cnt = int((valid_snap["is_st"] == 0).sum() and ((valid_snap["is_st"] == 0) & (valid_snap["is_limit_up"] == 1)).sum())
            ths_mb_codes = set(pool_df[pool_df["board"].isin(["sh_main", "sz_main"])]["code"].astype(str)) if not pool_df.empty else set()
            if mb_lu_cnt > 0 and len(ths_mb_codes) < mb_lu_cnt * 0.95:
                em_df = fetch_em_zt_fallback(td)
                if not em_df.empty:
                    missing_em = em_df[~em_df["code"].isin(set(pool_df["code"].astype(str)) if not pool_df.empty else set())]
                    if not missing_em.empty:
                        pool_df = pd.concat([pool_df, missing_em], ignore_index=True).drop_duplicates(subset=["code"], keep="first")
                        log.info("Topped up %d THS-missing limit-up stocks via EM fallback (total pool=%d)", len(missing_em), len(pool_df))
        except Exception as exc:
            log.warning("EM limit-up pool coverage top-up skipped: %s", exc)
        if not pool_df.empty:
            write_partitioned_by_year(pool_df, "limit_up_pool", date_col="trade_date", dedup_keys=["trade_date", "code"])
            # Reload merged full-day pool from Parquet so memory & disk stay 100% consistent!
            if wh.has_table("limit_up_pool"):
                pool_df = wh.query("SELECT * FROM limit_up_pool WHERE trade_date = ?", [td])
    else:
        full_mkt_amt_tril = None
        idx_df = wh.query("SELECT * FROM index_bars")
        sh_dates = sorted(idx_df[idx_df["index_key"] == "sh_main"]["trade_date"].unique().tolist())
        td = trade_date or sh_dates[-1]
        # Recover exact two-market total turnover (sh_main + sz_main) from index_bars on skip_fetch=True repairs!
        idx_td = idx_df[(idx_df["trade_date"] == td) & (idx_df["index_key"].isin(["sh_main", "sz_main"]))]
        if len(idx_td) >= 2 and "amount" in idx_td.columns:
            amt_sum = float(idx_td["amount"].fillna(0.0).sum()) / 1e12
            if amt_sum > 0.2:
                full_mkt_amt_tril = amt_sum
        pool_df = wh.query("SELECT * FROM limit_up_pool WHERE trade_date = ?", [td]) if wh.has_table("limit_up_pool") else pd.DataFrame()

    # Load recent 90 trading days of daily_bars for features & regime
    cutoff_idx = max(0, sh_dates.index(td) - 90) if td in sh_dates else max(0, len(sh_dates) - 90)
    beg_d = sh_dates[cutoff_idx]
    bars = wh.query(
        "SELECT * FROM daily_bars WHERE trade_date >= ? AND trade_date <= ? ORDER BY code, trade_date",
        [beg_d, td],
    )
    if bars.empty:
        raise RuntimeError(f"No daily_bars available up to {td}. Run backfill_warehouse first.")

    # 3. Compute 4-state Market Regime
    reg_hist = compute_market_regime_history(bars)
    today_reg_df = reg_hist[reg_hist["trade_date"] == td]
    if today_reg_df.empty:
        today_reg_df = reg_hist.tail(1)
    today_reg = today_reg_df.iloc[0].to_dict()
    if full_mkt_amt_tril is not None and full_mkt_amt_tril > 0:
        today_reg["mkt_amt_tril"] = round(full_mkt_amt_tril, 3)

    # Check personal cooldown STRICTLY from short-term closed positions (never polluted by LONG_CORE!)
    closed = ops.query_df(
        "SELECT pnl_pct FROM positions WHERE status='CLOSED' AND track != 'LONG_CORE' AND coalesce(account_type, 'SIM_SHORT') != 'LONG_CORE' ORDER BY exit_date"
    )
    recent_pnls = (closed["pnl_pct"].dropna() / 100.0).tolist() if not closed.empty else []
    recent_prems = reg_hist["zt_prem_close"].tail(5).tolist()
    cooldown = check_personal_cooldown(recent_pnls, recent_prems)
    today_reg["cooldown_active"] = int(cooldown)

    reg_cols = [
        "trade_date", "state", "max_board", "fb_cnt", "promo_2to3", "zt_prem_close",
        "nuclear_cnt", "dt_cnt", "mkt_amt_tril", "cap_zt_cnt", "track1_cap", "track2_cap",
        "cooldown_active", "reason",
    ]
    ops.upsert_df("regime_history", pd.DataFrame([{k: today_reg[k] for k in reg_cols}]))

    # 4. Join PIT holders via DuckDB ASOF JOIN (strictly effective_date <= trade_date!)
    today_main_lu = bars[(bars["trade_date"] == td) & (bars["is_st"] == 0) & (bars["is_limit_up"] == 1) & (bars["board"].isin(["sh_main", "sz_main"]))].copy()
    if today_main_lu.empty:
        log.info("No main-board non-ST limit-ups on %s", td)
        ops.execute(
            "INSERT OR REPLACE INTO job_runs VALUES (?,?,?,?,?,?,?,?,?)",
            (run_id, "post_close", td, started, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "OK", int(degraded), 0, "0 limit-ups"),
        )
        return {"trade_date": td, "regime": today_reg["state"], "candidates": 0}

    lu_codes = today_main_lu["code"].unique().tolist()
    if wh.has_table("holders_pit"):
        code_in = ",".join(f"'{c}'" for c in lu_codes)
        h_pit = wh.query(
            f"""
            SELECT h.code, h.free_float_locked_pct, h.inst_ratio_pct
            FROM (
                SELECT code, free_float_locked_pct, inst_ratio_pct,
                       ROW_NUMBER() OVER (PARTITION BY code ORDER BY effective_date DESC, end_date DESC) AS rn
                FROM holders_pit
                WHERE effective_date <= '{td}' AND code IN ({code_in})
            ) h
            WHERE h.rn = 1
            """
        )
    else:
        h_pit = pd.DataFrame(columns=["code", "free_float_locked_pct", "inst_ratio_pct"])

    # Compute rolling pre-event stats for each limit-up stock
    sub_bars = bars[bars["code"].isin(lu_codes)].sort_values(["code", "trade_date"]).copy()
    sub_bars["adj_c"] = sub_bars["close_raw"] * sub_bars["adj_factor"]
    sub_bars["amt_yi"] = sub_bars["amount"] / 1e8

    # Index maps for RegPressureEngine
    idx_maps = {
        k: grp.set_index("trade_date")["close"]
        for k, grp in idx_df.groupby("index_key")
    }

    # Same-day Shenwan industry Main-Board limit-up counts (aligns screening resonance with X-ray diagnosis!)
    ind_lu_counts = (
        today_main_lu[today_main_lu["industry"].notna() & (today_main_lu["industry"] != "UNKNOWN")]
        .groupby("industry")["code"]
        .nunique()
        .to_dict()
    )

    feat_rows = []
    for code, g in sub_bars.groupby("code"):
        g = g.reset_index(drop=True)
        g = compute_reg_pressure_series(g, idx_maps)
        last = g.iloc[-1]
        if last["trade_date"] != td:
            continue
        n = len(g)
        c_prev = g["adj_c"].iloc[-2] if n >= 2 else last["adj_c"]
        c_61 = g["adj_c"].iloc[max(0, n - 61)]
        c_7 = g["adj_c"].iloc[max(0, n - 7)]
        gain60_pre = (c_prev / c_61 - 1.0) if c_61 > 0 else 0.0
        pre5_gain = (c_prev / c_7 - 1.0) if c_7 > 0 else 0.0
        amt5_yi = g["amt_yi"].iloc[max(0, n - 6) : max(1, n - 1)].mean() if n >= 2 else last["amt_yi"]
        amt60_yi = g["amt_yi"].iloc[max(0, n - 61) : max(1, n - 1)].mean() if n >= 2 else last["amt_yi"]
        # Prior 10-day raw high (in today's unadjusted coordinate) to catch oversold-rebound overhead traps
        af_now = float(last["adj_factor"]) or 1.0
        high_10d = float((g["high_raw"] * g["adj_factor"]).iloc[max(0, n - 11) : max(1, n - 1)].max() / af_now) if n >= 2 else float(last["high_raw"])
        ind_name = str(last.get("industry") or "UNKNOWN")
        feat_rows.append(
            {
                "code": code,
                "name": last["name"],
                "board": last["board"],
                "industry": ind_name,
                "ind_lu_cnt": int(ind_lu_counts.get(ind_name, 1)),
                "close_raw": last["close_raw"],
                "high_10d": high_10d,
                "amount": last["amount"],
                "turnover": last["turnover"],
                "mktcap_float_yi": last["mktcap_float_yi"],
                "is_yizi_up": int(last["is_yizi_up"]),
                "boards": int(last["streak_days"]),
                "gain60_pre": gain60_pre,
                "pre5_gain": pre5_gain,
                "amt5_yi": amt5_yi,
                "amt60_yi": amt60_yi,
                "fb_cnt": int(today_reg["fb_cnt"]),
                "month": int(td[5:7]),
                "reg_status": last["reg_status"],
                "boards_left": last["boards_left"],
                "window_release_flag": int(last["window_release_flag"]),
            }
        )

    cand = pd.DataFrame(feat_rows).merge(h_pit, on="code", how="left")

    # Compute true PIT free float FIRST (deducting strategic locked shares!) BEFORE theme clustering!
    locked_s = cand["free_float_locked_pct"].fillna(35.0).clip(0.0, 85.0) if "free_float_locked_pct" in cand.columns else pd.Series(35.0, index=cand.index)
    cand["pit_free_yi"] = (cand["mktcap_float_yi"].fillna(0.0) * (1.0 - locked_s / 100.0)).clip(lower=0.0)

    # Merge THS/EM pool & run ThemeClusterEngine using TRUE pit_free_yi (never gross float!)
    if not pool_df.empty:
        pit_free_map = cand.set_index("code")["pit_free_yi"].to_dict()
        # Sync exact streak_days from daily_bars into pool_df where available so boards are accurate
        streak_map = cand.set_index("code")["boards"].to_dict()
        pool_work = pool_df.copy()
        pool_work["high_days"] = pool_work.apply(
            lambda x: f"{streak_map[x['code']]}连板" if x["code"] in streak_map and streak_map[x["code"]] >= 2 else x.get("high_days", "首板"),
            axis=1,
        )
        clustered, _ = cluster_daily_themes(pool_work, float_map=pit_free_map)
        cand = cand.merge(
            clustered[["code", "order_amount", "open_num", "first_time", "main_theme", "theme_cnt", "theme_tier", "role"]],
            on="code",
            how="left",
        )
        cand["seal_ratio"] = (cand["order_amount"].fillna(0.0) / 1e8) / (cand["mktcap_float_yi"].replace(0, np.nan))
        cand["main_theme"] = cand["main_theme"].fillna("独立/无主线")
        cand["theme_cnt"] = cand["theme_cnt"].fillna(1)
        cand["theme_tier"] = cand["theme_tier"].fillna("单点")
        cand["role"] = cand["role"].fillna("SOLO")
    else:
        cand["main_theme"] = "独立/无主线"
        cand["theme_cnt"] = 1
        cand["theme_tier"] = "单点"
        cand["role"] = "SOLO"
        cand["seal_ratio"] = 0.0

    # Pure PIT Capital Score
    cand = compute_pure_pit_capital_score(cand, use_pit_holders=not h_pit.empty)

    # Fetch recent announcements for limit-up pool (positive catalyst + negative veto)
    ann_df = pd.DataFrame()
    if not skip_fetch:
        try:
            ann_df = fetch_announcements_for_codes(lu_codes, trading_dates=sh_dates, workers=8, page_size=20)
            if not ann_df.empty:
                write_partitioned_by_year(ann_df, "announcements", date_col="effective_trade_date", dedup_keys=["ann_id"])
        except Exception as exc:
            log.warning("Announcement enrichment degraded: %s", exc)
            degraded = True
    elif wh.has_table("announcements"):
        ann_df = wh.query("SELECT * FROM announcements WHERE effective_trade_date <= ?", [td])

    cat_map: dict[str, str] = {}
    neg_map: dict[str, int] = {}
    if not ann_df.empty:
        # Always re-classify titles dynamically so historical dirty tags never leak into live screening!
        recls = ann_df["title"].map(classify_announcement_title)
        ann_df = ann_df.copy()
        ann_df["catalyst_type"] = [x[0] for x in recls]
        ann_df["is_neg_veto"] = [x[2] for x in recls]
        ann_df["is_serious_neg"] = ann_df["title"].astype(str).map(lambda t: int(bool(SERIOUS_NEG_PATTERN.search(t))))

        td_dt = pd.to_datetime(td)
        ann_df["pub_dt"] = pd.to_datetime(ann_df["publish_ts"].str[:10], errors="coerce")
        # Tight 7-day window for fresh positive catalysts; 5d general / 60d serious red-card negative veto!
        rec7 = ann_df[(ann_df["pub_dt"] <= td_dt) & (ann_df["pub_dt"] >= td_dt - pd.Timedelta(days=7))]
        rec5 = ann_df[(ann_df["pub_dt"] <= td_dt) & (ann_df["pub_dt"] >= td_dt - pd.Timedelta(days=5))]
        rec60 = ann_df[(ann_df["pub_dt"] <= td_dt) & (ann_df["pub_dt"] >= td_dt - pd.Timedelta(days=60))]

        for c, g in rec7.groupby("code"):
            cats = [x for x in g["catalyst_type"].unique() if x != "NONE"]
            if "L1_CONTROL_CHANGE" in cats:
                cat_map[c] = "L1_CONTROL_CHANGE"
            elif "L1_RESTRUCTURE" in cats:
                cat_map[c] = "L1_RESTRUCTURE"
            elif "L2_EQUITY_TRANSFER" in cats:
                cat_map[c] = "L2_EQUITY_TRANSFER"
        for c, g in rec5.groupby("code"):
            if (g["is_neg_veto"] == 1).any():
                neg_map[c] = 1
        for c, g in rec60.groupby("code"):
            if (g["is_serious_neg"] == 1).any():
                neg_map[c] = 1

    cand["catalyst_tag"] = cand["code"].map(cat_map).fillna("NONE")
    cand["neg_flag"] = cand["code"].map(neg_map).fillna(0).astype(int)

    # Dual-track assignment
    cand["track"] = np.where(
        (cand["role"] == "CAPACITY_CORE") | ((cand["pit_free_yi"] >= 35.0) & (cand["theme_cnt"].fillna(1) >= 3)),
        "TRACK2_CAPACITY",
        "TRACK1_RELAY",
    )

    # Build final <= 3 Action Card (always delete old signals first for idempotency when S0 clears card!)
    action_card = build_daily_action_card(td, cand, today_reg, cooldown_active=cooldown)
    if not action_card.empty and not skip_fetch:
        try:
            from src.strategy.risk_gate import batch_evaluate_risk_gate

            rg_map = batch_evaluate_risk_gate(action_card["code"].astype(str).tolist(), include_live_ann=True)
            for idx_ac, ac_row in action_card.iterrows():
                rg = rg_map.get(str(ac_row["code"]))
                if not rg:
                    continue
                if rg.get("status") == "RED":
                    why = "；".join((rg.get("red_reasons") or ["统一排雷一票否决"])[:2])
                    action_card.at[idx_ac, "neg_flag"] = 1
                    action_card.at[idx_ac, "action_note"] = f"🚨 统一排雷一票否决({why}) | {ac_row['action_note']}"
                elif rg.get("status") in ("YELLOW", "UNVERIFIED"):
                    why = "；".join((rg.get("yellow_reasons") or [rg.get("badge") or "排雷警示"])[:2])
                    action_card.at[idx_ac, "action_note"] = f"⚠️ 排雷警示({why}) | {ac_row['action_note']}"
        except Exception as rg_exc:
            log.warning("Post-close Action Card RiskGate enrichment skipped: %s", rg_exc)

    ops.execute("DELETE FROM daily_signals WHERE trade_date = ?", (td,))
    if not action_card.empty:
        ops.upsert_df("daily_signals", action_card)

    # Track 3: Scan Main-Board imminent reversal swing candidates (8-year 25k verified H6 + PIT inst<1% + px<=25!)
    rev_df = pd.DataFrame()
    try:
        all_h_pit = pd.DataFrame()
        if wh.has_table("holders_pit"):
            all_h_pit = wh.query(
                f"""
                SELECT code, free_float_locked_pct, inst_ratio_pct
                FROM (
                    SELECT code, free_float_locked_pct, inst_ratio_pct,
                           ROW_NUMBER() OVER (PARTITION BY code ORDER BY effective_date DESC, end_date DESC) AS rn
                    FROM holders_pit
                    WHERE effective_date <= '{td}'
                ) h
                WHERE h.rn = 1
                """
            )
        rev_df = scan_reversal_candidates(
            trade_date=td,
            bars=bars,
            holders_df=all_h_pit,
            top_n=5,
            enrich_live_apis=not skip_fetch,
        )
        ops.execute("DELETE FROM reversal_signals WHERE trade_date = ?", (td,))
        if not rev_df.empty:
            ops.upsert_df("reversal_signals", rev_df)
    except Exception as exc:
        log.warning("Track 3 reversal swing scan skipped: %s", exc)

    ops.execute(
        "INSERT OR REPLACE INTO job_runs VALUES (?,?,?,?,?,?,?,?,?)",
        (
            run_id,
            "post_close",
            td,
            started,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "OK",
            int(degraded),
            len(action_card),
            f"regime={today_reg['state']}, lu={len(cand)}, card={len(action_card)}, rev={len(rev_df)}",
        ),
    )
    log.info("Post-close %s done: regime=%s, limit_ups=%d, action_card=%d, reversals=%d", td, today_reg["state"], len(cand), len(action_card), len(rev_df))

    # Auto-grade live AI stock predictions (T+1 / T+3 / T+5 real returns!)
    try:
        from src.bot.prediction_tracker import grade_pending_predictions

        g_res = grade_pending_predictions(ops=ops)
        log.info("Live AI prediction grading: %s", g_res)
    except Exception as exc:
        log.warning("Live AI prediction grading skipped: %s", exc)

    # Auto-grade pending AI Investment Committee sessions (T+5 / T+20 / T+60) & refresh weights
    try:
        from src.ic.grader import grade_pending_ic_sessions

        ic_g = grade_pending_ic_sessions(ops=ops)
        if ic_g.get("graded_sessions", 0) > 0:
            log.info("AI IC session auto-grading: %s", ic_g)
    except Exception as exc:
        log.warning("AI IC session auto-grading skipped: %s", exc)

    return {
        "trade_date": td,
        "regime": today_reg["state"],
        "candidates": len(action_card),
        "reversals": len(rev_df),
        "card": action_card,
        "reversal_card": rev_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="15:35 Post-close Action Card job")
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--force", action="store_true", help="Bypass intraday 09:15-15:02 write guard")
    args = parser.parse_args()
    now = datetime.now()
    if not args.force and not args.skip_fetch and not args.date:
        if now.weekday() < 5 and "09:15" <= now.strftime("%H:%M") <= "15:02":
            log.warning("Blocked scheduled post_close during intraday trading (%s) to prevent bar pollution", now.strftime("%Y-%m-%d %H:%M"))
            return
    try:
        res = run_post_close(trade_date=args.date, skip_fetch=args.skip_fetch)
    except Exception as exc:
        log.exception("job_post_close failed")
        from src.infra.notifier import send_feishu_card

        send_feishu_card("🚨 15:35 盘后更新任务失败告警", f"盘后数仓增量更新异常：`{exc}`\n请检查网络或在飞书群发送 `立刻跑盘后` 重试。", header_color="red")
        raise
    if isinstance(res.get("card"), pd.DataFrame) and not res["card"].empty:
        print(res["card"][["code", "name", "track", "role", "stage", "main_theme", "capital_score", "reg_status", "boards_left", "open_min_px", "open_max_px", "pos_cap"]].to_string(index=False))
    else:
        print(f"Trade date {res['trade_date']} | Regime: {res['regime']} | 0 Action Card candidates (stay cash / wait).")


if __name__ == "__main__":
    main()
