from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from src.infra.calendar import normalize_code
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB

log = get_logger("strategy.second_wave")


def _extract_watchlist_second_wave_codes(ops: OpsDB) -> dict[str, dict[str, Any]]:
    """Return user's explicitly tracked Track-4 / SHORT watchlist stocks."""
    wl = ops.list_watchlist()
    res: dict[str, dict[str, Any]] = {}
    if wl.empty:
        return res
    for _, r in wl.iterrows():
        c = normalize_code(str(r.get("code") or ""))
        if not c:
            continue
        bucket = str(r.get("bucket") or "SHORT").upper()
        note = str(r.get("note") or "")
        is_t4 = ("轨四" in note) or ("二波" in note) or (bucket == "SHORT")
        if is_t4:
            res[c] = {
                "code": c,
                "name": str(r.get("name") or c),
                "note": note,
                "in_watchlist": True,
                "explicit_t4": ("轨四" in note) or ("二波" in note),
            }
    return res


def _discover_recent_monster_leaders(wh: DuckDBWarehouse, lookback_days: int = 16, limit: int = 5) -> list[str]:
    """Auto-discover recent Main-Board monster leaders (>=4 streak or >=4 limit-ups in 10d) for Track-4 pool."""
    if not wh.has_table("daily_bars"):
        return []
    dates_df = wh.query(
        "SELECT DISTINCT trade_date FROM daily_bars ORDER BY trade_date DESC LIMIT ?",
        [lookback_days],
    )
    if dates_df.empty:
        return []
    min_date = str(dates_df["trade_date"].iloc[-1])
    latest_global_td = str(dates_df["trade_date"].iloc[0])
    df = wh.query(
        """
        SELECT code, MAX(streak_days) AS max_streak, SUM(is_limit_up) AS lu_cnt, MAX(trade_date) AS last_td
        FROM daily_bars
        WHERE trade_date >= ?
          AND board IN ('sh_main', 'sz_main')
          AND is_st = 0
        GROUP BY code
        HAVING (MAX(streak_days) >= 4 OR SUM(is_limit_up) >= 4)
           AND MAX(trade_date) = ?
        ORDER BY max_streak DESC, lu_cnt DESC
        LIMIT ?
        """,
        [min_date, latest_global_td, limit],
    )
    if df.empty:
        return []
    return [normalize_code(str(c)) for c in df["code"].tolist() if c]


def evaluate_second_wave_pool(
    ops: OpsDB | None = None,
    wh: DuckDBWarehouse | None = None,
    include_live_quotes: bool = False,
    auto_discover: bool = True,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Compute real-time/EOD Track-4 (Monster Stock Second-Wave) diagnostics for every pool stock.

    Tracks:
    - T+N trading days since last limit-up break (T+1~T+2 forbidden zone; T+3~T+10 active window)
    - Dynamic daily MA5 & slope (auto-updated every day, replacing static alerts)
    - Volume shrinkage ratio vs peak break-day turnover (target <= 30%)
    - Breakout trigger: shrunk stabilization followed by volume expansion breaking prev-day high above MA5
    """
    ops = ops or OpsDB()
    wh = wh or DuckDBWarehouse()
    now = now or datetime.now()
    today_ymd = now.strftime("%Y-%m-%d")

    if not wh.has_table("daily_bars"):
        return []

    wl_map = _extract_watchlist_second_wave_codes(ops)
    ordered_codes: list[str] = list(wl_map.keys())
    if auto_discover:
        for dc in _discover_recent_monster_leaders(wh, lookback_days=16, limit=5):
            if dc not in wl_map:
                ordered_codes.append(dc)

    if not ordered_codes:
        return []

    live_qmap: dict[str, dict[str, Any]] = {}
    if include_live_quotes:
        try:
            from src.collectors.auction_quote import fetch_auction_batch

            qdf = fetch_auction_batch(ordered_codes)
            if not qdf.empty and "code" in qdf.columns:
                live_qmap = qdf.set_index("code").to_dict("index")
        except Exception as exc:
            log.warning("Second-wave live quote fetch failed: %s", exc)

    # Preload index_bars (for exact RegPressure check), LIVE/EOD industry limit-up counts, and recent 15d negative announcements
    idx_maps: dict[str, pd.Series] = {}
    ind_lu_map: dict[str, int] = {}
    ind_lu_is_live = False
    neg_ann_map: dict[str, str] = {}
    hhmm_now = now.strftime("%H:%M")
    is_trading_day_now = False
    if include_live_quotes and now.weekday() < 5:
        try:
            from src.bot.live_guardian import is_today_a_share_trading_day

            is_trading_day_now = is_today_a_share_trading_day(now)
        except Exception:
            is_trading_day_now = True
    is_live_session = bool(include_live_quotes and is_trading_day_now and ("09:25" <= hhmm_now <= "16:30"))
    try:
        if wh.has_table("index_bars"):
            idx_df = wh.query("SELECT trade_date, index_key, close FROM index_bars WHERE trade_date >= '2026-01-01' ORDER BY trade_date")
            if not idx_df.empty:
                idx_maps = {k: g.set_index("trade_date")["close"] for k, g in idx_df.groupby("index_key")}
        if is_live_session and hhmm_now >= "09:45":
            # P0/P1 fail-closed fix: during live trading / post-close-live, NEVER fall back to T-1 EOD industry limit-ups!
            ind_lu_is_live = True
            try:
                from src.bot.quant_tools import _compute_snapshot_breadth_and_industries, _get_live_market_snapshot_bundle

                snap_live, _, snap_status, _ = _get_live_market_snapshot_bundle()
                if (
                    snap_live is not None
                    and not snap_live.empty
                    and snap_status in ("INTRADAY", "MIDDAY_BREAK", "POST_CLOSE_LIVE")
                ):
                    live_stats = _compute_snapshot_breadth_and_industries(snap_live)
                    ind_df_live = live_stats.get("ind_lu_df")
                    if ind_df_live is not None and not ind_df_live.empty:
                        ind_lu_map = {
                            str(r["industry"]): int(r["lu_main_cnt"] or 0)
                            for _, r in ind_df_live.iterrows()
                        }
            except Exception as live_ind_exc:
                log.warning("Second-wave live industry limit-up lookup failed (%s); fail-closed ind_lu_map={}", live_ind_exc)
        elif is_live_session:
            # 09:25-09:44: early-open guard blocks BUY_SIGNAL anyway; keep live-mode fail-closed without T-1 fallback
            ind_lu_is_live = True
        else:
            lu_d = wh.query(
                """
                SELECT industry, COUNT(DISTINCT code) AS cnt
                FROM daily_bars
                WHERE trade_date = (SELECT MAX(trade_date) FROM daily_bars)
                  AND board IN ('sh_main', 'sz_main') AND is_st = 0 AND is_limit_up = 1
                GROUP BY industry
                """
            )
            if not lu_d.empty:
                ind_lu_map = {str(r["industry"]): int(r["cnt"] or 0) for _, r in lu_d.iterrows()}
        if wh.has_table("announcements") and ordered_codes:
            ph = ",".join("?" for _ in ordered_codes)
            from datetime import timedelta as _td

            since_15d = (now - _td(days=15)).strftime("%Y-%m-%d")
            ann_df = wh.query(
                f"SELECT code, publish_ts, title, is_neg_veto FROM announcements WHERE code IN ({ph}) AND substr(publish_ts, 1, 10) >= ? ORDER BY publish_ts DESC",
                ordered_codes + [since_15d],
            )
            if not ann_df.empty:
                for _, ar in ann_df.iterrows():
                    ac = normalize_code(str(ar["code"]))
                    ttl = str(ar.get("title") or "")
                    is_neg = int(ar.get("is_neg_veto") or 0) == 1 or any(
                        k in ttl for k in ("监管工作函", "立案", "问询函", "警示函", "减持", "停牌核查", "ST")
                    )
                    if is_neg and ac not in neg_ann_map:
                        neg_ann_map[ac] = f"[{str(ar.get('publish_ts') or '')[:10]}]{ttl[:36]}"
    except Exception as exc:
        log.warning("Second-wave risk gate preload skipped: %s", exc)

    # Unified RiskGate batch check (live dual-pledge + financials + 30d filings; skip on historical replay dates for strict PIT!)
    sw_risk_map: dict[str, dict[str, Any]] = {}
    is_historical_replay = now.date() != datetime.now().date()
    if ordered_codes and not is_historical_replay:
        try:
            from src.strategy.risk_gate import batch_evaluate_risk_gate

            sw_risk_map = batch_evaluate_risk_gate(ordered_codes, include_live_ann=True)
            for rc, rg in sw_risk_map.items():
                if rg.get("status") == "RED" and rc not in neg_ann_map:
                    why = "；".join((rg.get("red_reasons") or ["统一排雷一票否决"])[:2])
                    neg_ann_map[rc] = f"排雷一票否决:{why}"
        except Exception as rg_exc:
            log.warning("Second-wave Unified RiskGate skipped: %s", rg_exc)

    results: list[dict[str, Any]] = []
    for c in ordered_codes:
        bars = wh.query(
            """
            SELECT trade_date, code, name, board, is_st, open_raw, high_raw, low_raw, close_raw, adj_factor, amount, turnover,
                   is_limit_up, streak_days, industry
            FROM daily_bars
            WHERE code = ?
            ORDER BY trade_date DESC
            LIMIT 45
            """,
            [c],
        )
        if bars.empty or len(bars) < 5:
            continue
        bars = bars.sort_values("trade_date").reset_index(drop=True)
        latest_td = str(bars["trade_date"].iloc[-1])
        nm = str(bars["name"].iloc[-1] or wl_map.get(c, {}).get("name") or c)
        ind = str(bars["industry"].iloc[-1] or "")
        raw_af_series = pd.to_numeric(bars["adj_factor"], errors="coerce")
        raw_af_series = raw_af_series.where(raw_af_series > 0, 1.0).fillna(1.0)
        cur_af = float(raw_af_series.iloc[-1])
        close_series = pd.to_numeric(bars["close_raw"], errors="coerce").ffill().fillna(0.0)

        # Compute dynamic MA5 & previous-day MA5 using adj_factor-adjusted closes converted back to current raw scale
        adj_closes = close_series * raw_af_series
        ma5_eod = float(adj_closes.tail(5).mean() / cur_af)
        ma5_prev = float(adj_closes.iloc[-6:-1].mean() / cur_af) if len(bars) >= 6 else ma5_eod

        # Identify last limit-up bar in the recent 20 trading days (NaN-safe!)
        recent = bars.tail(20).reset_index(drop=True)
        lu_col = pd.to_numeric(recent["is_limit_up"], errors="coerce").fillna(0).astype(int)
        streak_col = pd.to_numeric(recent["streak_days"], errors="coerce").fillna(0).astype(int)
        amt_col = pd.to_numeric(recent["amount"], errors="coerce").fillna(0.0)
        lu_indices = recent.index[lu_col == 1].tolist()
        max_streak = int(streak_col.max()) if len(streak_col) else 0
        lu_cnt_20d = len(lu_indices)

        # Skip auto-discovered stocks that aren't true leaders or didn't have recent limit-ups
        in_wl = c in wl_map
        if not in_wl and (max_streak < 4 and lu_cnt_20d < 4):
            continue

        last_lu_idx = lu_indices[-1] if lu_indices else -1
        # Base trading days since last limit-up in closed bars
        eod_days_since_lu = (len(recent) - 1 - last_lu_idx) if last_lu_idx >= 0 else 99

        # Peak turnover around the top/break (from last_lu_idx through +3 bars)
        if last_lu_idx >= 0:
            peak_slice = amt_col.iloc[max(0, last_lu_idx) : min(len(recent), last_lu_idx + 4)]
            peak_amt_yi = float(peak_slice.max() or 0.0) / 1e8
        else:
            peak_amt_yi = float(amt_col.tail(8).max() or 0.0) / 1e8
        if peak_amt_yi <= 0:
            peak_amt_yi = float(amt_col.max() or 0.0) / 1e8

        last_row = recent.iloc[-1]
        prev_row = recent.iloc[-2] if len(recent) >= 2 else last_row
        eod_close = float(pd.to_numeric(last_row.get("close_raw"), errors="coerce") or 0.0)
        eod_amt_yi = float(amt_col.iloc[-1]) / 1e8

        # Compute daily pct_chg & detect nuclear limit-down crashes or yizi-up bars so they are NEVER mistaken for healthy shrink washout!
        rec_adj_c = pd.to_numeric(recent["close_raw"], errors="coerce") * pd.to_numeric(recent["adj_factor"], errors="coerce").where(lambda s: s > 0, 1.0).fillna(1.0)
        rec_pct = rec_adj_c.pct_change(1) * 100.0
        rec_hi = pd.to_numeric(recent["high_raw"], errors="coerce").fillna(0.0)
        rec_lo = pd.to_numeric(recent["low_raw"], errors="coerce").fillna(0.0)
        rec_cl = pd.to_numeric(recent["close_raw"], errors="coerce").fillna(0.0)

        def _healthy_post_break_shrink(end_exclusive_idx: int) -> tuple[float, bool]:
            """Compute minimum shrink ratio STRICTLY AFTER last_lu_idx, excluding limit-down crashes & yizi-up days."""
            start_i = (last_lu_idx + 1) if last_lu_idx >= 0 else max(0, end_exclusive_idx - 3)
            start_i = max(start_i, end_exclusive_idx - 4)
            healthy_ratios: list[float] = []
            had_ld_crash = False
            for idx_k in range(start_i, end_exclusive_idx):
                if idx_k < 0 or idx_k >= len(recent):
                    continue
                p_k = float(rec_pct.iloc[idx_k]) if pd.notna(rec_pct.iloc[idx_k]) else 0.0
                a_k = float(amt_col.iloc[idx_k]) / 1e8
                is_ld_bar = (p_k <= -9.5) or (p_k <= -8.8 and abs(float(rec_cl.iloc[idx_k]) - float(rec_lo.iloc[idx_k])) <= 0.02)
                is_yizi_lu = (p_k >= 9.5) and (abs(float(rec_hi.iloc[idx_k]) - float(rec_lo.iloc[idx_k])) <= 0.02)
                if is_ld_bar:
                    # Nuclear limit-down lockup shrinks volume artificially -> NEVER a healthy washout!
                    if last_lu_idx >= 0 and (idx_k - last_lu_idx) in (1, 2):
                        had_ld_crash = True
                    continue
                if is_yizi_lu or a_k <= 0 or peak_amt_yi <= 0:
                    continue
                healthy_ratios.append(a_k / peak_amt_yi * 100.0)
            return (min(healthy_ratios) if healthy_ratios else 100.0), had_ld_crash

        # Incorporate live quote ONLY on real trading days >=09:25 when today is NOT yet in daily_bars
        q = live_qmap.get(c, {})
        missing_live_quote_intraday = bool(
            is_live_session and latest_td < today_ymd and (not q or float(q.get("last_px") or 0.0) <= 0)
        )
        use_live = bool(
            is_live_session and q and latest_td < today_ymd and float(q.get("last_px") or 0.0) > 0
        )
        pre_open_auction = False
        early_open_vol_unsettled = False
        if use_live:
            cur_px = float(q["last_px"])
            pre_c = float(q.get("pre_close") or eod_close)
            chg_pct = ((cur_px / pre_c) - 1.0) * 100.0 if pre_c > 0 else 0.0
            raw_live_amt = float(q.get("auc_amt_yi") or 0.0)
            from src.bot.live_guardian import estimate_intraday_volume_projection

            proj_yi, mins = estimate_intraday_volume_projection(raw_live_amt, now)
            if proj_yi is not None and mins > 0:
                cur_amt_yi = float(proj_yi)
                # First 15 mins (09:30-09:44): intraday projected volume is too noisy to declare "shrink" standalone!
                if mins < 15:
                    early_open_vol_unsettled = True
            else:
                # 09:25-09:29 pre-open call auction: NEVER divide raw auction amount by full-day peak!
                pre_open_auction = True
                cur_amt_yi = eod_amt_yi
            ma5_live = float((adj_closes.tail(4).sum() + cur_px * cur_af) / 5.0 / cur_af)
            ma5_cur = ma5_live
            ma5_slope = ma5_cur - ma5_eod
            prev_high = float(pd.to_numeric(last_row.get("high_raw"), errors="coerce") or eod_close)
            prev_amt_yi = eod_amt_yi
            is_live_lu = chg_pct >= 9.7
            t_plus_n = 0 if is_live_lu else (eod_days_since_lu + 1)
            if not pre_open_auction and t_plus_n in (1, 2) and cur_amt_yi > peak_amt_yi:
                peak_amt_yi = cur_amt_yi
            min_recent_shrink, had_ld_crash = _healthy_post_break_shrink(len(recent))
        else:
            cur_px = eod_close
            pre_c = float(pd.to_numeric(prev_row.get("close_raw"), errors="coerce") or eod_close)
            chg_pct = ((cur_px / pre_c) - 1.0) * 100.0 if pre_c > 0 else 0.0
            cur_amt_yi = eod_amt_yi
            ma5_cur = ma5_eod
            ma5_slope = ma5_eod - ma5_prev
            prev_high = float(pd.to_numeric(prev_row.get("high_raw"), errors="coerce") or pre_c)
            prev_amt_yi = float(amt_col.iloc[-2]) / 1e8 if len(amt_col) >= 2 else eod_amt_yi
            t_plus_n = eod_days_since_lu
            # Exclude today's bar itself when checking prior washout before today's breakout!
            min_recent_shrink, had_ld_crash = _healthy_post_break_shrink(len(recent) - 1)

        shrink_pct = (cur_amt_yi / peak_amt_yi * 100.0) if peak_amt_yi > 0 else 100.0
        target_shrink_yi = round(peak_amt_yi * 0.30, 2)
        above_ma5 = cur_px >= ma5_cur
        ma5_dist_pct = ((cur_px / ma5_cur) - 1.0) * 100.0 if ma5_cur > 0 else 0.0
        broke_prev_high = cur_px > prev_high and prev_high > 0
        vol_expand = (not pre_open_auction) and (prev_amt_yi > 0 and cur_amt_yi >= prev_amt_yi * 1.15)
        is_today_ld = (chg_pct <= -9.5)
        vwap_px = float(q.get("vwap") or 0.0) if use_live else 0.0
        vwap_ok = (not use_live) or (vwap_px <= 0) or (cur_px >= vwap_px * 0.997)

        # Hard risk gates: negative announcements, RegPressure RED/YELLOW, and isolated Shenwan industry (<=1 limit-up)
        neg_veto_title = neg_ann_map.get(c, "")
        reg_status = "GREEN"
        boards_left = 9.0
        if idx_maps and "board" in bars.columns:
            try:
                from src.features.reg_pressure import compute_reg_pressure_series

                rp_df = compute_reg_pressure_series(bars, idx_maps)
                if not rp_df.empty:
                    reg_status = str(rp_df["reg_status"].iloc[-1] or "GREEN")
                    boards_left = float(rp_df["boards_left"].iloc[-1] or 9.0)
            except Exception:
                pass
        ind_lu_cnt = int(ind_lu_map.get(ind, 0))

        # Stage classification with strict risk gates (P0-1 fixed: NEVER false-trigger BUY_SIGNAL on limit-down/vetoed/isolated stocks!)
        if neg_veto_title or reg_status == "RED":
            stage_code = "VETOED"
            veto_why = neg_veto_title or f"监管异动RED(剩{boards_left:.1f}板)"
            stage_label = f"🚫红牌否决({veto_why})"
            next_action = f"触发一票否决（{veto_why}），严禁参与二波博弈"
            priority = 6
        elif t_plus_n == 0:
            stage_code = "SEALING"
            stage_label = "⚪封板中(待断板起算T+1)"
            next_action = "继续观察，断板后再起算T+1，封板期间严禁追高"
            priority = 4
        elif t_plus_n in (1, 2):
            stage_code = "FORBIDDEN"
            stage_label = f"🔴禁区(T+{t_plus_n}严禁触碰)"
            next_action = f"核按钮高发禁区，等进入T+3且缩量≤{target_shrink_yi:.1f}亿再评估"
            priority = 3
        elif 3 <= t_plus_n <= 10:
            if missing_live_quote_intraday:
                stage_code = "WINDOW_WAIT"
                stage_label = f"🟡实时盘口缺失(T+{t_plus_n}·待恢复)"
                next_action = f"停牌或盘中实时报价暂缺，禁止用T-1数据触发买点/预警（参考动态MA5={ma5_cur:.2f}）"
                priority = 2
            elif pre_open_auction:
                stage_code = "WINDOW_WAIT"
                stage_label = f"🟡竞价观察(T+{t_plus_n}·待09:30量能确认)"
                next_action = f"当前为集合竞价阶段(按昨收量参考缩量比{shrink_pct:.0f}%)，开盘后盯紧动态MA5({ma5_cur:.2f})与前高({prev_high:.2f})承接"
                priority = 2
            elif is_today_ld:
                stage_code = "WINDOW_WAIT"
                stage_label = f"🔴跌停核按钮(T+{t_plus_n}禁碰)"
                next_action = "今日跌停封死属核按钮缩量，绝非洗盘，严禁接飞刀"
                priority = 4
            elif above_ma5 and broke_prev_high and vol_expand and min_recent_shrink <= 35.0 and not (had_ld_crash and t_plus_n <= 3):
                # P0 fix: block false BUY_SIGNAL during first 15 minutes (09:30-09:44 early-open head-fakes)
                # or when price has already slipped back below intraday VWAP!
                ind_scope_lbl = "今日实时同业" if ind_lu_is_live else "T-1同业"
                if early_open_vol_unsettled:
                    stage_code = "WINDOW_WAIT"
                    stage_label = f"🟡早盘试探破高(T+{t_plus_n}·待09:45后确认承接)"
                    next_action = (
                        f"开盘前15分钟脉冲上穿前高({prev_high:.2f})但量能未稳，严禁早盘假突破追高，"
                        f"须待09:45后仍站稳MA5({ma5_cur:.2f})/分时均线且{ind_scope_lbl}[{ind}]共振≥2家再触发买点"
                    )
                    priority = 2
                elif not vwap_ok:
                    stage_code = "WINDOW_WAIT"
                    stage_label = f"🟡冲高破均线回落(T+{t_plus_n}·分时承接转弱)"
                    next_action = (
                        f"虽触及前高({prev_high:.2f})但现价({cur_px:.2f})已跌破分时均线({vwap_px:.2f})，属冲高回落假突破，严禁追买"
                    )
                    priority = 2
                elif reg_status == "YELLOW" and boards_left <= 2.5:
                    stage_code = "RISK_WARN"
                    stage_label = f"⚠️异动高危(T+{t_plus_n}·YELLOW剩{boards_left:.1f}板禁追)"
                    next_action = f"虽破前高但监管异动已YELLOW(距红线仅{boards_left:.1f}板)，极易停牌核查，严禁追买"
                    priority = 3
                elif ind_lu_cnt <= 1:
                    stage_code = "ISOLATED_WATCH"
                    stage_label = f"🟡孤立反抽(T+{t_plus_n}·{ind_scope_lbl}涨停仅{ind_lu_cnt}家)"
                    next_action = f"前日健康缩量至{min_recent_shrink:.0f}%且破前高，但{ind_scope_lbl}[{ind}]仅{ind_lu_cnt}家涨停属孤立单点，仅观察不给🟢买点"
                    priority = 2
                elif sw_risk_map.get(c, {}).get("status") in ("YELLOW", "UNVERIFIED"):
                    rg_c = sw_risk_map[c]
                    why_y = "；".join((rg_c.get("yellow_reasons") or [rg_c.get("badge") or "排雷未全绿"])[:2])
                    stage_code = "RISK_WARN"
                    stage_label = f"⚠️排雷高危警示(T+{t_plus_n}·禁直接🟢)"
                    next_action = f"虽破前高但触发统一排雷警示（{why_y}），按风控纪律降级观察、禁止直接给🟢买点"
                    priority = 3
                else:
                    stage_code = "BUY_SIGNAL"
                    stage_label = f"🟢二波买点触发(T+{t_plus_n}放量破前高)"
                    next_action = (
                        f"断板后曾健康缩量至峰量{min_recent_shrink:.0f}%，今日放量({shrink_pct:.0f}%)站上MA5({ma5_cur:.2f})并破前高({prev_high:.2f})，"
                        f"{ind_scope_lbl}[{ind}]{ind_lu_cnt}家共振！可按轨四轻仓评估，止损设启动K线低点"
                    )
                    priority = 0
            elif (
                shrink_pct <= 35.0
                and above_ma5
                and not is_today_ld
                and chg_pct > -4.0
                and vwap_ok
                and not (had_ld_crash and t_plus_n <= 3)
                and (not early_open_vol_unsettled or min_recent_shrink <= 35.0)
            ):
                if reg_status == "YELLOW" and boards_left <= 2.5:
                    stage_code = "RISK_WARN"
                    stage_label = f"⚠️异动高危(T+{t_plus_n}·YELLOW剩{boards_left:.1f}板禁追)"
                    next_action = f"虽缩量站上MA5但监管异动已YELLOW(距红线仅{boards_left:.1f}板)，极易停牌核查，严禁介入"
                    priority = 3
                else:
                    stage_code = "READY_WATCH"
                    stage_label = f"🟠一级预警(T+{t_plus_n}缩量站上MA5)"
                    next_action = f"已健康缩量({shrink_pct:.0f}%)并站上动态MA5({ma5_cur:.2f})，距买点仅差放量突破前高({prev_high:.2f})"
                    priority = 1
            elif (
                shrink_pct <= 35.0
                and not is_today_ld
                and (not early_open_vol_unsettled or min_recent_shrink <= 35.0)
            ):
                stage_code = "SHRUNK_BELOW_MA5"
                stage_label = f"🟡缩量待站MA5(T+{t_plus_n})"
                next_action = f"量能已缩至峰量{shrink_pct:.0f}%，等股价重新站上动态MA5({ma5_cur:.2f})"
                priority = 2
            elif early_open_vol_unsettled and shrink_pct <= 35.0 and not is_today_ld:
                stage_code = "WINDOW_WAIT"
                stage_label = f"🟡早盘量能未稳(T+{t_plus_n}·待09:45后确认缩量)"
                next_action = (
                    f"开盘前15分钟折算量能波动大（前日最小缩量比{min_recent_shrink:.0f}%仍>35%），"
                    f"09:45后再核验是否真缩量≤{target_shrink_yi:.1f}亿，动态MA5={ma5_cur:.2f}"
                )
                priority = 2
            else:
                stage_code = "WINDOW_WAIT"
                ld_note = "（T+1/2曾核按钮跌停，需更充分换手筑底）" if had_ld_crash else ""
                stage_label = f"🟡窗口观察(T+{t_plus_n}未达健康缩量)"
                next_action = f"量能仍为峰量{shrink_pct:.0f}%（需健康缩量≤30%即≤{target_shrink_yi:.1f}亿）{ld_note}，动态MA5={ma5_cur:.2f}"
                priority = 2
        else:
            if not in_wl:
                continue
            stage_code = "EXPIRED"
            stage_label = f"⚫超窗待剔除(T+{t_plus_n})"
            next_action = "已超T+10二波窗口，建议移出轨四观察池"
            priority = 5

        results.append(
            {
                "code": c,
                "name": nm,
                "industry": ind,
                "in_watchlist": in_wl,
                "max_streak": max_streak,
                "lu_cnt_20d": lu_cnt_20d,
                "t_plus_n": t_plus_n,
                "cur_px": round(cur_px, 2),
                "chg_pct": round(chg_pct, 2),
                "ma5": round(ma5_cur, 2),
                "ma5_slope": round(ma5_slope, 3),
                "ma5_dist_pct": round(ma5_dist_pct, 2),
                "above_ma5": above_ma5,
                "prev_high": round(prev_high, 2),
                "peak_amt_yi": round(peak_amt_yi, 2),
                "cur_amt_yi": round(cur_amt_yi, 2),
                "target_shrink_yi": target_shrink_yi,
                "shrink_pct": round(shrink_pct, 1),
                "min_recent_shrink_pct": round(min_recent_shrink, 1),
                "stage_code": stage_code,
                "stage_label": stage_label,
                "next_action": next_action,
                "priority": priority,
                "is_live": use_live,
                "as_of": now.strftime("%H:%M") if use_live else latest_td,
            }
        )

    # Sort: watchlist items & higher-priority triggers first
    results.sort(key=lambda x: (x["priority"], 0 if x["in_watchlist"] else 1, -x["max_streak"]))
    return results


def format_second_wave_markdown_lines(items: list[dict[str, Any]], compact: bool = False) -> list[str]:
    """Format Track-4 second-wave pool status lines for Feishu scheduled cards or AI tool output."""
    if not items:
        return ["⚪ 当前轨四（前期妖股二波池）暂无观察标的。"]

    buy_cnt = sum(1 for x in items if x["stage_code"] == "BUY_SIGNAL")
    ready_cnt = sum(1 for x in items if x["stage_code"] == "READY_WATCH")
    lines: list[str] = [
        f"**🔥 轨四·前期妖股二波观察池（共 {len(items)} 只｜买点触发 `{buy_cnt}`｜一级预警 `{ready_cnt}`）**："
    ]
    cap = 5 if compact else 8
    for x in items[:cap]:
        src_tag = "📌自选" if x["in_watchlist"] else "🤖自动发现"
        ma_pos = "上方" if x["above_ma5"] else "下方"
        t_lbl = "封板中" if x["t_plus_n"] == 0 else f"T+{x['t_plus_n']}"
        if compact:
            lines.append(
                f"- **`{x['code']}` {x['name']}**（{src_tag}·{x['max_streak']}板｜`{t_lbl}`）{x['stage_label']}\n"
                f"  现价 `{x['cur_px']:.2f}`({x['chg_pct']:+.1f}%)｜动态MA5 `{x['ma5']:.2f}`({ma_pos}{x['ma5_dist_pct']:+.1f}%)｜量 `{x['cur_amt_yi']:.1f}亿`/峰 `{x['peak_amt_yi']:.1f}亿`(`{x['shrink_pct']:.0f}%`，目标≤`{x['target_shrink_yi']:.1f}亿`)"
            )
        else:
            min_sh_s = (
                f"；近3日最低曾缩至峰量`{x['min_recent_shrink_pct']:.0f}%`"
                if x.get("min_recent_shrink_pct") is not None and x["min_recent_shrink_pct"] < x["shrink_pct"] - 5
                else ""
            )
            lines.append(
                f"- **`{x['code']}` {x['name']}**（{src_tag}｜近20日最高`{x['max_streak']}板`/涨停`{x['lu_cnt_20d']}次`｜`{t_lbl}`｜数据:`{x['as_of']}`）\n"
                f"  状态：**{x['stage_label']}**\n"
                f"  价量：现价 `{x['cur_px']:.2f}`（`{x['chg_pct']:+.2f}%`）｜动态MA5 `{x['ma5']:.2f}`（在MA5{ma_pos} `{x['ma5_dist_pct']:+.1f}%`）｜前高 `{x['prev_high']:.2f}`\n"
                f"  缩量：当前/折算 `{x['cur_amt_yi']:.2f}亿` vs 峰量 `{x['peak_amt_yi']:.2f}亿`（占峰量 **`{x['shrink_pct']:.0f}%`**{min_sh_s}，缩量线 ≤30% 即 `≤{x['target_shrink_yi']:.1f}亿`）\n"
                f"  下一步：{x['next_action']}"
            )
    if buy_cnt == 0 and ready_cnt == 0:
        lines.append("→ *结论：当前 0 只到达二波买点，继续按纪律空仓观察，严禁在 T+1~T+2 禁区接飞刀。*")
    return lines


def sync_second_wave_price_alerts(
    ops: OpsDB | None = None,
    wh: DuckDBWarehouse | None = None,
) -> int:
    """Post-close auto-sync: update active Track-4 MA5 breakout alerts to the latest closed dynamic MA5 & 30% peak-volume target."""
    ops = ops or OpsDB()
    wh = wh or DuckDBWarehouse()
    alerts = ops.list_price_alerts(active_only=True)
    if alerts.empty:
        return 0
    sw_items = evaluate_second_wave_pool(ops=ops, wh=wh, include_live_quotes=False, auto_discover=True)
    if not sw_items:
        return 0
    sw_map = {str(x["code"]): x for x in sw_items}
    updated = 0
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for _, al in alerts.iterrows():
        c = str(al["code"])
        txt = str(al.get("action_text") or "")
        if c not in sw_map:
            continue
        if str(al.get("alert_type") or "").upper() != "BREAKOUT" and ("轨四" not in txt and "MA5" not in txt.upper()):
            continue
        item = sw_map[c]
        new_ma5 = round(float(item["ma5"]), 2)
        new_vol_yi = round(float(item["target_shrink_yi"]), 1)
        if new_ma5 <= 0:
            continue
        new_txt = (
            f"轨四二波第一步(自动日更@{item['as_of']})：{item['name']}站上动态MA5({new_ma5:.2f})。"
            f"站上≠买点，须先满足缩量≤{new_vol_yi:.1f}亿(峰量30%)+次日放量破前日高才是买点"
        )
        ops.execute(
            "UPDATE price_alerts SET trigger_px = ?, action_text = ? WHERE alert_id = ?",
            (new_ma5, new_txt, int(al["alert_id"])),
        )
        updated += 1
    if updated:
        log.info("Synced %d Track-4 dynamic MA5 price alerts", updated)
    return updated
