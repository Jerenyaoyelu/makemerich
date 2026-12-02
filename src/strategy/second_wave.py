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

    results: list[dict[str, Any]] = []
    for c in ordered_codes:
        bars = wh.query(
            """
            SELECT trade_date, name, open_raw, high_raw, low_raw, close_raw, adj_factor, amount, turnover,
                   is_limit_up, streak_days, industry
            FROM daily_bars
            WHERE code = ?
            ORDER BY trade_date DESC
            LIMIT 25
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

        # Incorporate live quote if today is NOT yet in daily_bars
        q = live_qmap.get(c, {})
        use_live = bool(include_live_quotes and q and latest_td < today_ymd and float(q.get("last_px") or 0.0) > 0)
        pre_open_auction = False
        if use_live:
            cur_px = float(q["last_px"])
            pre_c = float(q.get("pre_close") or eod_close)
            chg_pct = ((cur_px / pre_c) - 1.0) * 100.0 if pre_c > 0 else 0.0
            raw_live_amt = float(q.get("auc_amt_yi") or 0.0)
            from src.bot.live_guardian import estimate_intraday_volume_projection

            proj_yi, mins = estimate_intraday_volume_projection(raw_live_amt, now)
            if proj_yi is not None and mins > 0:
                cur_amt_yi = float(proj_yi)
            else:
                # 09:25-09:29 pre-open call auction: NEVER divide raw auction amount by full-day peak!
                # Use prior trading day's full turnover for shrink reference & suppress READY_WATCH/BUY_SIGNAL until 09:30.
                pre_open_auction = True
                cur_amt_yi = eod_amt_yi
            # Dynamic intraday MA5 uses last 4 closed days + today's live price!
            ma5_live = float((adj_closes.tail(4).sum() + cur_px * cur_af) / 5.0 / cur_af)
            ma5_cur = ma5_live
            ma5_slope = ma5_cur - ma5_eod
            prev_high = float(pd.to_numeric(last_row.get("high_raw"), errors="coerce") or eod_close)
            prev_amt_yi = eod_amt_yi
            is_live_lu = chg_pct >= 9.7
            t_plus_n = 0 if is_live_lu else (eod_days_since_lu + 1)
            # Update peak_amt_yi if today is T+1/T+2 massive distribution day (only after 09:30 projection)
            if not pre_open_auction and t_plus_n in (1, 2) and cur_amt_yi > peak_amt_yi:
                peak_amt_yi = cur_amt_yi
            # Min shrinkage ratio seen in last 3 closed days (did it already shrink before today?)
            recent_amts = [float(x) / 1e8 for x in amt_col.tail(3).tolist() if float(x) > 0]
            min_recent_shrink = min((a / peak_amt_yi * 100.0) for a in recent_amts) if (peak_amt_yi > 0 and recent_amts) else 100.0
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
            recent_amts = [float(x) / 1e8 for x in amt_col.tail(3).tolist() if float(x) > 0]
            min_recent_shrink = min((a / peak_amt_yi * 100.0) for a in recent_amts) if (peak_amt_yi > 0 and recent_amts) else 100.0

        shrink_pct = (cur_amt_yi / peak_amt_yi * 100.0) if peak_amt_yi > 0 else 100.0
        target_shrink_yi = round(peak_amt_yi * 0.30, 2)
        above_ma5 = cur_px >= ma5_cur
        ma5_dist_pct = ((cur_px / ma5_cur) - 1.0) * 100.0 if ma5_cur > 0 else 0.0
        broke_prev_high = cur_px > prev_high and prev_high > 0
        vol_expand = (not pre_open_auction) and (prev_amt_yi > 0 and cur_amt_yi >= prev_amt_yi * 1.15)

        # Stage classification following the 3 hard rules
        if t_plus_n == 0:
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
            if pre_open_auction:
                stage_code = "WINDOW_WAIT"
                stage_label = f"🟡竞价观察(T+{t_plus_n}·待09:30量能确认)"
                next_action = f"当前为集合竞价阶段(按昨收量参考缩量比{shrink_pct:.0f}%)，开盘后盯紧动态MA5({ma5_cur:.2f})与前高({prev_high:.2f})承接"
                priority = 2
            elif above_ma5 and broke_prev_high and vol_expand and min_recent_shrink <= 45.0:
                stage_code = "BUY_SIGNAL"
                stage_label = f"🟢二波买点触发(T+{t_plus_n}放量破前高)"
                next_action = (
                    f"前3日曾缩量至峰量{min_recent_shrink:.0f}%，今日放量({shrink_pct:.0f}%)站上MA5({ma5_cur:.2f})并破前高({prev_high:.2f})！"
                    "可按轨四轻仓评估，止损设启动K线低点"
                )
                priority = 0
            elif shrink_pct <= 35.0 and above_ma5:
                stage_code = "READY_WATCH"
                stage_label = f"🟠一级预警(T+{t_plus_n}缩量站上MA5)"
                next_action = f"已缩量({shrink_pct:.0f}%)并站上动态MA5({ma5_cur:.2f})，距买点仅差放量突破前高({prev_high:.2f})"
                priority = 1
            elif shrink_pct <= 35.0:
                stage_code = "SHRUNK_BELOW_MA5"
                stage_label = f"🟡缩量待站MA5(T+{t_plus_n})"
                next_action = f"量能已缩至峰量{shrink_pct:.0f}%，等股价重新站上动态MA5({ma5_cur:.2f})"
                priority = 2
            else:
                stage_code = "WINDOW_WAIT"
                stage_label = f"🟡窗口观察(T+{t_plus_n}未缩量)"
                next_action = f"量能仍为峰量{shrink_pct:.0f}%（需≤30%即≤{target_shrink_yi:.1f}亿）且{'站上' if above_ma5 else '位于'}MA5({ma5_cur:.2f}){'上方' if above_ma5 else '下方'}"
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
