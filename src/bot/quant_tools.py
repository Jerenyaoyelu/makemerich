from __future__ import annotations

from datetime import datetime
import re
import threading
import time
from typing import Any

import pandas as pd

from src.bot.knowledge_base import query_stock_knowledge
from src.bot.live_guardian import build_holdings_brief_markdown, estimate_intraday_volume_projection
from src.collectors.auction_quote import fetch_auction_batch
from src.collectors.em_announcements import fetch_stock_announcements
from src.collectors.em_fundamentals import (
    fetch_capital_flow,
    fetch_stock_fundamentals,
    fetch_stock_lhb_seats,
)
from src.collectors.em_market import fetch_full_market_snapshot
from src.features.reg_pressure import compute_reg_pressure_series
from src.features.theme_cluster import cluster_daily_themes
from src.infra.calendar import normalize_code
from src.infra.config import get_parquet_dir, load_settings
from src.infra.http_client import build_session
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB
from src.strategy.exit_engine import evaluate_live_position_exit

log = get_logger("bot.quant_tools")

POLICY_KW_RE = re.compile(
    r"国务院|政治局|发改委|央行|人民银行|证监会|金融监管|财政部|工信部|商务部|住建部|科技部|国资委|"
    r"政策|降准|降息|消费|以旧换新|补贴|规划|指导意见|算力|半导体|芯片|人工智能|AI|机器人|商业航天|低空|并购重组|地产|化债|关税|美联储"
)

# Thread-safe in-memory TTL caches (eliminates 5s Eastmoney full-scan on every weekend/repeated query!)
_CACHE_LOCK = threading.Lock()
_MARKET_CACHE: tuple[float, str] = (0.0, "")
_MARKET_LAST_GOOD_INTRADAY: tuple[float, str, str] = (0.0, "", "")  # (ts, ymd, snap_block)
_NEWS_CACHE: tuple[float, str] = (0.0, "")
_SNAP_META_CACHE: tuple[float, dict[str, str], set[str]] = (0.0, {}, set())  # (mtime, name->code, valid_codes)


def _fetch_tencent_major_indices_line() -> str:
    """Ultra-fast (<0.1s) Tencent fallback for Shanghai/Shenzhen/ChiNext indices when Eastmoney times out."""
    try:
        with build_session() as s:
            r = s.get("https://qt.gtimg.cn/q=sh000001,sz399001,sz399006", timeout=4)
            r.encoding = "gbk"
            segs = []
            for ln in r.text.strip().splitlines():
                if '="' not in ln:
                    continue
                body = ln.split('="', 1)[1].rstrip('";')
                p = body.split("~")
                if len(p) > 37 and p[3]:
                    nm = p[1]
                    px = float(p[3])
                    pct = float(p[32]) if p[32] else 0.0
                    amt_yi = float(p[37]) / 1e4 if p[37] else 0.0  # 万元 -> 亿元
                    segs.append(f"{nm} {px:.2f}({pct:+.2f}%, 额{amt_yi:.0f}亿)")
            if segs:
                return f"【实时指数兜底（腾讯 {datetime.now().strftime('%H:%M')}）】" + " ｜ ".join(segs)
    except Exception:
        pass
    return ""


def _is_trading_hours() -> bool:
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    hhmm = now.strftime("%H:%M")
    return ("09:15" <= hhmm <= "11:35") or ("12:55" <= hhmm <= "15:10")


def _load_stock_meta_cache() -> tuple[dict[str, str], set[str]]:
    global _SNAP_META_CACHE
    snap_path = get_parquet_dir("daily_bars").parent / "latest_snapshot.parquet"
    if not snap_path.exists():
        return {}, set()
    mtime = snap_path.stat().st_mtime
    with _CACHE_LOCK:
        if _SNAP_META_CACHE[0] == mtime and _SNAP_META_CACHE[2]:
            return _SNAP_META_CACHE[1], _SNAP_META_CACHE[2]
    snap = pd.read_parquet(snap_path, columns=["code", "name"]).dropna(subset=["code"])
    codes = {normalize_code(c) for c in snap["code"].tolist()}
    # Sort names longest-first for unambiguous substring match
    pairs = sorted(
        [(str(n).strip(), normalize_code(c)) for c, n in zip(snap["code"], snap["name"]) if pd.notna(n) and len(str(n).strip()) >= 2],
        key=lambda x: len(x[0]),
        reverse=True,
    )
    name_to_code = dict(pairs)
    with _CACHE_LOCK:
        _SNAP_META_CACHE = (mtime, name_to_code, codes)
    return name_to_code, codes


def get_latest_trade_date() -> str:
    reg = OpsDB().query_df("SELECT MAX(trade_date) AS d FROM regime_history")
    if not reg.empty and pd.notna(reg["d"].iloc[0]):
        return str(reg["d"].iloc[0])
    return datetime.now().strftime("%Y-%m-%d")


def get_market_clock_banner(latest_trade_date: str | None = None) -> str:
    now = datetime.now()
    wd = now.weekday()
    wd_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][wd]
    hhmm = now.strftime("%H:%M")
    if wd >= 5:
        status = "周末休市（A股未开盘；下周一集合竞价尚未发生！）"
    elif hhmm < "09:15":
        status = "盘前（今日集合竞价尚未开始）"
    elif "09:15" <= hhmm < "09:30":
        status = "集合竞价时段"
    elif ("09:30" <= hhmm <= "11:30") or ("13:00" <= hhmm <= "15:00"):
        status = "A股盘中交易时段"
    elif "11:30" < hhmm < "13:00":
        status = "午间休市"
    else:
        status = "盘后已收盘"
    td = latest_trade_date or get_latest_trade_date()
    banner = f"【当前真实时间】{now.strftime('%Y-%m-%d %H:%M')}（{wd_cn} · {status}｜本地数仓最新已收盘交易日：{td}）"
    try:
        from src.jobs.catchup_sync import check_data_freshness

        is_fresh, warn_msg = check_data_freshness()
        if not is_fresh and warn_msg:
            banner += f"\n{warn_msg}"
    except Exception:
        pass
    return banner


def get_latest_policy_news_context(limit: int = 16) -> str:
    """Fetch real-time 7x24 Eastmoney + Sina financial/policy headlines (60s TTL cached)."""
    global _NEWS_CACHE
    now_ts = time.time()
    with _CACHE_LOCK:
        if now_ts - _NEWS_CACHE[0] < 60.0 and _NEWS_CACHE[1]:
            return _NEWS_CACHE[1]

    items: list[tuple[int, str, str]] = []
    seen_prefix: set[str] = set()
    with build_session() as s:
        for col in (102, 103):
            try:
                r = s.get(
                    f"https://np-weblist.eastmoney.com/comm/web/getFastNewsList"
                    f"?client=web&biz=web_724&fastColumn={col}&sortEnd=&pageSize=20&req_trace=1",
                    timeout=6,
                ).json()
                for x in (r.get("data") or {}).get("fastNewsList") or []:
                    t = str(x.get("showTime") or "")[:16]
                    title = str(x.get("title") or "").strip()
                    summary = str(x.get("summary") or "").strip()
                    txt = title if len(title) >= 10 else summary[:110]
                    if not txt or txt[:20] in seen_prefix:
                        continue
                    seen_prefix.add(txt[:20])
                    prio = 2 if POLICY_KW_RE.search(txt) else 1
                    items.append((prio, t, txt))
            except Exception as exc:
                log.warning("EM 7x24 news col %s failed: %s", col, exc)

        try:
            r2 = s.get("https://zhibo.sina.com.cn/api/zhibo/feed?page=1&page_size=15&zhibo_id=152", timeout=6).json()
            feed_data = (r2.get("result") or {}).get("data") or {}
            for x in (feed_data.get("focus") or []) + ((feed_data.get("feed") or {}).get("list") or []):
                t = str(x.get("create_time") or "")[:16]
                txt = re.sub(r"<[^>]+>", "", str(x.get("rich_text") or "")).strip()[:120]
                if not txt or txt[:20] in seen_prefix:
                    continue
                seen_prefix.add(txt[:20])
                prio = 2 if POLICY_KW_RE.search(txt) else 1
                items.append((prio, t, txt))
        except Exception as exc:
            log.warning("Sina 7x24 news failed: %s", exc)

    if not items:
        return "【7×24 财经与政策快讯】暂未获取到最新快讯。"

    items.sort(key=lambda z: (z[0], z[1]), reverse=True)
    lines = ["【最新 7×24 政策与财经快讯（东财 + 新浪实时抓取）】"]
    for prio, t, txt in items[:limit]:
        tag = "🔥政策/主线" if prio == 2 else "📰快讯"
        lines.append(f"- [{t}] ({tag}) {txt}")
    res = "\n".join(lines)
    with _CACHE_LOCK:
        _NEWS_CACHE = (now_ts, res)
    return res


def get_realtime_market_context() -> str:
    """Gather full-market breadth + S0-S3 regime + THS mainline themes.
    Uses local snapshot on weekends/off-hours (instant <50ms) and 45s TTL cache during trading hours!
    """
    global _MARKET_CACHE
    ttl = 45.0 if _is_trading_hours() else 600.0
    now_ts = time.time()
    with _CACHE_LOCK:
        if now_ts - _MARKET_CACHE[0] < ttl and _MARKET_CACHE[1]:
            return _MARKET_CACHE[1]

    ops = OpsDB()
    wh = DuckDBWarehouse()
    reg = ops.query_df("SELECT * FROM regime_history ORDER BY trade_date DESC LIMIT 1")
    latest_td = str(reg["trade_date"].iloc[0]) if not reg.empty else datetime.now().strftime("%Y-%m-%d")
    parts: list[str] = []

    try:
        snap_path = get_parquet_dir("daily_bars").parent / "latest_snapshot.parquet"
        if not _is_trading_hours() and snap_path.exists():
            snap = pd.read_parquet(snap_path)
            snap_label = f"最近收盘行情快照（对应 {latest_td}，当前休市读取本地高速快照）"
        else:
            snap = fetch_full_market_snapshot(latest_td, workers=6)
            snap_label = f"实时全市场广度（{datetime.now().strftime('%H:%M')}）"

        valid = snap[snap["close_raw"].notna() & (snap["close_raw"] > 0)]
        up_cnt = int((valid["pct"] > 0).sum())
        dn_cnt = int((valid["pct"] < 0).sum())
        flat_cnt = int((valid["pct"] == 0).sum())
        med_pct = float(valid["pct"].median())
        tot_amt_tril = float(valid["amount"].sum()) / 1e12
        lu_approx = int(((valid["pct"] >= 9.7) & (valid["board"].isin(["sh_main", "sz_main"]))).sum() + ((valid["pct"] >= 19.5) & (valid["board"].isin(["gem", "star"]))).sum())
        ld_approx = int(((valid["pct"] <= -9.7) & (valid["board"].isin(["sh_main", "sz_main"]))).sum() + ((valid["pct"] <= -19.5) & (valid["board"].isin(["gem", "star"]))).sum())

        top_ind = (
            valid[valid["industry"] != "UNKNOWN"]
            .groupby("industry")
            .agg(n=("code", "size"), avg_pct=("pct", "mean"))
            .query("n >= 8")
            .sort_values("avg_pct", ascending=False)
            .head(6)
        )
        bot_ind = (
            valid[valid["industry"] != "UNKNOWN"]
            .groupby("industry")
            .agg(n=("code", "size"), avg_pct=("pct", "mean"))
            .query("n >= 8")
            .sort_values("avg_pct", ascending=True)
            .head(4)
        )
        top_str = "、".join(f"{idx}({r['avg_pct']:+.2f}%)" for idx, r in top_ind.iterrows())
        bot_str = "、".join(f"{idx}({r['avg_pct']:+.2f}%)" for idx, r in bot_ind.iterrows())
        snap_block = (
            f"【{snap_label}】有效标的 {len(valid)} 只｜上涨 {up_cnt} 家 / 下跌 {dn_cnt} 家 / 平盘 {flat_cnt} 家｜"
            f"全市场中位涨跌幅 {med_pct:+.2f}%｜两市总成交额 {tot_amt_tril:.2f} 万亿｜"
            f"近似涨停 {lu_approx} 家 / 跌停 {ld_approx} 家\n"
            f"【领涨行业】{top_str}\n"
            f"【领跌行业】{bot_str}"
        )
        parts.append(snap_block)
        if _is_trading_hours():
            with _CACHE_LOCK:
                global _MARKET_LAST_GOOD_INTRADAY
                _MARKET_LAST_GOOD_INTRADAY = (now_ts, datetime.now().strftime("%Y-%m-%d"), snap_block)
    except Exception as exc:
        idx_fb = _fetch_tencent_major_indices_line()
        if idx_fb:
            parts.append(idx_fb)
        today_ymd = datetime.now().strftime("%Y-%m-%d")
        with _CACHE_LOCK:
            lg_ts, lg_ymd, lg_block = _MARKET_LAST_GOOD_INTRADAY
        if lg_block and lg_ymd == today_ymd and (now_ts - lg_ts) <= 7200.0:
            parts.append(f"【全市场广度降级缓存（东财瞬断，复用今日盘中最近成功快照）】\n{lg_block}")
        else:
            parts.append(f"【全市场快照】东财拉取超时({exc})，请结合上方腾讯实时指数参考")

    if not reg.empty:
        r = reg.iloc[0]
        parts.append(
            f"【最新收盘情绪状态机 ({r['trade_date']})】状态={r['state']}｜最高连板={int(r['max_board'])}板｜"
            f"主板首板={int(r['fb_cnt'])}家｜3日2进3晋级率={float(r['promo_2to3'])*100:.1f}%｜"
            f"昨涨停今日溢价={float(r['zt_prem_close']):+.2f}%｜核按钮={int(r['nuclear_cnt'])}｜跌停={int(r['dt_cnt'])}｜"
            f"轨一上限={float(r['track1_cap'])*100:.0f}% / 轨二上限={float(r['track2_cap'])*100:.0f}%｜依据：{r['reason']}"
        )

    if wh.has_table("limit_up_pool"):
        latest_pd = wh.query("SELECT MAX(trade_date) AS d FROM limit_up_pool")["d"].iloc[0]
        if latest_pd:
            pool = wh.query("SELECT * FROM limit_up_pool WHERE trade_date = ?", [latest_pd])
            _, summary = cluster_daily_themes(pool)
            if not summary.empty:
                th_str = "；".join(
                    f"{r['theme']}[{int(r['theme_cnt'])}家|梯队{r['ladder']}|封单{r['total_seal_yi']}亿]"
                    for _, r in summary.head(6).iterrows()
                )
                parts.append(f"【最近涨停主线题材聚类 ({latest_pd})】{th_str}")

    res = "\n".join(parts)
    with _CACHE_LOCK:
        _MARKET_CACHE = (now_ts, res)
    return res


def resolve_stock_code_from_text(text: str) -> tuple[str | None, bool]:
    """Return (code_or_none, is_invalid_6digit).
    Uses cached snapshot metadata (zero iterrows!) and detects invalid 6-digit stock queries cleanly.
    """
    name_to_code, valid_codes = _load_stock_meta_cache()
    m = re.search(r"\b(\d{6})\b", text)
    if m:
        c = normalize_code(m.group(1))
        if not valid_codes or c in valid_codes:
            return c, False
        # Explicitly flag non-existent 6-digit code so we don't timeout 3 APIs or silently answer wrong!
        return c, True
    for nm, c in name_to_code.items():
        if nm in text:
            return c, False
    return None, False


def get_stock_xray_context(code: str) -> str:
    """Full 4-pillar X-ray diagnosis: quote + RegPressure + theme/dragon role + PIT holders + 30d announcements."""
    c = normalize_code(code)
    wh = DuckDBWarehouse()
    ops = OpsDB()
    parts = [f"【个股穿透诊断：{c}】"]

    # 1. Quote (accurately labeled when market is closed!)
    is_live = _is_trading_hours()
    q_label = "实时盘口" if is_live else "最近收盘盘口快照（当前休市，非今日实时交易）"
    amt_label = "今日累计成交额" if is_live else "收盘成交额"
    live_amt_yi = 0.0
    try:
        q = fetch_auction_batch([c])
        if not q.empty:
            r = q.iloc[0]
            live_amt_yi = float(r["auc_amt_yi"] or 0.0)
            parts.append(
                f"【{q_label}】{r['name']}({c}) 收盘/现价 {r['last_px']} 元｜开盘 {r['open_px']}({r['open_pct']:+.2f}%)｜"
                f"前收 {r['pre_close']}｜{amt_label} {live_amt_yi:.2f} 亿"
            )
    except Exception as exc:
        parts.append(f"【{q_label}】拉取失败({exc})")

    # 2. Local Parquet history + exact RegPressureEngine + explicit prev-day FULL volume & MA5/MA20
    if wh.has_table("daily_bars") and wh.has_table("index_bars"):
        bars = wh.query("SELECT * FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 70", [c])
        if not bars.empty:
            bars = bars.sort_values("trade_date").reset_index(drop=True)
            idx_df = wh.query("SELECT trade_date, index_key, close FROM index_bars WHERE trade_date >= ?", [bars["trade_date"].iloc[0]])
            idx_maps = {k: g.set_index("trade_date")["close"] for k, g in idx_df.groupby("index_key")}
            rp = compute_reg_pressure_series(bars, idx_maps)
            last = rp.iloc[-1]
            cur_af = float(last["adj_factor"] or 1.0)
            c_prev = last["close_raw"] * cur_af
            c_60_row = rp.iloc[-min(len(rp), 61)]
            c_60 = c_60_row["close_raw"] * c_60_row["adj_factor"]
            gain60 = (c_prev / c_60 - 1.0) * 100.0 if c_60 > 0 else 0.0
            prev_amt_yi = float(last.get("amount") or 0.0) / 1e8
            prev_turn = float(last.get("turnover") or 0.0)
            amt5_avg_yi = float(rp["amount"].tail(5).mean() / 1e8) if "amount" in rp.columns else prev_amt_yi
            ma5 = float((rp["close_raw"].tail(5) * rp["adj_factor"].tail(5)).mean() / cur_af) if len(rp) >= 5 else float(last["close_raw"])
            ma20 = float((rp["close_raw"].tail(20) * rp["adj_factor"].tail(20)).mean() / cur_af) if len(rp) >= 20 else ma5
            vol_proj_str = ""
            if _is_trading_hours() and live_amt_yi > 0 and prev_amt_yi > 0:
                proj_yi, mins = estimate_intraday_volume_projection(live_amt_yi)
                if proj_yi is not None and mins > 0:
                    vr = proj_yi / prev_amt_yi
                    vol_proj_str = f"｜今日盘中折算全天量≈{proj_yi:.2f}亿（对比昨日全天量比={vr:.2f}x，严禁拿盘中累计额直接当全天量）"
            # Same-day Main-Board industry limit-up resonance (proven high-alpha filter in PIT A/B eval!)
            ind_res_str = ""
            try:
                ind_lu = wh.query(
                    "SELECT COUNT(DISTINCT code) AS cnt, MAX(streak_days) AS mb FROM daily_bars WHERE trade_date = ? AND industry = ? AND is_st = 0 AND is_limit_up = 1 AND board IN ('sh_main', 'sz_main')",
                    [str(last["trade_date"]), str(last["industry"])],
                )
                if not ind_lu.empty:
                    icnt = int(ind_lu["cnt"].iloc[0] or 0)
                    imb = int(ind_lu["mb"].iloc[0] or 0)
                    rtag = "🔥主线强共振" if icnt >= 3 else "⚠️孤立单点/无板块梯队"
                    ind_res_str = f"｜同行业当日主板涨停={icnt}家(最高{imb}板·{rtag})"
            except Exception:
                pass
            today_ymd = datetime.now().strftime("%Y-%m-%d")
            amt_day_label = "当日全天成交额" if str(last["trade_date"]) == today_ymd else "上一交易日全天成交额"
            parts.append(
                f"【历史量价与监管异动 ({last['trade_date']})】申万行业={last['industry']}{ind_res_str}｜最新连板={int(last['streak_days'])}板｜"
                f"近60日涨幅={gain60:+.1f}%｜流通市值={float(last['mktcap_float_yi']):.1f}亿｜"
                f"{amt_day_label}={prev_amt_yi:.2f}亿(换手{prev_turn:.2f}%，5日均额{amt5_avg_yi:.2f}亿){vol_proj_str}｜"
                f"均线 MA5={ma5:.2f} / MA20={ma20:.2f}｜"
                f"监管异动状态={last['reg_status']}（10日偏离={float(last['dev_10d'] or 0)*100:+.1f}%，距10日+100%红线剩 {last['boards_left']} 板，"
                f"10日内普通异动={int(last['normal_anom_10d'])}次，卸包袱窗口={bool(last['window_release_flag'])}）"
            )

    # 3. Enrich with latest mainline theme & dragon role from daily_signals / limit_up_pool!
    sig = ops.query_df("SELECT * FROM daily_signals WHERE code = ? ORDER BY trade_date DESC LIMIT 1", (c,))
    if not sig.empty:
        sr = sig.iloc[0]
        parts.append(
            f"【系统作战卡定位 ({sr['trade_date']})】轨道={sr['track']}｜角色={sr['role']}｜身位={sr['stage']}｜"
            f"跨行业主题材={sr['theme_tier']}｜潜龙分={sr['capital_score']}｜负面否决={sr['neg_flag']}"
        )
    elif wh.has_table("limit_up_pool"):
        lp = wh.query("SELECT trade_date, high_days, first_time, open_num, limit_type, raw_reason FROM limit_up_pool WHERE code = ? ORDER BY trade_date DESC LIMIT 1", [c])
        if not lp.empty:
            lr = lp.iloc[0]
            parts.append(
                f"【最近涨停池记录 ({lr['trade_date']})】板位={lr['high_days']}｜板型={lr['limit_type']}｜首封={lr['first_time']}｜开板={lr['open_num']}次｜题材原因={lr['raw_reason']}"
            )

    # 4. Latest PIT holders
    if wh.has_table("holders_pit"):
        h = wh.query("SELECT * FROM holders_pit WHERE code = ? ORDER BY effective_date DESC LIMIT 1", [c])
        if not h.empty:
            hr = h.iloc[0]
            parts.append(
                f"【最新点时股东结构 (报告期 {hr['end_date']}, 披露 {hr['effective_date']})】"
                f"产业/大股东锁定={float(hr['free_float_locked_pct']):.1f}%｜公募+外资机构占比={float(hr['inst_ratio_pct']):.2f}%｜"
                f"私募={float(hr['private_fund_pct']):.2f}%｜第一大股东={hr['top1_holder']}({float(hr['top1_pct']):.1f}%)"
            )

    # 5. Recent Eastmoney announcements (positive catalyst + negative veto)
    try:
        ann = fetch_stock_announcements(c, page_size=12)
        if not ann.empty:
            neg_rows = ann[ann["is_neg_veto"] == 1]
            cat_rows = ann[ann["catalyst_type"] != "NONE"]
            # Always prioritize veto + catalyst rows before filling remaining recent titles (up to 8)
            important = ann[(ann["is_neg_veto"] == 1) | (ann["catalyst_type"] != "NONE")]
            others = ann[(ann["is_neg_veto"] == 0) & (ann["catalyst_type"] == "NONE")]
            shown = pd.concat([important, others], ignore_index=True).head(8)
            recent_titles = [
                f"  - [{r['publish_ts'][:10]}] ({r['catalyst_type']}{'|🚨负面否决' if r['is_neg_veto'] else ''}) {r['title']}"
                for _, r in shown.iterrows()
            ]
            parts.append(
                f"【近期东财公告（近{len(ann)}条）】命中硬催化 {len(cat_rows)} 条，命中负面排雷 {len(neg_rows)} 条：\n" + "\n".join(recent_titles)
            )
    except Exception as exc:
        parts.append(f"【近期公告】拉取失败({exc})")

    return "\n".join(parts)


def get_action_card_and_auction_context() -> str:
    ops = OpsDB()
    wh = DuckDBWarehouse()
    today = datetime.now().strftime("%Y-%m-%d")
    parts = []
    sigs = ops.query_df(
        "SELECT * FROM daily_signals WHERE trade_date = (SELECT MAX(trade_date) FROM daily_signals WHERE trade_date <= ?) ORDER BY neg_flag ASC, capital_score DESC",
        (today,),
    )
    if not sigs.empty:
        td = sigs["trade_date"].iloc[0]
        parts.append(f"【最新盘后筛选作战卡 ({td})】共 {len(sigs)} 只（含有效候选与晚间负面否决标的）：")
        for _, r in sigs.iterrows():
            c = str(r["code"])
            role_s = "独立/待核实" if pd.isna(r["role"]) or str(r["role"]).lower() == "nan" else str(r["role"])
            tier_s = "独立/无主线" if pd.isna(r["theme_tier"]) or str(r["theme_tier"]).lower() == "nan" else str(r["theme_tier"])
            neg_flag = int(r["neg_flag"])
            # Enrich PIT inst ratio
            inst_str = "未知"
            if wh.has_table("holders_pit"):
                h = wh.query("SELECT inst_ratio_pct, free_float_locked_pct FROM holders_pit WHERE code = ? ORDER BY effective_date DESC LIMIT 1", [c])
                if not h.empty:
                    inst_str = f"机构{float(h['inst_ratio_pct'].iloc[0]):.2f}%/锁定{float(h['free_float_locked_pct'].iloc[0]):.1f}%"
            # Enrich exact negative announcement title if vetoed
            neg_detail = ""
            if neg_flag == 1 and wh.has_table("announcements"):
                na = wh.query("SELECT publish_ts, title FROM announcements WHERE code = ? AND is_neg_veto = 1 ORDER BY publish_ts DESC LIMIT 2", [c])
                if not na.empty:
                    neg_detail = "｜触发负面公告：" + "；".join(f"[{x['publish_ts'][:10]}]{x['title']}" for _, x in na.iterrows())
            status_tag = "🚨[红牌一票否决-严禁买入]" if neg_flag == 1 else "✅[通过盘后门禁-待下交易日竞价确认]"
            total_yuan = float((load_settings().get("risk") or {}).get("account_total_yuan", 25000))
            # Compute actual available cash dynamically so LLM never falsely rejects affordable high-price stocks!
            open_df = ops.query_df("SELECT shares, entry_price, pos_pct FROM positions WHERE status = 'OPEN'")
            used_yuan = 0.0
            if not open_df.empty:
                for _, pr in open_df.iterrows():
                    sh = int(pr.get("shares") or 0)
                    ep = float(pr.get("entry_price") or 0.0)
                    used_yuan += (sh * ep) if (sh > 0 and ep > 0) else (total_yuan * float(pr.get("pos_pct") or 0.0))
            avail_cash_yuan = max(0.0, total_yuan - used_yuan)
            px_raw = float(r["price_raw"] or 0.0)
            cap_yuan = total_yuan * float(r["pos_cap"] or 0.12)
            one_lot_yuan = px_raw * 100.0
            max_lots = int(cap_yuan // one_lot_yuan) if one_lot_yuan > 0 else 0
            if max_lots >= 1:
                afford_str = f"可买≤{max_lots}手({max_lots*100}股)"
            elif one_lot_yuan <= avail_cash_yuan:
                lot_pct = (one_lot_yuan / total_yuan * 100.0) if total_yuan > 0 else 0.0
                afford_str = (
                    f"🏷️高价标的（1手需{one_lot_yuan:.0f}元，当前可用现金约{avail_cash_yuan:.0f}元完全买得起！仅略超建议单票比例上限{cap_yuan:.0f}元/占总资金{lot_pct:.1f}%；"
                    f"【严禁仅因高价或单票比例上限直接判❌不能进】，请单独保留并按股票自身质量如实给裁决，同时提示单手集中度风险）"
                )
            else:
                afford_str = f"⚠️超当前可用现金(1手需{one_lot_yuan:.0f}元 > 可用现金约{avail_cash_yuan:.0f}元)"
            track_hint = (
                "｜【轨二大盘中军评分说明：潜龙分按小盘妖股公式设计，大盘中军潜龙分天然偏低/为负，严禁拿潜龙分低否决轨二中军，应看主线涨停家数、2板换手质量与竞价承接】"
                if str(r["track"]) == "TRACK2_CAPACITY"
                else ""
            )
            px_lbl = "今日收盘" if str(td) == today else "信号日收盘"
            parts.append(
                f"- {status_tag} {c} {r['name']}（{r['track']}｜{role_s}｜{r['stage']}）\n"
                f"  题材：{tier_s}｜潜龙分：{r['capital_score']}｜真实自由盘：{r['pit_free_yi']}亿（{inst_str}）｜{px_lbl}：{px_raw:.2f}元{track_hint}\n"
                f"  监管异动：{r['reg_status']}（距10日+100%红线剩 {r['boards_left']} 板）｜公告催化：{r['catalyst_tag']}{neg_detail}\n"
                f"  下交易日09:25有效竞价区间：{r['open_min_px']}~{r['open_max_px']}元（竞价额 {r['auc_amt_min_yi']}~{r['auc_amt_max_yi']}亿）｜单票上限：{float(r['pos_cap'])*100:.0f}%（{afford_str}）\n"
                f"  系统纪律备注：{r['action_note']}"
            )
    dec = ops.query_df(
        "SELECT * FROM auction_decisions WHERE trade_date = (SELECT MAX(trade_date) FROM auction_decisions WHERE trade_date <= ?)",
        (today,),
    )
    now_dt = datetime.now()
    hhmm_now = now_dt.strftime("%H:%M")
    sig_td = str(sigs["trade_date"].iloc[0]) if not sigs.empty else ""
    if not dec.empty and (str(dec["trade_date"].iloc[0]) == today or now_dt.weekday() >= 5 or hhmm_now < "09:25"):
        td2 = dec["trade_date"].iloc[0]
        parts.append(f"【最近已发生的 09:25 竞价定盘 ({td2})】：")
        for _, r in dec.iterrows():
            parts.append(f"- [{r['decision']}] {r['code']} {r['name']} 开{r['open_px']}({r['open_pct']:+.2f}%)：{r['reason']}")
    elif now_dt.weekday() < 5 and ("09:25" <= hhmm_now <= "15:10") and not sigs.empty and sig_td < today:
        # Live Tencent fallback ONLY during active trading day for PRIOR-day's action card (NEVER post-close against tomorrow's card!)
        try:
            live_q = fetch_auction_batch(sigs["code"].astype(str).tolist())
            if not live_q.empty:
                qmap = live_q.set_index("code").to_dict("index")
                parts.append(f"【今日 ({today} {hhmm_now}) 作战卡实时开盘对照（腾讯盘口直连）】：")
                for _, sr in sigs.iterrows():
                    c = str(sr["code"])
                    q = qmap.get(c)
                    if not q or float(q.get("open_px") or 0) <= 0:
                        continue
                    opx = float(q["open_px"])
                    lpx = float(q["last_px"] or opx)
                    opct = float(q["open_pct"] or 0.0)
                    omin, omax = float(sr["open_min_px"]), float(sr["open_max_px"])
                    in_win = (omin <= opx <= omax) and int(sr["neg_flag"]) == 0
                    tag = "✅开盘落入有效区" if in_win else "❌开盘未达/超门槛(PASS)"
                    parts.append(
                        f"- [{tag}] {c} {sr['name']} 实际开盘 {opx:.2f}({opct:+.2f}%) / 现价 {lpx:.2f}（门槛 {omin:.2f}~{omax:.2f}）"
                    )
        except Exception:
            parts.append("【今日 09:25 竞价定盘】暂未写入定盘表，可发送 `立刻拉竞价` 强制刷新。")
    else:
        parts.append("【下个交易日 09:25 竞价定盘】尚未开盘，暂无竞价结果（严禁编造或提前假设竞价已发生！）。")

    # Strictly match latest regime_history trade_date so non-panic days NEVER serve weeks-old reversal signals!
    latest_reg_td = get_latest_trade_date()
    revs = ops.query_df(
        "SELECT * FROM reversal_signals WHERE trade_date = ? AND neg_flag = 0 ORDER BY score DESC LIMIT 3",
        (latest_reg_td,),
    )
    if not revs.empty:
        r_items = [
            f"{r['code']}{r['name']}({r['pattern_tag']}|开盘<={r['entry_max_px']}|5日收割)"
            for _, r in revs.iterrows()
        ]
        parts.append(f"【轨三·冰点错杀反转候选预览 ({latest_reg_td})】" + "；".join(r_items) + "（完整计划请调 get_reversal_candidates）")

    return "\n".join(parts) if parts else "当前尚无作战卡或竞价记录。"


def get_reversal_candidates_context(limit: int = 7) -> str:
    """Tool: read Track 3 Main-Board panic-reversal candidates (strictly aligned to latest closed trade_date)."""
    ops = OpsDB()
    latest_td = get_latest_trade_date()
    revs = ops.query_df(
        "SELECT * FROM reversal_signals WHERE trade_date = ? AND neg_flag = 0 ORDER BY score DESC LIMIT ?",
        (latest_td, int(limit)),
    )
    if revs.empty:
        return (
            f"【轨三（大盘大跌时抄底反弹波段）候选池 ({latest_td})】今日 0 只候选（非冰点日按纪律空等）。\n"
            "8年2.5万实盘组合回测证明：仅在大盘冰点（全市场恐慌普跌日：涨占比≤18% 或 3日中位≤-3.5%）买入"
            "「60日活跃趋势股(ret60≥0) + 5日急跌超跌(RSI6≤18) + PIT机构<1%（H6+PIT）」，"
            "2019–2026年洗净数仓复验 2.5万→5.55万（+121.8%，单笔净均值+1.72%）。非冰点日绝不强行开仓！"
        )
    lines = [f"【轨三（大盘大跌时抄底反弹波段）候选 ({latest_td})】共 {len(revs)} 只（主池≤25元，优质高价票单独标注呈现）："]
    total_yuan = float((load_settings().get("risk") or {}).get("account_total_yuan", 25000))
    for _, r in revs.iterrows():
        n3 = float(r.get("main_net_3d_yi") or 0.0)
        px = float(r["close_raw"] or 0.0)
        cap_yuan = total_yuan * float(r["pos_cap"] or 0.25)
        one_lot = px * 100.0
        lots = int(cap_yuan // one_lot) if one_lot > 0 else 0
        lot_hint = (
            f"预算≤`{cap_yuan:.0f}`元≈`{lots}`手"
            if lots >= 1
            else f"🏷️高价标的：1手需`{one_lot:.0f}`元(占总资金`{one_lot/total_yuan*100:.1f}%`，略超建议单票上限`{cap_yuan:.0f}`元，破例买1手需更严守风控)"
        )
        lines.append(
            f"- **{r['code']} {r['name']}**（{r['industry']}｜形态：`{r['pattern_tag']}`｜综合分 `{float(r['score']):.1f}`）\n"
            f"  收盘 `{px:.2f}`（当日 `{float(r['pct']):+.2f}%`｜60日回撤 `{float(r['drawdown_60d']):.1f}%`｜RSI14 `{float(r['rsi14']):.1f}`｜近3日主力 `{n3:+.2f}亿`）\n"
            f"  执行计划：次日开盘 ≤ **`{float(r['entry_max_px']):.2f}`** 单笔下单（{lot_hint}，忌分批吃5元最低佣金）｜持有满 5 交易日收割｜极端-15%黑天鹅线 `{float(r['stop_loss_px']):.2f}`\n"
            f"  纪律：{r['action_note']}"
        )
    return "\n".join(lines)


def get_positions_context() -> str:
    ops = OpsDB()
    wh = DuckDBWarehouse()
    cfg_risk = load_settings().get("risk") or {}
    total_yuan = float(cfg_risk.get("account_total_yuan", 25000))
    pos = ops.query_df("SELECT * FROM positions WHERE status = 'OPEN' ORDER BY entry_date DESC")
    alerts = ops.list_price_alerts(active_only=True)
    if pos.empty:
        base = f"【当前持仓】空仓（0 只 OPEN 持仓｜参考总资产 {total_yuan:.0f} 元，可用现金 100%）。"
        if not alerts.empty:
            al_str = "；".join(
                f"#{int(a['alert_id'])} {a['code']}{a['name']} {'≥' if a['direction']=='GTE' else '≤'}{a['trigger_px']}({a['action_text']})"
                for _, a in alerts.head(6).iterrows()
            )
            base += f"\n【已激活的自动价格提醒】{al_str}"
        return base

    long_pct = 0.0
    short_pct = 0.0
    lines = [f"【当前持仓】共 {len(pos)} 只："]
    for _, p in pos.iterrows():
        latest_bar = {"close_raw": float(p["entry_price"]), "is_limit_up": 0, "is_limit_down": 0}
        ma5 = None
        if wh.has_table("daily_bars"):
            b = wh.query("SELECT close_raw, adj_factor, is_limit_up, is_limit_down FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 5", [p["code"]])
            if not b.empty:
                latest_bar = b.iloc[0].to_dict()
                if len(b) >= 5:
                    cur_af = float(b["adj_factor"].iloc[0]) or 1.0
                    ma5 = float((b["close_raw"] * b["adj_factor"]).mean() / cur_af)
        adv = evaluate_live_position_exit(p.to_dict(), latest_bar, ma5=ma5)
        acc = str(p.get("account_type") or p["track"])
        sh = int(p.get("shares") or 0)
        pp = float(p.get("pos_pct") or 0.0)
        if acc == "LONG_CORE" or str(p["track"]) == "LONG_CORE":
            long_pct += pp
        elif acc != "SIM_SHORT":
            short_pct += pp
        sh_s = f"｜{sh}股" if sh > 0 else ""
        rnote = str(p.get("review_note") or "").strip()
        rn_s = f"｜备注：{rnote[:120]}" if rnote else ""
        lines.append(
            f"- #{int(p['pos_id'])} {p['code']} {p['name']} (账户:{acc} / 轨道:{p['track']}) "
            f"成本{float(p['entry_price']):.2f}{sh_s} 仓位{pp*100:.0f}%{rn_s} → 指令 `{adv.action}`：{adv.reason}"
        )

    # Explicit separated dual-track capital accounting (NEVER deduct LONG_CORE from TRACK1_RELAY cap!)
    cash_pct = max(0.0, 1.0 - long_pct - short_pct)
    cash_yuan = total_yuan * cash_pct
    t1_single_yuan = min(cash_yuan, total_yuan * float(cfg_risk.get("track1_single_pos_cap", 0.12)))
    t3_single_yuan = min(cash_yuan, total_yuan * float(cfg_risk.get("track3_single_pos_cap", 0.15)))
    lines.append(
        f"【双轨资金池独立核算（严禁把长线底仓从短线轨一上限里重复扣减！）】"
        f"参考总资产≈{total_yuan:.0f}元｜长线底仓已用 {long_pct*100:.0f}%｜实盘短线已用 {short_pct*100:.0f}%｜"
        f"剩余可用现金≈{cash_yuan:.0f}元({cash_pct*100:.0f}%)｜轨一单票上限≈{t1_single_yuan:.0f}元 / 轨三反转单票上限≈{t3_single_yuan:.0f}元"
    )
    if not alerts.empty:
        al_lines = [
            f"  - #{int(a['alert_id'])} {a['code']} {a['name']} [{'≥' if a['direction']=='GTE' else '≤'}{float(a['trigger_px']):.2f}元 · {a['alert_type']}] {a['action_text']}"
            for _, a in alerts.head(10).iterrows()
        ]
        lines.append("【盘中自动盯盘价格提醒（已生效，触价自动推飞书卡片）】\n" + "\n".join(al_lines))
    else:
        lines.append("【盘中自动盯盘价格提醒】当前 0 条（可用 add_price_alert 为持仓设置真实盘中自动止损/止盈推送）。")
    return "\n".join(lines)


def _resolve_single_stock(stock: str) -> tuple[str | None, str, bool]:
    """Resolve user stock name or 6-digit code into (code, display_name, is_invalid)."""
    code, is_inv = resolve_stock_code_from_text(str(stock or "").strip())
    if not code or is_inv:
        return code, "", is_inv
    name_to_code, _ = _load_stock_meta_cache()
    code_to_name = {v: k for k, v in name_to_code.items()}
    return code, code_to_name.get(code, ""), False


def get_stock_fundamentals_context(stock: str) -> str:
    """Tool: live valuation + latest 4 quarters financial report + red-flag checks."""
    c, nm, is_inv = _resolve_single_stock(stock)
    if is_inv or not c:
        return f"未查到有效 A 股标的 `{stock}`，请确认 6 位代码或股票简称。"
    data = fetch_stock_fundamentals(c)
    val = data.get("valuation") or {}
    name = val.get("name") or nm or c
    lines = [f"【基本面与财务排雷：{c} {name}】"]
    if val:
        pe_s = f"{val['pe_dyn']:.1f}x" if val.get("pe_dyn") is not None else "N/A"
        pb_s = f"{val['pb']:.2f}x" if val.get("pb") is not None else "N/A"
        tmc = f"{val['total_mktcap_yi']:.1f}亿" if val.get("total_mktcap_yi") is not None else "N/A"
        fmc = f"{val['float_mktcap_yi']:.1f}亿" if val.get("float_mktcap_yi") is not None else "N/A"
        roe = f"{val['roe_pct']:.2f}%" if val.get("roe_pct") is not None else "N/A"
        gm = f"{val['gross_margin_pct']:.1f}%" if val.get("gross_margin_pct") is not None else "N/A"
        nm_p = f"{val['net_margin_pct']:.1f}%" if val.get("net_margin_pct") is not None else "N/A"
        debt = f"{val['debt_ratio_pct']:.1f}%" if val.get("debt_ratio_pct") is not None else "N/A"
        ryoy = f"{val['rev_yoy_pct']:+.1f}%" if val.get("rev_yoy_pct") is not None else "N/A"
        pyoy = f"{val['profit_yoy_pct']:+.1f}%" if val.get("profit_yoy_pct") is not None else "N/A"
        lines.append(
            f"- 估值与市值：总市值 {tmc}｜流通市值 {fmc}｜动态PE {pe_s}｜PB {pb_s}\n"
            f"- 盈利与偿债：最新报告期营收同比 {ryoy}｜归母净利同比 {pyoy}｜ROE {roe}｜毛利率 {gm}｜净利率 {nm_p}｜资产负债率 {debt}"
        )
    flags = data.get("red_flags") or []
    lines.append(f"- 财务排雷提示：{'🚨 ' + '；'.join(flags) if flags else '✅ 暂未触发高负债/大幅亏损等显著基础财务红线'}")
    quarters = data.get("quarters") or []
    if quarters:
        lines.append("- 近几期财报趋势：")
        for q in quarters[:4]:
            r_yi = f"{q['rev_yi']:.2f}亿" if q.get("rev_yi") is not None else "-"
            ry = f"{q['rev_yoy']:+.1f}%" if q.get("rev_yoy") is not None else "-"
            np_yi = f"{q['net_profit_yi']:.2f}亿" if q.get("net_profit_yi") is not None else "-"
            py = f"{q['profit_yoy']:+.1f}%" if q.get("profit_yoy") is not None else "-"
            roe_s = f"{q['roe']:.2f}%" if q.get("roe") is not None else "-"
            lines.append(f"  - [{q['report_date']}] 营收 {r_yi}({ry})｜归母净利 {np_yi}({py})｜ROE {roe_s}")
    return "\n".join(lines)


def get_capital_flow_and_lhb_context(stock: str) -> str:
    """Tool: recent 5-day main capital flow + latest Dragon-Tiger List seat archetype analysis."""
    c, nm, is_inv = _resolve_single_stock(stock)
    if is_inv or not c:
        return f"未查到有效 A 股标的 `{stock}`。"
    lines = [f"【资金流向与龙虎榜席位画像：{c} {nm}】"]

    flow = fetch_capital_flow(c, days=5)
    days = flow.get("days") or []
    if days:
        lines.append(
            f"- 近 {len(days)} 个交易日主力净流入合计：{flow['sum_main_yi']:+.2f} 亿（超大单合计 {flow['sum_super_yi']:+.2f} 亿）"
        )
        for d in days[-5:]:
            lines.append(
                f"  - {d['date']} 收{d['close']}({d['pct']:+.2f}%)｜主力净流入 {d['main_yi']:+.2f}亿(占比{d['main_ratio_pct']:+.1f}%)｜超大单 {d['super_yi']:+.2f}亿"
            )
    else:
        lines.append("- 资金流向：暂未拉取到近 5 日主力资金明细。")

    lhb = fetch_stock_lhb_seats(c)
    latest_lhb_d = str(lhb.get("latest_date") or "").strip()
    is_recent_lhb = False
    if latest_lhb_d:
        try:
            age_days = (datetime.now() - datetime.strptime(latest_lhb_d[:10], "%Y-%m-%d")).days
            is_recent_lhb = age_days <= 30
        except Exception:
            is_recent_lhb = False

    if (lhb.get("buys") or lhb.get("sells")) and is_recent_lhb:
        lines.append(f"- 最近龙虎榜 ({latest_lhb_d})｜席位定性：{lhb['seat_summary']}")
        if lhb["buys"]:
            lines.append("  - 买方前五：")
            for b in lhb["buys"]:
                lines.append(f"    - {b['tag']} {b['dept']}：买 {b['buy_wan']:.0f}万 / 卖 {b['sell_wan']:.0f}万（净 {b['net_wan']:+.0f}万）")
        if lhb["sells"]:
            lines.append("  - 卖方前五：")
            for se in lhb["sells"]:
                lines.append(f"    - {se['tag']} {se['dept']}：卖 {se['sell_wan']:.0f}万 / 买 {se['buy_wan']:.0f}万（净 {se['net_wan']:+.0f}万）")
    elif latest_lhb_d:
        lines.append(
            f"- 龙虎榜：近 30 天未触发交易所龙虎榜（该股历史最近一次上榜为 {latest_lhb_d}，属陈年旧榜已自动忽略，并非数据未更新；请以近 5 日主力资金流为准）。"
        )
    else:
        lines.append("- 龙虎榜：该股近期未触发交易所龙虎榜。")
    return "\n".join(lines)


def compare_stocks_context(stocks: list[str]) -> str:
    """Tool: side-by-side comparison table across 2-5 stocks (short-term + fundamental + flow)."""
    resolved: list[tuple[str, str]] = []
    for raw in (stocks or [])[:5]:
        c, nm, inv = _resolve_single_stock(raw)
        if c and not inv and all(c != x[0] for x in resolved):
            resolved.append((c, nm))
    if len(resolved) < 1:
        return "未能识别出有效的对比标的，请提供 2-5 只股票代码或简称。"

    wh = DuckDBWarehouse()
    ops = OpsDB()
    lines = ["【多股核心维度横向对比】"]
    for c, nm in resolved:
        fund = fetch_stock_fundamentals(c)
        val = fund.get("valuation") or {}
        flow = fetch_capital_flow(c, days=5)
        name = val.get("name") or nm or c
        px = val.get("price")
        fmc = val.get("float_mktcap_yi")
        pe = val.get("pe_dyn")
        pb = val.get("pb")
        pyoy = val.get("profit_yoy_pct")

        streak_s = "-"
        reg_s = "-"
        gain60_s = "-"
        if wh.has_table("daily_bars") and wh.has_table("index_bars"):
            bars = wh.query("SELECT * FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 65", [c])
            if not bars.empty:
                bars = bars.sort_values("trade_date").reset_index(drop=True)
                idx_df = wh.query("SELECT trade_date, index_key, close FROM index_bars WHERE trade_date >= ?", [bars["trade_date"].iloc[0]])
                idx_maps = {k: g.set_index("trade_date")["close"] for k, g in idx_df.groupby("index_key")}
                rp = compute_reg_pressure_series(bars, idx_maps)
                last = rp.iloc[-1]
                streak_s = f"{int(last['streak_days'])}板"
                reg_s = f"{last['reg_status']}(剩{last['boards_left']}板)"
                c0_row = rp.iloc[-min(len(rp), 61)]
                c0 = c0_row["close_raw"] * c0_row["adj_factor"]
                c1 = last["close_raw"] * last["adj_factor"]
                if c0 > 0:
                    gain60_s = f"{(c1/c0 - 1)*100:+.1f}%"

        inst_s = "-"
        if wh.has_table("holders_pit"):
            h = wh.query("SELECT inst_ratio_pct, free_float_locked_pct FROM holders_pit WHERE code = ? ORDER BY effective_date DESC LIMIT 1", [c])
            if not h.empty:
                inst_s = f"机构{float(h['inst_ratio_pct'].iloc[0]):.1f}%/锁{float(h['free_float_locked_pct'].iloc[0]):.0f}%"

        sig_s = "未入选最新作战卡"
        sig = ops.query_df("SELECT trade_date, capital_score, role, neg_flag FROM daily_signals WHERE code = ? ORDER BY trade_date DESC LIMIT 1", (c,))
        if not sig.empty:
            sr = sig.iloc[0]
            sig_s = f"潜龙分{sr['capital_score']}｜角色{sr['role']}｜负面否决={sr['neg_flag']}"

        lines.append(
            f"- **{c} {name}**：价 {px or '-'}元｜流通 {f'{fmc:.1f}亿' if fmc else '-'}｜PE {f'{pe:.1f}' if pe else '-'}｜PB {f'{pb:.2f}' if pb else '-'}｜净利同比 {f'{pyoy:+.1f}%' if pyoy is not None else '-'}\n"
            f"  短线筹码：连板 {streak_s}｜近60日 {gain60_s}｜异动 {reg_s}｜PIT {inst_s}｜近5日主力 {flow['sum_main_yi']:+.2f}亿｜{sig_s}"
        )
    return "\n".join(lines)


def get_sector_rotation_and_leaders_context(theme_keyword: str = "") -> str:
    """Tool: analyze last 5 trading days of limit-up theme rotation, persistence & leader ladders."""
    wh = DuckDBWarehouse()
    lines = ["【近 5 个交易日主线板块轮动与梯队透视】"]
    if not wh.has_table("limit_up_pool"):
        return "本地涨停池表尚未就绪。"

    dates_df = wh.query("SELECT DISTINCT trade_date FROM limit_up_pool ORDER BY trade_date DESC LIMIT 5")
    if dates_df.empty:
        return "暂无近期涨停池数据。"
    recent_dates = sorted(dates_df["trade_date"].tolist())
    latest_d = recent_dates[-1]

    theme_days: dict[str, list[tuple[str, int, str]]] = {}
    latest_clustered = pd.DataFrame()
    latest_summary = pd.DataFrame()

    for d in recent_dates:
        pool = wh.query("SELECT * FROM limit_up_pool WHERE trade_date = ?", [d])
        if pool.empty:
            continue
        cl, sm = cluster_daily_themes(pool)
        if d == latest_d:
            latest_clustered = cl
            latest_summary = sm
        for _, r in sm.head(8).iterrows():
            th = str(r["theme"])
            theme_days.setdefault(th, []).append((d, int(r["theme_cnt"]), str(r["ladder"])))

    if not latest_summary.empty:
        lines.append(f"- 最新交易日 ({latest_d}) 最强主线梯队：")
        for _, r in latest_summary.head(8).iterrows():
            th = str(r["theme"])
            persist = len(theme_days.get(th, []))
            sub = latest_clustered[latest_clustered["main_theme"] == th].sort_values(
                ["boards", "order_amount"], ascending=[False, False]
            )
            leaders = "、".join(
                f"{x['code']}{x['name']}({int(x['boards'])}板)" for _, x in sub.head(4).iterrows()
            )
            lines.append(
                f"  - **{th}**：{int(r['theme_cnt'])}家涨停｜梯队 {r['ladder']}｜近5日上榜 {persist} 天｜核心前排：{leaders}"
            )

    kw = (theme_keyword or "").strip()
    if kw and not latest_clustered.empty:
        hit = latest_clustered[
            latest_clustered["main_theme"].astype(str).str.contains(re.escape(kw), case=False, na=False)
            | latest_clustered["raw_reason"].astype(str).str.contains(re.escape(kw), case=False, na=False)
        ].sort_values(["boards", "order_amount"], ascending=[False, False])
        if not hit.empty:
            lines.append(f"- 关键词 `{kw}` 关联涨停股（{latest_d} 共 {len(hit)} 家）：")
            for _, x in hit.head(8).iterrows():
                lines.append(
                    f"  - {x['code']} {x['name']}：{int(x['boards'])}板｜首封 {x['first_time']}｜开板 {x['open_num']}次｜原因：{str(x['raw_reason'])[:60]}"
                )
        else:
            lines.append(f"- 最新交易日涨停池中未直接命中关键词 `{kw}`。")
    return "\n".join(lines)


def search_financial_news_context(keyword: str = "", limit: int = 12) -> str:
    """Tool: keyword-filtered 7x24 Eastmoney/Sina fast news + local announcements search."""
    kw = (keyword or "").strip()
    base_news = get_latest_policy_news_context(limit=24)
    if not kw:
        return base_news

    matched_lines = [ln for ln in base_news.splitlines() if kw.lower() in ln.lower()]
    out = [f"【财经快讯与公告检索：关键词 `{kw}`】"]
    if matched_lines:
        out.append("• 7×24 实时快讯命中：")
        out.extend(matched_lines[:limit])
    else:
        out.append("• 最新 7×24 滚动快讯中暂未直接命中该词（以下附最新政策头条供参考）：")
        out.extend(base_news.splitlines()[1 : min(7, len(base_news.splitlines()))])

    wh = DuckDBWarehouse()
    if wh.has_table("announcements"):
        try:
            ann = wh.query(
                "SELECT publish_ts, code, title, catalyst_type, is_neg_veto FROM announcements WHERE title LIKE ? OR code = ? ORDER BY publish_ts DESC LIMIT 8",
                [f"%{kw}%", kw],
            )
            if not ann.empty:
                out.append("• 本地公告库命中：")
                for _, r in ann.iterrows():
                    flag = "🚨负面" if int(r["is_neg_veto"]) else str(r["catalyst_type"])
                    out.append(f"  - [{str(r['publish_ts'])[:10]}] {r['code']} ({flag}) {r['title']}")
        except Exception as exc:
            log.warning("Local announcement search failed: %s", exc)
    return "\n".join(out)


def get_sim_trading_stats_context() -> str:
    """Summarize 60-trade short-term simulator progress, win rate, profit/loss ratio, and S0-S3 regime breakdown."""
    ops = OpsDB()
    df = ops.query_df(
        "SELECT * FROM positions WHERE status = 'CLOSED' AND track != 'LONG_CORE' AND coalesce(account_type, 'SIM_SHORT') != 'LONG_CORE' ORDER BY exit_date"
    )
    if df.empty:
        return "【60 笔短线模拟盘验收统计】已完成 `0 / 60` 笔已平仓交易。建议下周起通过飞书或网页第 3 页逐笔记录短线模拟盘。"

    n = len(df)
    pnls = df["pnl_pct"].fillna(0.0).astype(float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    win_rate = len(wins) / n * 100.0
    avg_win = float(wins.mean()) if not wins.empty else 0.0
    avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
    pl_ratio = (avg_win / avg_loss) if avg_loss > 0 else float("inf")
    expectancy = float(pnls.mean())
    lines = [
        f"【60 笔短线模拟盘验收进度】已完成 **`{n} / 60`** 笔（进度 {min(100.0, n/60*100):.1f}%）",
        f"- 胜率：**{win_rate:.1f}%**（胜 {len(wins)} / 负 {len(losses)}）｜盈亏比：**{pl_ratio:.2f}**｜单笔期望：**{expectancy:+.2f}%**｜均盈 `{avg_win:+.2f}%` / 均亏 `-{avg_loss:.2f}%`",
    ]
    if "entry_regime" in df.columns:
        reg_grp = df.groupby(df["entry_regime"].fillna("未知").replace("", "未知"))["pnl_pct"].agg(["count", "mean", lambda s: (s > 0).mean() * 100])
        reg_grp.columns = ["cnt", "mean_pct", "win_pct"]
        parts = [f"{k}: {int(r['cnt'])}笔(胜率{r['win_pct']:.0f}%, 均{r['mean_pct']:+.1f}%)" for k, r in reg_grp.iterrows()]
        lines.append("- 按情绪周期归因：" + " ｜ ".join(parts))
    return "\n".join(lines)


def fast_premarket_auction_check(stock: str, open_px: float, auc_amt_yi: float | None = None) -> tuple[str, str]:
    """Ultra-fast deterministic 5-line pre-market auction evaluator (<100ms, zero LLM latency at 09:20!)."""
    c, nm, is_inv = _resolve_single_stock(stock)
    if is_inv or not c:
        return "❓ 未识别股票", f"未查到有效 A 股代码 `{stock}`，请用格式：`竞价 002331 6.72 0.14亿`"

    ops = OpsDB()
    wh = DuckDBWarehouse()
    # Strictly match ONLY the latest Action Card date (never match weeks-old historical cards!)
    sig = ops.query_df(
        "SELECT * FROM daily_signals WHERE code = ? AND trade_date = (SELECT MAX(trade_date) FROM daily_signals) LIMIT 1",
        (c,),
    )
    pre_close = 0.0
    prev_amt_yi = 0.0
    if wh.has_table("daily_bars"):
        b = wh.query("SELECT close_raw, amount, name FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 1", [c])
        if not b.empty:
            pre_close = float(b["close_raw"].iloc[0])
            prev_amt_yi = float(b["amount"].iloc[0]) / 1e8
            nm = nm or str(b["name"].iloc[0])
    if pre_close <= 0 and not sig.empty:
        pre_close = float(sig["price_raw"].iloc[0])

    open_pct = ((open_px / pre_close) - 1.0) * 100.0 if pre_close > 0 else 0.0
    ratio = (auc_amt_yi / prev_amt_yi) if (auc_amt_yi is not None and prev_amt_yi > 0) else None
    verdict = "🟡 观察承接"
    reason = "不在最新作战卡名单内，请结合主线梯队与分时均价线谨慎确认"
    extra_warn = ""
    is_blocked = False

    if open_pct > 10.2 and c.startswith(("00", "60")):
        verdict = "❌ 价格异常（超过主板 +10% 涨停上限）"
        reason = f"输入价格 {open_px:.2f} 相对昨收 {pre_close:.2f} 涨幅 {open_pct:+.2f}% 超出主板涨停板，请核对输入价"
        is_blocked = True
    elif not sig.empty:
        sr = sig.iloc[0]
        omin, omax = float(sr["open_min_px"]), float(sr["open_max_px"])
        amin, amax = float(sr["auc_amt_min_yi"]), float(sr["auc_amt_max_yi"])
        role_s = str(sr.get("role") or "")
        theme_s = str(sr.get("main_theme") or "")
        if role_s == "SOLO" or "独立" in theme_s:
            extra_warn = " ⚠️[孤立无主线警告]"
        if int(sr["neg_flag"]) == 1:
            verdict, reason, is_blocked = "❌ 红牌禁买", "已触发晚间负面公告一票否决，严禁下单！", True
        elif open_px < omin:
            verdict, reason, is_blocked = "❌ PASS（低开不及预期）", f"开盘 {open_px:.2f} 低于门槛 {omin:.2f} 元，弱势放弃", True
        elif open_px > omax:
            verdict, reason, is_blocked = "❌ PASS（高开超限透支）", f"开盘 {open_px:.2f} 高于上限 {omax:.2f} 元，盈亏比失衡放弃", True
        elif auc_amt_yi is not None and auc_amt_yi < amin:
            verdict, reason, is_blocked = "❌ PASS（竞价缩量不足）", f"竞价额 {auc_amt_yi:.2f}亿 < 下限 {amin:.2f}亿，缺乏承接", True
        elif auc_amt_yi is not None and auc_amt_yi > amax:
            verdict, reason, is_blocked = "❌ PASS（爆量抢跑分歧）", f"竞价额 {auc_amt_yi:.2f}亿 > 上限 {amax:.2f}亿，谨防高开砸盘", True
        else:
            verdict = f"✅ GO（进入 09:30–10:30 承接观察）{extra_warn}"
            reason = f"落在作战卡有效区 {omin:.2f}~{omax:.2f}元（额 {amin:.2f}~{amax:.2f}亿｜角色 {role_s}｜题材 {theme_s}），等开盘回踩不破均线确认"

    ratio_s = f"｜占昨额 `{ratio*100:.1f}%`" if ratio is not None else ""
    amt_s = f"｜竞价额 `{auc_amt_yi:.2f}亿`" if auc_amt_yi is not None else ""
    if is_blocked:
        md = (
            f"- **裁决**：**{verdict}**\n"
            f"- **盘口定位**：`{c} {nm}` 开 **`{open_px:.2f}` 元**（`{open_pct:+.2f}%`｜昨收 `{pre_close:.2f}`{amt_s}{ratio_s}）\n"
            f"- **否决依据**：{reason}\n"
            f"- **执行纪律**：**一票否决直接放弃，不设买点与仓位，管住手空仓等待下一机会！**"
        )
    else:
        stop_px = round(open_px * 0.95, 2)
        md = (
            f"- **裁决**：**{verdict}**\n"
            f"- **盘口定位**：`{c} {nm}` 开 **`{open_px:.2f}` 元**（`{open_pct:+.2f}%`｜昨收 `{pre_close:.2f}`{amt_s}{ratio_s}）\n"
            f"- **判定依据**：{reason}\n"
            f"- **风控红线**：开盘 15 分钟跌破分时均线且翻绿直接放弃；若介入则参考止损 **`{stop_px:.2f}` 元**（约 -5%，注意 A 股 T+1 锁仓风险）\n"
            f"- **仓位纪律**：小资金短线单票 **≤10%–12%**（按 100 股整数手），10:30 未确认买点强制关闸"
        )
    return f"⚡ 极速竞价体检 · {c} {nm}", md


def manage_portfolio_and_watchlist_context(
    action: str,
    stock: str = "",
    bucket: str = "SHORT",
    track: str = "",
    account_type: str = "",
    price: float = 0.0,
    shares: int = 0,
    pos_pct: float = 0.0,
    target_buy_px: float = 0.0,
    trigger_px: float = 0.0,
    direction: str = "LTE",
    alert_type: str = "CUSTOM",
    alert_id: int = 0,
    note: str = "",
) -> str:
    """Tool: read/write live or simulated positions, real-time intraday price alerts, 60-trade stats, and watchlists."""
    ops = OpsDB()
    act = (action or "list_positions").strip().lower()
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    today = datetime.now().strftime("%Y-%m-%d")

    if act == "sim_stats":
        return get_sim_trading_stats_context()

    if act == "list_positions":
        return get_positions_context()

    if act == "holdings_brief":
        built = build_holdings_brief_markdown(stage="MANUAL", ops=ops)
        return built[2] if built else "【当前持仓】空仓（0 只 OPEN 持仓）。"

    if act == "list_price_alerts":
        al = ops.list_price_alerts(active_only=True)
        if al.empty:
            return "【盘中自动盯盘价格提醒】当前 0 条激活提醒。"
        lines = [f"【盘中自动盯盘价格提醒（共 {len(al)} 条，开盘 09:25–10:00 / 尾盘 14:35–14:58 每 30 秒、盘中每 90 秒自动扫描并推飞书卡片）】"]
        for _, r in al.iterrows():
            sym = "≥" if str(r["direction"]).upper() == "GTE" else "≤"
            lines.append(f"- `#{int(r['alert_id'])}` `{r['code']} {r['name']}` **{sym} {float(r['trigger_px']):.2f}元**（{r['alert_type']}）｜{r['action_text']}")
        return "\n".join(lines)

    if act == "delete_price_alert":
        if int(alert_id) <= 0:
            return "删除提醒失败：请提供有效的 alert_id 编号。"
        deleted = ops.delete_price_alert(int(alert_id))
        if deleted <= 0:
            return f"未找到编号为 `#{int(alert_id)}` 的价格提醒，无需删除。"
        return f"🗑️ 已删除价格提醒 `#{int(alert_id)}`。"

    if act == "list_watchlist":
        wl = ops.list_watchlist()
        if wl.empty:
            return "【自选池】当前为空（可在群里说“把中兴通讯加入长线自选，目标价25元”添加）。"
        lines = ["【当前自选池】"]
        for _, r in wl.iterrows():
            tag = "🔥短线" if r["bucket"] == "SHORT" else "🏛️长线底仓"
            tpx = f"｜目标低吸 `{r['target_buy_px']}元`" if pd.notna(r.get("target_buy_px")) and float(r.get("target_buy_px") or 0) > 0 else ""
            lines.append(f"- [{tag}] {r['code']} {r['name']}{tpx}（{r['note'] or '无备注'}）")
        return "\n".join(lines)

    c, nm, is_inv = _resolve_single_stock(stock)
    if is_inv or not c:
        return f"操作失败：未识别到有效 A 股代码 `{stock}`。"

    if act == "add_price_alert":
        px = float(trigger_px or price or target_buy_px or 0.0)
        if px <= 0:
            return f"设置价格提醒失败：请提供有效的触发价 trigger_px（当前={px}）。"
        raw_dir = str(direction or "").strip().upper()
        raw_type = str(alert_type or "").strip().upper()
        # Respect explicit direction ALWAYS (so LTE + TAKE_PROFIT works as trailing stop!), infer only when omitted!
        if raw_dir in ("GTE", ">=", "UP", "ABOVE"):
            dir_norm = "GTE"
        elif raw_dir in ("LTE", "<=", "DOWN", "BELOW"):
            dir_norm = "LTE"
        else:
            dir_norm = "GTE" if raw_type in ("TAKE_PROFIT", "PROFIT", "BREAKOUT") else "LTE"
        eff_type = raw_type if raw_type and raw_type != "CUSTOM" else ("TAKE_PROFIT" if dir_norm == "GTE" else "STOP_LOSS")
        aid = ops.add_price_alert(
            code=c,
            trigger_px=px,
            direction=dir_norm,
            alert_type=eff_type,
            action_text=note or ("触及上方目标位，按计划分批兑现" if dir_norm == "GTE" else "跌破防守位，按纪律止损/减仓"),
            name=nm,
        )
        sym = "≥" if dir_norm == "GTE" else "≤"
        return f"✅ 已开通盘中自动价格提醒 `#{aid}`：`{c} {nm}` **{sym} `{px:.2f}` 元**（{eff_type}｜{note or '按纪律执行'}）。全天交易时段自动扫描，触价即刻主动推送飞书预警卡片！"

    if act == "reduce_position":
        if price <= 0 or int(shares) <= 0:
            return f"部分减仓记录失败：请同时提供卖出价 price({price}) 与卖出股数 shares({shares})。"
        open_pos = ops.query_df(
            "SELECT * FROM positions WHERE code = ? AND status = 'OPEN' ORDER BY pos_id DESC LIMIT 1",
            (c,),
        )
        if open_pos.empty:
            return f"未找到 `{c} {nm}` 的 OPEN 持仓记录。"
        row = open_pos.iloc[0]
        pid = int(row["pos_id"])
        cur_sh = int(row.get("shares") or 0)
        sell_sh = int(shares)
        entry_px = float(row["entry_price"])
        pnl_pct = ((float(price) / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0
        if cur_sh <= 0 or sell_sh >= cur_sh:
            ops.execute(
                "UPDATE positions SET status='CLOSED', exit_date=?, exit_price=?, exit_reason=?, pnl_pct=?, updated_at=? WHERE pos_id=?",
                (today, float(price), note or "全部减仓平仓", pnl_pct, now_s, pid),
            )
            return f"✅ 已全部平仓：`{c} {nm}` {sell_sh}股 @ `{price:.2f}`（成本 `{entry_px:.2f}`｜盈亏 **`{pnl_pct:+.2f}%`**）。"
        rem_sh = cur_sh - sell_sh
        old_pct = float(row.get("pos_pct") or 0.10)
        new_pct = round(old_pct * (rem_sh / cur_sh), 4)
        # Log partial closed leg for realized P&L & 60-trade stats, and update remaining OPEN holding
        ops.execute(
            """
            INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, status, exit_date, exit_price, exit_reason, review_note, pnl_pct, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,'CLOSED',?,?,?,?,?,?)
            """,
            (
                c, nm, str(row["track"]), str(row.get("account_type") or "LIVE_SHORT"),
                str(row.get("entry_regime") or ""), str(row["entry_date"]), entry_px,
                sell_sh, round(old_pct * (sell_sh / cur_sh), 4), today, float(price),
                note or "分批减仓兑现", note or "", round(pnl_pct, 2), now_s,
            ),
        )
        ops.execute(
            "UPDATE positions SET shares = ?, pos_pct = ?, updated_at = ? WHERE pos_id = ?",
            (rem_sh, new_pct, now_s, pid),
        )
        return (
            f"✅ 已记录部分减仓：`{c} {nm}` 卖出 **`{sell_sh}` 股** @ `{price:.2f}`（成本 `{entry_px:.2f}`｜该笔盈亏 **`{pnl_pct:+.2f}%`**）。\n"
            f"- 剩余持仓：`{rem_sh}` 股（估算仓位 `{new_pct*100:.0f}%`），已同步更新账本。"
        )

    if act == "add_watchlist":
        b = "LONG" if str(bucket).upper() in ("LONG", "长线", "底仓") else "SHORT"
        t_px = float(target_buy_px) if target_buy_px and float(target_buy_px) > 0 else None
        ops.upsert_watchlist(c, name=nm, bucket=b, note=note, target_buy_px=t_px)
        t_str = f"｜盘中目标低吸提醒 `{t_px:.2f}元`" if t_px else ""
        return f"✅ 已加入自选池：[{ '🏛️长线底仓' if b == 'LONG' else '🔥短线' }] `{c} {nm}`{t_str}（备注：{note or '无'}）。"

    if act == "remove_watchlist":
        ops.remove_watchlist(c)
        return f"🗑️ 已将 `{c} {nm}` 移出自选池。"

    if act == "open_position":
        if price <= 0:
            return f"建仓记录失败：请提供有效的买入价格（当前 price={price}）。"
        tr = (track or "").strip() or "TRACK1_SIM"
        acc = (account_type or "").strip() or (
            "LONG_CORE" if tr == "LONG_CORE" else ("LIVE_SHORT" if tr == "TRACK1_RELAY" else "SIM_SHORT")
        )
        raw_pct = float(pos_pct) if pos_pct and float(pos_pct) > 0 else 0.10
        norm_pct = raw_pct / 100.0 if raw_pct > 1.0 else raw_pct
        norm_note = (note or "").strip()
        reg_df = ops.query_df("SELECT state FROM regime_history ORDER BY trade_date DESC LIMIT 1")
        cur_reg = str(reg_df["state"].iloc[0]) if not reg_df.empty else ""
        ops.execute(
            """
            INSERT INTO positions (code, name, track, account_type, entry_regime, entry_date, entry_price, shares, pos_pct, review_note, status, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,'OPEN',?)
            """,
            (c, nm, tr, acc, cur_reg, today, float(price), int(shares), norm_pct, norm_note, now_s),
        )
        note_str = f"｜备注：{norm_note}" if norm_note else ""
        return f"✅ 已记录开仓：`{c} {nm}`｜账户 `{acc}`｜轨道 `{tr}`｜情绪 `{cur_reg}`｜成本 `{price:.2f}` 元｜股数 `{int(shares)}`｜仓位 `{norm_pct*100:.0f}%`{note_str}。"

    if act == "update_position":
        open_pos = ops.query_df(
            "SELECT * FROM positions WHERE code = ? AND status = 'OPEN' ORDER BY pos_id DESC LIMIT 1",
            (c,),
        )
        if open_pos.empty:
            return f"修改失败：未找到 `{c} {nm}` 的 OPEN 持仓记录。"
        row = open_pos.iloc[0]
        pid = int(row["pos_id"])
        tr_in = (track or "").strip()
        acc_in = (account_type or "").strip()
        new_tr = tr_in if tr_in else str(row["track"])
        if acc_in:
            new_acc = acc_in
        elif tr_in:
            new_acc = "LONG_CORE" if new_tr == "LONG_CORE" else ("LIVE_SHORT" if new_tr == "TRACK1_RELAY" else "SIM_SHORT")
        else:
            new_acc = str(row.get("account_type") or "SIM_SHORT")
        new_px = float(price) if price and float(price) > 0 else float(row["entry_price"])
        new_sh = int(shares) if shares and int(shares) > 0 else int(row.get("shares") or 0)
        raw_pct = float(pos_pct) if pos_pct and float(pos_pct) > 0 else 0.0
        new_pct = (raw_pct / 100.0 if raw_pct > 1.0 else raw_pct) if raw_pct > 0 else float(row.get("pos_pct") or 0.10)
        new_note = note.strip() if note and note.strip() else str(row.get("review_note") or "")
        ops.execute(
            """
            UPDATE positions
            SET track = ?, account_type = ?, entry_price = ?, shares = ?, pos_pct = ?, review_note = ?, updated_at = ?
            WHERE pos_id = ?
            """,
            (new_tr, new_acc, new_px, new_sh, new_pct, new_note, now_s, pid),
        )
        return f"✅ 已更新持仓 `#{pid}` `{c} {nm}`｜账户 `{new_acc}`｜轨道 `{new_tr}`｜成本 `{new_px:.2f}` 元｜股数 `{new_sh}`｜仓位 `{new_pct*100:.0f}%`。"

    if act == "delete_position":
        open_pos = ops.query_df(
            "SELECT pos_id, track, shares, entry_price FROM positions WHERE code = ? AND status = 'OPEN' ORDER BY pos_id DESC",
            (c,),
        )
        if open_pos.empty:
            return f"删除失败：未找到 `{c} {nm}` 的 OPEN 持仓记录。"
        pid = int(open_pos["pos_id"].iloc[0])
        ops.execute("DELETE FROM positions WHERE pos_id = ?", (pid,))
        return f"🗑️ 已删除错记/重复持仓 `#{pid}`（`{c} {nm}` 原轨道 `{open_pos['track'].iloc[0]}`）。"

    if act == "close_position":
        if price <= 0:
            return f"平仓记录失败：请提供有效的卖出价格（当前 price={price}）。"
        open_pos = ops.query_df(
            "SELECT * FROM positions WHERE code = ? AND status = 'OPEN' ORDER BY pos_id DESC LIMIT 1",
            (c,),
        )
        if open_pos.empty:
            return f"未找到 `{c} {nm}` 的 OPEN 持仓记录。"
        pid = int(open_pos["pos_id"].iloc[0])
        entry_px = float(open_pos["entry_price"].iloc[0])
        pnl_pct = ((float(price) / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0
        ops.execute(
            """
            UPDATE positions
            SET status = 'CLOSED', exit_date = ?, exit_price = ?, exit_reason = ?, review_note = ?, pnl_pct = ?, updated_at = ?
            WHERE pos_id = ?
            """,
            (today, float(price), note or "飞书指令平仓", note or "", pnl_pct, now_s, pid),
        )
        extra = ""
        if pnl_pct <= -3.0:
            extra = "\n📝 **复盘提醒**：本笔亏损达到 `-3%` 以上，建议直接回一句 `记住教训：...`（追高违纪 / 龙头核按钮拖累 / 炸板未走），自动沉淀进你的错题本！"
        return f"✅ 已记录平仓：`{c} {nm}`｜成本 `{entry_px:.2f}` → 卖出 `{price:.2f}`｜盈亏 **`{pnl_pct:+.2f}%`**（原因：{note or '手动平仓'}）。{extra}"

    return f"不支持的 portfolio action: `{act}`。"


# OpenAI-compatible Function Calling schemas for DeepSeek-V4.1
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_market_regime_and_breadth",
            "description": "获取当前A股全市场涨跌广度、成交额、领涨领跌行业、S0-S3短线情绪周期状态机及最近涨停主线题材。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_action_card",
            "description": "【纯只读查询】读取makemerich系统数据库里已有的最新潜龙分作战卡、PIT机构占比、负面公告一票否决原因、明日09:25有效竞价区间、已发生的竞价定盘结果及轨三反转波段预览。注意：本工具不会重新拉取日线重算筛选，严禁谎称“刚才已重新运行筛选”。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_reversal_candidates",
            "description": "【轨三·冰点错杀反转波段选股（8年2.5万实盘组合验证通过 H6+PIT）】读取最新交易日主板大盘恐慌冰点错杀候选股（仅在大盘涨占比≤18%或3日中位≤-3.5%时触发，要求60日涨幅≥0、5日急跌≤-10%、RSI6≤18、PIT机构<1%、股价≤25元），非冰点日按纪律返回0只。",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "返回标的数量，默认5"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_xray",
            "description": "对单只A股进行短线筹码与情绪深度X光诊断：盘口、连板、60日涨幅、监管严重异动剩余板数、主题材身位、PIT机构/大股东锁定比例、近期正负面公告。",
            "parameters": {
                "type": "object",
                "properties": {
                    "stock": {"type": "string", "description": "6位A股代码或股票简称，如 002651 或 利君股份 或 中兴通讯"}
                },
                "required": ["stock"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_stocks",
            "description": "横向对比2至5只股票的股价、流通市值、PE/PB、净利增速、连板高度、异动安全垫、PIT筹码与近5日主力资金流向。",
            "parameters": {
                "type": "object",
                "properties": {
                    "stocks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "2到5只股票的代码或简称列表",
                    }
                },
                "required": ["stocks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_fundamentals",
            "description": "获取单只股票的基本面估值（PE/PB/总市值/流通市值）、近4期财报营收与净利同比增速、ROE、毛利率、资产负债率及基础财务排雷红线。评估长线底仓或基本面逻辑时必须调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "stock": {"type": "string", "description": "6位A股代码或股票简称"}
                },
                "required": ["stock"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_capital_flow_and_lhb",
            "description": "获取单只股票近5日主力/超大单资金净流向，以及最近龙虎榜买卖前五席位画像（识别机构、北向、知名游资、量化高频与拉萨散户团）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "stock": {"type": "string", "description": "6位A股代码或股票简称"}
                },
                "required": ["stock"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sector_rotation_and_leaders",
            "description": "获取近5个交易日A股最强涨停主线板块轮动、持续天数、梯队高度及核心前排龙头个股。",
            "parameters": {
                "type": "object",
                "properties": {
                    "theme_keyword": {"type": "string", "description": "可选，指定查询某个题材关键词如 半导体、算力、机器人；留空返回全部最强主线"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_financial_news",
            "description": "查询最新7x24小时财经与政策快讯，支持按股票/行业/政策关键词过滤并联合检索本地公告库。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "检索关键词，如 央行、半导体、中兴通讯；留空返回最新重要政策快讯"},
                    "limit": {"type": "integer", "description": "返回条数，默认12"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_portfolio_and_watchlist",
            "description": "查询或记录用户的实盘/模拟盘持仓（含开仓/修改轨道仓位股数/删除错记/平仓、实时持仓操作简报 holdings_brief、双轨资金池独立核算）、管理真实的盘中自动飞书价格提醒（add_price_alert / list_price_alerts / delete_price_alert，交易时段每2分钟自动扫描触价即推飞书卡片）、查询60笔模拟盘统计及自选池。修改已有持仓请用 update_position；纯增删改完成后直接简洁确认即可。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "list_positions",
                            "holdings_brief",
                            "sim_stats",
                            "list_watchlist",
                            "add_watchlist",
                            "remove_watchlist",
                            "open_position",
                            "update_position",
                            "reduce_position",
                            "delete_position",
                            "close_position",
                            "add_price_alert",
                            "list_price_alerts",
                            "delete_price_alert",
                        ],
                    },
                    "stock": {"type": "string", "description": "股票代码或简称（写操作必填）"},
                    "bucket": {"type": "string", "enum": ["SHORT", "LONG"], "description": "自选池分类：SHORT(短线情绪) 或 LONG(长线底仓)"},
                    "track": {"type": "string", "description": "持仓轨道：TRACK1_SIM / TRACK1_RELAY / TRACK3_REVERSAL / LONG_CORE；update_position 不修改可留空"},
                    "account_type": {"type": "string", "description": "账户类型：SIM_SHORT / LIVE_SHORT / LONG_CORE；update_position 不修改可留空"},
                    "price": {"type": "number", "description": "买入或卖出成交价"},
                    "shares": {"type": "integer", "description": "买入股数"},
                    "pos_pct": {"type": "number", "description": "仓位占比(0-1)，如 0.44 表示 44%；update_position 不修改可留空"},
                    "target_buy_px": {"type": "number", "description": "可选，加自选时设置的目标低吸提醒价（元）"},
                    "trigger_px": {"type": "number", "description": "设置盘中自动提醒时的触发价（元）"},
                    "direction": {"type": "string", "enum": ["LTE", "GTE"], "description": "触发方向：LTE(跌破/<=，用于止损或低吸) 或 GTE(突破/>=，用于止盈或突破)"},
                    "alert_type": {"type": "string", "enum": ["STOP_LOSS", "TAKE_PROFIT", "REDUCE", "BUY_DIP", "BREAKOUT", "CUSTOM"], "description": "提醒类型"},
                    "alert_id": {"type": "integer", "description": "删除价格提醒时的 alert_id 编号"},
                    "note": {"type": "string", "description": "备注、买卖/复盘理由，或触价时推送的提醒操作指令"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_stock_knowledge",
            "description": "检索内置A股专业投研知识库（交易微结构与集合竞价规则、短线情绪周期与龙虎榜席位博弈、基本面估值与排雷红线、makemerich七年实证铁律）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "要查阅的专业主题关键词，如 集合竞价、严重异动、情绪高潮、龙虎榜量化、长线估值排雷、封单陷阱"}
                },
                "required": ["topic"],
            },
        },
    },
]


def execute_tool_call(name: str, arguments: dict[str, Any] | None = None) -> str:
    """Safe dispatcher executing any registered quant tool and returning bounded text."""
    args = arguments or {}
    try:
        if name == "get_market_regime_and_breadth":
            res = get_realtime_market_context()
        elif name == "get_action_card":
            res = get_action_card_and_auction_context()
        elif name == "get_reversal_candidates":
            res = get_reversal_candidates_context(int(args.get("limit") or 5))
        elif name == "get_stock_xray":
            stock = str(args.get("stock") or "")
            c, _, inv = _resolve_single_stock(stock)
            if inv or not c:
                res = f"未查到有效 A 股标的 `{stock}`（可能为退市股、指数或输错代码）。"
            else:
                res = get_stock_xray_context(c)
        elif name == "compare_stocks":
            res = compare_stocks_context(list(args.get("stocks") or []))
        elif name == "get_stock_fundamentals":
            res = get_stock_fundamentals_context(str(args.get("stock") or ""))
        elif name == "get_capital_flow_and_lhb":
            res = get_capital_flow_and_lhb_context(str(args.get("stock") or ""))
        elif name == "get_sector_rotation_and_leaders":
            res = get_sector_rotation_and_leaders_context(str(args.get("theme_keyword") or ""))
        elif name == "search_financial_news":
            res = search_financial_news_context(str(args.get("keyword") or ""), int(args.get("limit") or 12))
        elif name == "manage_portfolio_and_watchlist":
            act = str(args.get("action") or "list_positions")
            raw_track = str(args.get("track") or "").strip()
            raw_pct = float(args.get("pos_pct") or 0.0)
            res = manage_portfolio_and_watchlist_context(
                action=act,
                stock=str(args.get("stock") or ""),
                bucket=str(args.get("bucket") or "SHORT"),
                track=raw_track,
                account_type=str(args.get("account_type") or ""),
                price=float(args.get("price") or 0.0),
                shares=int(args.get("shares") or 0),
                pos_pct=raw_pct,
                target_buy_px=float(args.get("target_buy_px") or 0.0),
                trigger_px=float(args.get("trigger_px") or 0.0),
                direction=str(args.get("direction") or ""),
                alert_type=str(args.get("alert_type") or ""),
                alert_id=int(args.get("alert_id") or 0),
                note=str(args.get("note") or ""),
            )
        elif name == "query_stock_knowledge":
            res = query_stock_knowledge(str(args.get("topic") or ""))
        else:
            res = f"未知工具 `{name}`"
    except Exception as exc:
        log.warning("Tool %s(%s) failed: %s", name, args, exc)
        res = f"工具 `{name}` 调用暂时异常：{exc}"
    return str(res)[:4500]

