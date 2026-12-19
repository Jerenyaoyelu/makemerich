from __future__ import annotations

from datetime import datetime, timedelta
import math
import re
import threading
import time
from typing import Any

import pandas as pd

from src.bot.knowledge_base import query_stock_knowledge
from src.bot.live_guardian import (
    build_holdings_brief_markdown,
    compute_account_cash_summary,
    estimate_intraday_volume_projection,
    evaluate_and_update_daily_lock,
    get_account_total_yuan,
    get_default_stop_loss_pct,
)
from src.collectors.auction_quote import fetch_auction_batch
from src.collectors.em_announcements import fetch_stock_announcements
from src.collectors.em_fundamentals import (
    fetch_capital_flow,
    fetch_stock_fundamentals,
    fetch_stock_lhb_seats,
    fetch_stock_risk_profile,
)
from src.collectors.em_market import fetch_full_market_snapshot
from src.collectors.ths_pool import fetch_ths_limit_up_pool
from src.features.chip_distribution import compute_chip_distribution
from src.features.reg_pressure import compute_reg_pressure_series
from src.features.theme_cluster import cluster_daily_themes
from src.infra.calendar import limit_down_price, limit_pct_threshold, limit_up_price, normalize_code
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

# Thread-safe in-memory caches:
# - Off-hours text cache (600s) avoids repeated disk reads on weekends/evenings
# - Intraday uses an 8s in-turn snapshot lock so parallel tools within ONE user turn share one exact as_of timestamp,
#   while EVERY new user message fetches brand-new live data (never stale 45s cache!).
_CACHE_LOCK = threading.Lock()
_LIVE_SNAP_FETCH_LOCK = threading.Lock()
_MARKET_CLOSED_CACHE: tuple[float, str] = (0.0, "")
_LIVE_SNAP_CACHE: tuple[float, pd.DataFrame, str] = (0.0, pd.DataFrame(), "")  # (ts, df, as_of)
_LIVE_SNAP_LAST_GOOD: tuple[float, str, pd.DataFrame, str] = (0.0, "", pd.DataFrame(), "")  # (ts, ymd, df, as_of)
_LIVE_THS_POOL_CACHE: tuple[float, str, pd.DataFrame, str] = (0.0, "", pd.DataFrame(), "")  # (ts, ymd, df, as_of)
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


def _is_trading_hours(now: datetime | None = None) -> bool:
    """Return True whenever today's live/intraday snapshot should be used as primary evidence:
    - Active sessions: 09:15-11:30 & 13:00-15:05
    - Midday break: 11:30-13:00 (must still use today's morning-close snapshot, NEVER fall back to T-1!)
    - Post-close pre-sync window: 15:05-16:30 while local warehouse latest_trade_date < today (before 15:35 post_close finishes)
    """
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    try:
        from src.bot.live_guardian import is_today_a_share_trading_day

        if not is_today_a_share_trading_day(now):
            return False
    except Exception:
        pass
    hhmm = now.strftime("%H:%M")
    if "09:15" <= hhmm <= "15:05":
        return True
    if "15:05" < hhmm <= "16:30":
        try:
            if get_latest_trade_date() < now.strftime("%Y-%m-%d"):
                return True
        except Exception:
            pass
    return False


def _get_live_session_meta(now: datetime | None = None) -> tuple[bool, str, str, bool]:
    """Return (is_live, session_status, phase_cn, is_early_open_window)."""
    cur = now or datetime.now()
    try:
        is_live = _is_trading_hours(cur) if now is not None else _is_trading_hours()
    except TypeError:
        is_live = _is_trading_hours()
    hhmm = cur.strftime("%H:%M")
    if not is_live:
        return False, "CLOSED", "休市/盘后已入库", False
    if "11:30" < hhmm < "13:00":
        return True, "MIDDAY_BREAK", "午间休市·今日上午收盘快照", False
    if "15:00" < hhmm <= "16:30":
        return True, "POST_CLOSE_LIVE", "今日已收盘·盘后入库前实时快照", False
    is_early = "09:25" <= hhmm <= "09:40"
    return True, "INTRADAY", "今日盘中实时", is_early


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


def get_daily_primary_battlefield(regime_state: str) -> str:
    """Single-track daily focus router for 25k small capital so 5 tracks never fight each other."""
    st = str(regime_state or "").upper()
    if st == "S0_MELTDOWN":
        return "【🎯 今日唯一主战场】轨三（冰点超跌反转抄底）或 空仓休息（轨一/轨二锁死，严禁连板接力）"
    if st in ("S2_RELAY_BULL", "S3_CAPACITY_TREND"):
        return "【🎯 今日唯一主战场】轨一/轨二（概念主线第一身位前排核心，买不到就放弃不买后排；其余低弹性轨休眠）"
    if st in ("S1_ICE_SWITCH", "S1_NORMAL"):
        return "【🎯 今日唯一主战场】轨五（7年样本外PF=1.75 低波强趋势回踩MA20）为主 + 轨四（前期妖股右侧突破触发才动），其余杂毛一律忽略"
    return "【🎯 今日唯一主战场】轻仓观察，等待情绪状态机明确方向后再聚焦单一主攻轨"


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
    wd_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    past_items = []
    for offset in range(3, 0, -1):
        past_dt = now - timedelta(days=offset)
        p_wd = wd_names[past_dt.weekday()]
        rest_tag = "休" if past_dt.weekday() >= 5 else ""
        past_items.append(f"{past_dt.strftime('%m-%d')}({p_wd}{rest_tag})")
    cal_items = []
    for offset in range(1, 6):
        fut_dt = now + timedelta(days=offset)
        f_wd = wd_names[fut_dt.weekday()]
        rest_tag = "休" if fut_dt.weekday() >= 5 else ""
        cal_items.append(f"{fut_dt.strftime('%m-%d')}({f_wd}{rest_tag})")
    past_str = "｜".join(past_items)
    cal_str = "｜".join(cal_items)
    banner = (
        f"【当前真实时间】{now.strftime('%Y-%m-%d %H:%M')}（{wd_cn} · {status}｜本地数仓最新已收盘交易日：{td}）\n"
        f"【过去3日与未来5日日历对照（严禁算错星期几）】过去：{past_str} ◀ 今日{now.strftime('%m-%d')}({wd_cn}) ▶ 未来：{cal_str}"
    )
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


def _get_live_market_snapshot_bundle(
    latest_td: str | None = None,
    force_fresh: bool = False,
) -> tuple[pd.DataFrame, str, str, bool]:
    """Unified full-market snapshot provider returning (df, as_of_str, session_status, is_degraded).
    - INTRADAY: uses a short 8s in-turn lock so parallel tool calls in ONE user turn share the exact
      same point-in-time snapshot (no conflicting numbers within a single reply), while every new user
      turn fetches fresh real-time market data stamped with today's date & HH:MM:SS!
    - CLOSED: reads local latest_snapshot.parquet (<50ms) stamped with latest closed trade_date.
    """
    global _LIVE_SNAP_CACHE, _LIVE_SNAP_LAST_GOOD
    now = datetime.now()
    today_ymd = now.strftime("%Y-%m-%d")
    is_live = _is_trading_hours()

    if not is_live:
        td = latest_td or get_latest_trade_date()
        snap_path = get_parquet_dir("daily_bars").parent / "latest_snapshot.parquet"
        if snap_path.exists():
            snap = pd.read_parquet(snap_path)
            snap_td = (
                str(snap["trade_date"].iloc[0])
                if (not snap.empty and "trade_date" in snap.columns and pd.notna(snap["trade_date"].iloc[0]))
                else td
            )
            if not snap.empty and (not td or snap_td >= td):
                return snap, snap_td, "CLOSED", False
        # Snapshot missing or stale relative to latest_td (e.g. after skip_fetch=True catchup repair):
        # 1) If td == today_ymd (post-close today), fetch fresh full snapshot & persist it atomically
        if td == today_ymd:
            try:
                from src.infra.storage import write_parquet_atomic

                fresh_snap = fetch_full_market_snapshot(td, workers=6)
                if not fresh_snap.empty:
                    write_parquet_atomic(fresh_snap, snap_path)
                    return fresh_snap, td, "CLOSED", False
            except Exception:
                pass
        # 2) Fallback: build clean Main-Board closed snapshot directly from local daily_bars for td
        try:
            wh_fb = DuckDBWarehouse()
            if wh_fb.has_table("daily_bars") and td:
                db_snap = wh_fb.query("SELECT * FROM daily_bars WHERE trade_date = ?", [td])
                if not db_snap.empty:
                    return db_snap, td, "CLOSED", False
        except Exception:
            pass
        if snap_path.exists():
            snap = pd.read_parquet(snap_path)
            snap_td = str(snap["trade_date"].iloc[0]) if (not snap.empty and "trade_date" in snap.columns) else td
            return snap, snap_td, "CLOSED", True
        snap = fetch_full_market_snapshot(td, workers=6)
        return snap, td, "CLOSED", False

    # Serialize intraday live snapshot fetch so parallel tools in the SAME round fetch ONCE and share exact as_of!
    with _LIVE_SNAP_FETCH_LOCK:
        now_ts = time.time()
        if not force_fresh:
            with _CACHE_LOCK:
                c_ts, c_df, c_as_of = _LIVE_SNAP_CACHE
                if (now_ts - c_ts) < 8.0 and not c_df.empty:
                    return c_df, c_as_of, "INTRADAY", False

        try:
            snap = fetch_full_market_snapshot(today_ymd, workers=6)
            as_of = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with _CACHE_LOCK:
                _LIVE_SNAP_CACHE = (time.time(), snap, as_of)
                _LIVE_SNAP_LAST_GOOD = (time.time(), today_ymd, snap, as_of)
            return snap, as_of, "INTRADAY", False
        except Exception:
            with _CACHE_LOCK:
                lg_ts, lg_ymd, lg_df, lg_as_of = _LIVE_SNAP_LAST_GOOD
            if not lg_df.empty and lg_ymd == today_ymd and (now_ts - lg_ts) <= 7200.0:
                return lg_df, lg_as_of, "INTRADAY", True
            raise


def _get_live_ths_intraday_pool(today_ymd: str) -> tuple[pd.DataFrame, str]:
    """Fetch live intraday THS limit-up pool (15s dedup) for real-time concept theme clustering."""
    global _LIVE_THS_POOL_CACHE
    now_ts = time.time()
    with _CACHE_LOCK:
        c_ts, c_ymd, c_df, c_as_of = _LIVE_THS_POOL_CACHE
        if c_ymd == today_ymd and (now_ts - c_ts) < 15.0:
            return c_df, c_as_of
    try:
        df = fetch_ths_limit_up_pool(today_ymd)
        as_of = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with _CACHE_LOCK:
            _LIVE_THS_POOL_CACHE = (time.time(), today_ymd, df, as_of)
        return df, as_of
    except Exception as exc:
        log.warning("Intraday THS limit-up pool fetch failed (%s); falling back to Shenwan-only live stats", exc)
        return pd.DataFrame(), ""


def _compute_snapshot_breadth_and_industries(snap: pd.DataFrame) -> dict[str, Any]:
    """Compute exact full-market breadth, intraday sentiment proxy (Track B), and Shenwan industry limit-up counts."""
    valid = snap[snap["close_raw"].notna() & (snap["close_raw"] > 0)].copy()
    if valid.empty:
        return {
            "valid_cnt": 0,
            "up_cnt": 0,
            "dn_cnt": 0,
            "flat_cnt": 0,
            "med_pct": 0.0,
            "tot_amt_tril": 0.0,
            "lu_all": 0,
            "ld_all": 0,
            "lu_main_non_st": 0,
            "ld_main_non_st": 0,
            "intraday_sentiment": "盘前集合竞价/开盘前暂未形成连续成交",
            "top_ind_gain": pd.DataFrame(columns=["n", "avg_pct"]),
            "bot_ind_gain": pd.DataFrame(columns=["n", "avg_pct"]),
            "ind_lu_df": pd.DataFrame(columns=["industry", "n", "avg_pct", "lu_main_cnt", "lu_all_cnt", "leaders"]),
            "lu_stocks_df": pd.DataFrame(),
        }

    up_cnt = int((valid["pct"] > 0).sum())
    dn_cnt = int((valid["pct"] < 0).sum())
    flat_cnt = int((valid["pct"] == 0).sum())
    med_pct = float(valid["pct"].median())
    tot_amt_tril = float(valid["amount"].fillna(0.0).sum()) / 1e12

    # Exact A-share board-aware limit-up / limit-down detection
    is_lu_list: list[int] = []
    is_ld_list: list[int] = []
    for r in valid[["board", "is_st", "close_raw", "pre_close_raw", "pct"]].itertuples(index=False, name=None):
        board, is_st_val, c_px, pc_px, pct_val = r
        row_st = bool(is_st_val)
        b_str = str(board or "sz_main")
        thresh = limit_pct_threshold(b_str, row_st) * 100.0 - 0.35
        hit_up = False
        hit_dn = False
        if pd.notna(pc_px) and float(pc_px) > 0:
            up_px = limit_up_price(float(pc_px), b_str, row_st)
            dn_px = limit_down_price(float(pc_px), b_str, row_st)
            hit_up = (float(c_px) >= up_px - 0.005) or (pd.notna(pct_val) and float(pct_val) >= thresh)
            hit_dn = (float(c_px) <= dn_px + 0.005) or (pd.notna(pct_val) and float(pct_val) <= -thresh)
        elif pd.notna(pct_val):
            hit_up = float(pct_val) >= thresh
            hit_dn = float(pct_val) <= -thresh
        is_lu_list.append(int(hit_up))
        is_ld_list.append(int((not hit_up) and hit_dn))

    valid["is_lu_live"] = is_lu_list
    valid["is_ld_live"] = is_ld_list
    non_st = valid[valid["is_st"].fillna(0).astype(int) == 0]
    main_non_st = non_st[non_st["board"].isin(["sh_main", "sz_main"])]

    lu_all = int(non_st["is_lu_live"].sum())
    ld_all = int(non_st["is_ld_live"].sum())
    lu_main_non_st = int(main_non_st["is_lu_live"].sum())
    ld_main_non_st = int(main_non_st["is_ld_live"].sum())

    # Track B: Intraday live sentiment proxy (guards against blindly trusting T-1 S2_RELAY_BULL on meltdown days!)
    if dn_cnt >= 3800 or (ld_all >= 15 and med_pct <= -1.0):
        intraday_sentiment = "🔴 盘中退潮/普跌恐慌（T+0实时转弱，严禁按昨日高潮状态机盲目追高或给🟢！）"
    elif dn_cnt >= 3000 or (ld_all >= 8 and med_pct <= -0.5):
        intraday_sentiment = "🟠 盘中分歧退潮偏弱（赚钱效应收缩，严禁照搬昨日S2高潮基准激进开仓！）"
    elif up_cnt >= 3800 and med_pct >= 1.0 and ld_all <= 5:
        intraday_sentiment = "🟢 盘中普涨修复/多头占优"
    elif up_cnt >= 3000 and med_pct >= 0.3 and ld_all <= 8:
        intraday_sentiment = "🟡 盘中偏暖修复（结构性多头）"
    else:
        intraday_sentiment = "⚖️ 盘中结构分化轮动（精选核心、忌追杂毛）"

    valid_ind = valid[valid["industry"].notna() & (valid["industry"] != "UNKNOWN")]
    ind_gain = (
        valid_ind.groupby("industry")
        .agg(n=("code", "size"), avg_pct=("pct", "mean"))
        .query("n >= 8")
    )
    top_ind_gain = ind_gain.sort_values("avg_pct", ascending=False).head(6)
    bot_ind_gain = ind_gain.sort_values("avg_pct", ascending=True).head(4)

    # Real-time Shenwan industry limit-up aggregation (non-ST)
    non_st_ind = non_st[non_st["industry"].notna() & (non_st["industry"] != "UNKNOWN")].copy()
    non_st_ind["is_lu_main"] = (
        (non_st_ind["is_lu_live"] == 1) & non_st_ind["board"].isin(["sh_main", "sz_main"])
    ).astype(int)
    ind_lu_rows: list[dict[str, Any]] = []
    for ind_name, grp in non_st_ind.groupby("industry"):
        lu_m = int(grp["is_lu_main"].sum())
        lu_a = int(grp["is_lu_live"].sum())
        avg_p = float(grp["pct"].mean())
        lu_sub = grp[grp["is_lu_live"] == 1].sort_values(["is_lu_main", "amount"], ascending=[False, False])
        leaders = [
            f"{x['code']}{x['name']}({'主板' if x['board'] in ('sh_main', 'sz_main') else '双创/北交'})"
            for _, x in lu_sub.head(4).iterrows()
        ]
        ind_lu_rows.append(
            {
                "industry": str(ind_name),
                "n": int(len(grp)),
                "avg_pct": avg_p,
                "lu_main_cnt": lu_m,
                "lu_all_cnt": lu_a,
                "leaders": leaders,
            }
        )
    ind_lu_df = (
        pd.DataFrame(ind_lu_rows)
        .sort_values(["lu_main_cnt", "lu_all_cnt", "avg_pct"], ascending=[False, False, False])
        .reset_index(drop=True)
        if ind_lu_rows
        else pd.DataFrame(columns=["industry", "n", "avg_pct", "lu_main_cnt", "lu_all_cnt", "leaders"])
    )
    lu_stocks_df = non_st[non_st["is_lu_live"] == 1].sort_values("amount", ascending=False).copy()

    return {
        "valid_cnt": len(valid),
        "up_cnt": up_cnt,
        "dn_cnt": dn_cnt,
        "flat_cnt": flat_cnt,
        "med_pct": med_pct,
        "tot_amt_tril": tot_amt_tril,
        "lu_all": lu_all,
        "ld_all": ld_all,
        "lu_main_non_st": lu_main_non_st,
        "ld_main_non_st": ld_main_non_st,
        "intraday_sentiment": intraday_sentiment,
        "top_ind_gain": top_ind_gain,
        "bot_ind_gain": bot_ind_gain,
        "ind_lu_df": ind_lu_df,
        "lu_stocks_df": lu_stocks_df,
    }


def get_realtime_market_context() -> str:
    """Gather dual-track market context:
    - Track B (INTRADAY real-time): full-market breadth, intraday sentiment proxy, real-time Shenwan industry limit-up counts & gainers
    - Track A (CLOSED T-1 benchmark): S0-S3 closed regime state machine & T-1 clustered themes (explicitly fenced off as intraday_available=false!)
    """
    global _MARKET_CLOSED_CACHE
    is_live = _is_trading_hours()
    now_ts = time.time()
    if not is_live:
        with _CACHE_LOCK:
            if now_ts - _MARKET_CLOSED_CACHE[0] < 600.0 and _MARKET_CLOSED_CACHE[1]:
                return _MARKET_CLOSED_CACHE[1]

    ops = OpsDB()
    wh = DuckDBWarehouse()
    now_dt = datetime.now()
    today_ymd = now_dt.strftime("%Y-%m-%d")
    _, live_session_status, live_phase_cn, _ = _get_live_session_meta(now_dt)
    reg = ops.query_df("SELECT * FROM regime_history ORDER BY trade_date DESC LIMIT 1")
    latest_td = str(reg["trade_date"].iloc[0]) if not reg.empty else today_ymd
    parts: list[str] = []

    try:
        snap, as_of, snap_status, is_degraded = _get_live_market_snapshot_bundle(latest_td=latest_td)
        session_status = live_session_status if snap_status == "INTRADAY" else snap_status
        stats = _compute_snapshot_breadth_and_industries(snap)
        parts.append(
            f"【数据时效头】as_of={as_of}｜session_status={session_status}｜phase={live_phase_cn}｜"
            f"intraday_realtime={'true' if snap_status == 'INTRADAY' else 'false'}｜stale_fallback={'true' if is_degraded else 'false'}"
        )
        if snap_status == "INTRADAY":
            deg_note = "（⚠️网络降级复用今日稍早快照）" if is_degraded else ""
            snap_label = f"{live_phase_cn}全市场广度（{as_of} 主证据{deg_note}）"
        else:
            snap_label = f"最近已收盘全市场广度（{as_of} 收盘快照 · 当前休市）"

        top_str = "、".join(f"{idx}({r['avg_pct']:+.2f}%)" for idx, r in stats["top_ind_gain"].iterrows()) if not stats["top_ind_gain"].empty else "暂无"
        bot_str = "、".join(f"{idx}({r['avg_pct']:+.2f}%)" for idx, r in stats["bot_ind_gain"].iterrows()) if not stats["bot_ind_gain"].empty else "暂无"
        ind_lu_hot = (
            stats["ind_lu_df"][stats["ind_lu_df"]["lu_all_cnt"] >= 1].head(8)
            if (not stats["ind_lu_df"].empty and "lu_all_cnt" in stats["ind_lu_df"].columns)
            else pd.DataFrame()
        )
        lu_ind_str = (
            "、".join(
                f"{r['industry']}(主板{int(r['lu_main_cnt'])}家/全{int(r['lu_all_cnt'])}家)"
                for _, r in ind_lu_hot.iterrows()
            )
            if not ind_lu_hot.empty
            else "暂无非ST涨停行业"
        )

        snap_block = (
            f"【{snap_label}】有效标的 {stats['valid_cnt']} 只｜上涨 {stats['up_cnt']} 家 / 下跌 {stats['dn_cnt']} 家 / 平盘 {stats['flat_cnt']} 家｜"
            f"全市场中位涨跌幅 {stats['med_pct']:+.2f}%｜两市总成交额 {stats['tot_amt_tril']:.2f} 万亿｜"
            f"非ST涨停 {stats['lu_all']} 家（主板 {stats['lu_main_non_st']} 家） / 非ST跌停 {stats['ld_all']} 家（主板 {stats['ld_main_non_st']} 家）"
        )
        if snap_status == "INTRADAY":
            snap_block += f"\n【轨B · {live_phase_cn}情绪粗判 ({as_of} · 主证据)】{stats['intraday_sentiment']}"
        snap_block += (
            f"\n【申万行业涨停家数 Top8 ({as_of} · 口径：申万行业)】{lu_ind_str}"
            f"\n【领涨行业 ({as_of} · 申万行业)】{top_str}"
            f"\n【领跌行业 ({as_of} · 申万行业)】{bot_str}"
        )
        # Also attach real-time THS concept limit-up Top4 so market breadth never misses concept mainlines!
        if snap_status == "INTRADAY":
            try:
                live_ths, ths_as_of = _get_live_ths_intraday_pool(today_ymd)
                if not live_ths.empty:
                    cl_live, sm_live = cluster_daily_themes(live_ths)
                    if not sm_live.empty:
                        c_parts = []
                        for _, cr in sm_live.head(4).iterrows():
                            th_nm = str(cr["theme"])
                            sub_c = cl_live[cl_live["main_theme"] == th_nm].sort_values(
                                ["boards", "order_amount"], ascending=[False, False]
                            )
                            top_ldr = ""
                            if not sub_c.empty:
                                x0 = sub_c.iloc[0]
                                hd_lbl = str(x0.get("high_days") or f"{int(x0['boards'])}板")
                                top_ldr = f"|龙头:{x0['code']}{x0['name']}({hd_lbl})"
                            c_parts.append(f"{th_nm}[{int(cr['theme_cnt'])}家|梯队{cr['ladder']}{top_ldr}]")
                        snap_block += f"\n【同花顺概念实时涨停 Top4 ({ths_as_of} · 口径：概念题材，选主线优先看此口径！)】" + "；".join(c_parts)
            except Exception:
                pass
        parts.append(snap_block)
    except Exception as exc:
        idx_fb = _fetch_tencent_major_indices_line()
        if idx_fb:
            parts.append(idx_fb)
        parts.append(f"【全市场实时快照】拉取失败({exc})，请结合上方腾讯实时指数参考")

    if not reg.empty:
        r = reg.iloc[0]
        reg_td = str(r["trade_date"])
        parts.append(get_daily_primary_battlefield(str(r["state"])))
        if is_live and reg_td < today_ymd:
            parts.append(
                f"【⚠️ 轨A · 上一已收盘交易日情绪状态机 ({reg_td} · 仅收盘有效 / intraday_available=false，仅作T-1参照基准，严禁当作今日实时结论！）】"
                f"状态={r['state']}｜最高连板={int(r['max_board'])}板｜"
                f"主板首板={int(r['fb_cnt'])}家｜3日2进3晋级率={float(r['promo_2to3'])*100:.1f}%｜"
                f"昨涨停溢价={float(r['zt_prem_close']):+.2f}%｜核按钮={int(r['nuclear_cnt'])}｜跌停={int(r['dt_cnt'])}｜"
                f"轨一上限={float(r['track1_cap'])*100:.0f}% / 轨二上限={float(r['track2_cap'])*100:.0f}%｜依据：{r['reason']}"
            )
        else:
            parts.append(
                f"【最新已收盘情绪状态机 ({reg_td} · CLOSED)】状态={r['state']}｜最高连板={int(r['max_board'])}板｜"
                f"主板首板={int(r['fb_cnt'])}家｜3日2进3晋级率={float(r['promo_2to3'])*100:.1f}%｜"
                f"昨涨停今日溢价={float(r['zt_prem_close']):+.2f}%｜核按钮={int(r['nuclear_cnt'])}｜跌停={int(r['dt_cnt'])}｜"
                f"轨一上限={float(r['track1_cap'])*100:.0f}% / 轨二上限={float(r['track2_cap'])*100:.0f}%｜依据：{r['reason']}"
            )

    if wh.has_table("limit_up_pool"):
        latest_pd = wh.query("SELECT MAX(trade_date) AS d FROM limit_up_pool")["d"].iloc[0]
        if latest_pd:
            latest_pd_s = str(latest_pd)
            pool = wh.query("SELECT * FROM limit_up_pool WHERE trade_date = ?", [latest_pd_s])
            _, summary = cluster_daily_themes(pool)
            if not summary.empty:
                th_str = "；".join(
                    f"{r['theme']}[{int(r['theme_cnt'])}家|梯队{r['ladder']}|封单{r['total_seal_yi']}亿]"
                    for _, r in summary.head(6).iterrows()
                )
                if is_live and latest_pd_s < today_ymd:
                    parts.append(
                        f"【⚠️ 仅收盘有效 · 上一已收盘交易日 ({latest_pd_s}) 概念题材涨停聚类（intraday_available=false，仅作T-1参照，盘中实时行业涨停请看上方申万行业实时榜或调 get_sector_rotation_and_leaders！）】{th_str}"
                    )
                else:
                    parts.append(f"【最近已收盘概念题材涨停聚类 ({latest_pd_s} · 口径：同花顺概念题材)】{th_str}")

    res = "\n".join(parts)
    if not is_live:
        with _CACHE_LOCK:
            _MARKET_CLOSED_CACHE = (now_ts, res)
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


def get_non_mainboard_warning(code: str) -> str:
    """Return a hard permission warning banner if code is outside Main-Board (60/00)."""
    c = str(code or "").strip()
    if c.startswith(("300", "301")):
        board_cn = "创业板(300/301)"
    elif c.startswith(("688", "689")):
        board_cn = "科创板(688)"
    elif c.startswith(("8", "4", "92")):
        board_cn = "北交所(8/4/92)"
    else:
        return ""
    return (
        f"🚫【账户权限硬红线】`{c}` 属于 **{board_cn}**，当前实盘账户【未开通】该板块交易权限"
        f"（仅可交易沪深主板 `60/00` 开头标的）！严禁制定买入计划或建议下单，仅可作为板块风向标参考！"
    )


def get_stock_xray_context(code: str) -> str:
    """Full 4-pillar X-ray diagnosis: live quote + live intraday industry resonance + T-1 RegPressure + PIT holders + 30d announcements."""
    c = normalize_code(code)
    wh = DuckDBWarehouse()
    ops = OpsDB()
    now_dt = datetime.now()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    today_ymd = now_dt.strftime("%Y-%m-%d")
    is_live, session_status, phase_cn, is_early_open = _get_live_session_meta(now_dt)
    parts = [
        f"【个股穿透诊断：{c}】",
        f"【数据时效头】as_of={now_str}｜session_status={session_status}｜phase={phase_cn}｜intraday_realtime={'true' if is_live else 'false'}",
    ]
    board_warn = get_non_mainboard_warning(c)
    if board_warn:
        parts.append(board_warn)

    # 1. Quote (accurately labeled with exact HH:MM:SS during trading hours!)
    q_label = f"{phase_cn}盘口 ({now_dt.strftime('%H:%M:%S')} · 当日主证据)" if is_live else "最近收盘盘口快照（当前休市，非今日实时交易）"
    amt_label = "今日累计成交额" if is_live else "收盘成交额"
    live_amt_yi = 0.0
    try:
        q = fetch_auction_batch([c])
        if not q.empty:
            r = q.iloc[0]
            live_amt_yi = float(r["auc_amt_yi"] or 0.0)
            last_px = float(r["last_px"] or 0.0)
            pre_c = float(r["pre_close"] or 0.0)
            chg_pct = ((last_px / pre_c) - 1.0) * 100.0 if (last_px > 0 and pre_c > 0) else 0.0
            vwap_val = float(r.get("vwap") or 0.0)
            vwap_s = f"｜分时均线 {vwap_val:.2f}" if vwap_val > 0 else ""
            nm_s = str(r.get("name") or "")
            lim_ratio = 0.05 if ("ST" in nm_s.upper()) else (0.20 if c.startswith(("300", "301", "688")) else 0.10)
            lim_s = ""
            if pre_c > 0 and last_px > 0:
                td_dn = round(pre_c * (1.0 - lim_ratio), 2)
                td_up = round(pre_c * (1.0 + lim_ratio), 2)
                nxt_dn = round(last_px * (1.0 - lim_ratio), 2)
                nxt_up = round(last_px * (1.0 + lim_ratio), 2)
                lim_s = f"｜今日涨跌停 {td_up:.2f}/{td_dn:.2f}｜次日参考涨跌停(按现价±{int(lim_ratio*100)}%) {nxt_up:.2f}/{nxt_dn:.2f}"
            parts.append(
                f"【{q_label}】{r['name']}({c}) 现价/收盘 {last_px:.2f} 元({chg_pct:+.2f}%)｜开盘 {r['open_px']}({r['open_pct']:+.2f}%)｜"
                f"前收 {pre_c:.2f}{vwap_s}｜{amt_label} {live_amt_yi:.2f} 亿{lim_s}"
            )
    except Exception as exc:
        parts.append(f"【{q_label}】拉取失败({exc})")

    # 2. Local Parquet history + exact RegPressureEngine + CYQ chip distribution + explicit prev-day FULL volume & MA5/MA20
    if wh.has_table("daily_bars") and wh.has_table("index_bars"):
        bars = wh.query("SELECT * FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 125", [c])
        if not bars.empty:
            bars = bars.sort_values("trade_date").reset_index(drop=True)
            chip = compute_chip_distribution(bars, current_price=last_px if "last_px" in locals() and last_px > 0 else None)
            if chip:
                ov_s = f"｜上方最大套牢峰 `{chip['overhead_peak_px']:.2f}`" if chip.get("overhead_peak_px") else "｜上方无明显套牢峰"
                sp_s = (
                    f"｜下方筹码支撑峰 `{chip['support_peak_px']:.2f}`"
                    if chip.get("support_peak_px")
                    else f"｜下方无明显筹码支撑峰（获利盘仅 {chip['profit_ratio_pct']:.1f}%，严禁把现价附近当支撑峰设止损）"
                )
                parts.append(
                    f"【筹码分布估算（120日换手衰减CYQ）】"
                    f"当前获利盘 `{chip['profit_ratio_pct']:.1f}%`（套牢盘 `{chip['trapped_ratio_pct']:.1f}%`）｜"
                    f"市场平均成本 `{chip['avg_cost']:.2f}`｜90%筹码区 `{chip['cost_90_low']:.2f}~{chip['cost_90_high']:.2f}`(集中度`{chip['concentration_90_pct']:.1f}%`)"
                    f"{ov_s}{sp_s}"
                )
            rp_bars = bars.tail(70).reset_index(drop=True)
            idx_df = wh.query("SELECT trade_date, index_key, close FROM index_bars WHERE trade_date >= ?", [rp_bars["trade_date"].iloc[0]])
            idx_maps = {k: g.set_index("trade_date")["close"] for k, g in idx_df.groupby("index_key")}
            rp = compute_reg_pressure_series(rp_bars, idx_maps)
            last = rp.iloc[-1]
            last_td = str(last["trade_date"])
            ind_name = str(last.get("industry") or "UNKNOWN")
            cur_af = float(last["adj_factor"] or 1.0)
            c_prev = last["close_raw"] * cur_af
            c_60_row = rp.iloc[-min(len(rp), 61)]
            c_60 = c_60_row["close_raw"] * c_60_row["adj_factor"]
            gain60 = (c_prev / c_60 - 1.0) * 100.0 if c_60 > 0 else 0.0
            today_ymd = now_dt.strftime("%Y-%m-%d")
            # Prevent 15:01-15:05 self-comparison (1.00x) when today's bar is already written into daily_bars!
            prev_row_for_vol = rp.iloc[-2] if (last_td >= today_ymd and len(rp) >= 2) else last
            prev_vol_td = str(prev_row_for_vol.get("trade_date") or last_td)
            prev_amt_yi = float(prev_row_for_vol.get("amount") or 0.0) / 1e8
            prev_turn = float(prev_row_for_vol.get("turnover") or 0.0)
            amt5_avg_yi = float(rp["amount"].tail(5).mean() / 1e8) if "amount" in rp.columns else prev_amt_yi
            ma5 = float((rp["close_raw"].tail(5) * rp["adj_factor"].tail(5)).mean() / cur_af) if len(rp) >= 5 else float(last["close_raw"])
            ma20 = float((rp["close_raw"].tail(20) * rp["adj_factor"].tail(20)).mean() / cur_af) if len(rp) >= 20 else ma5
            vol_proj_str = ""
            if is_live and live_amt_yi > 0 and prev_amt_yi > 0.05:
                proj_yi, mins = estimate_intraday_volume_projection(live_amt_yi, now_dt)
                if proj_yi is not None and mins >= 240:
                    vr = live_amt_yi / prev_amt_yi
                    vr5_s = f"/vs5日均额量比={live_amt_yi / amt5_avg_yi:.2f}x" if amt5_avg_yi > 0.05 else ""
                    vol_proj_str = f"｜今日已收盘全天量={live_amt_yi:.2f}亿（对比昨全天量比={vr:.2f}x{vr5_s}）"
                elif proj_yi is not None and mins > 0:
                    vr = proj_yi / prev_amt_yi
                    vr5_s = f"/vs5日均额量比={proj_yi / amt5_avg_yi:.2f}x" if amt5_avg_yi > 0.05 else ""
                    vol_proj_str = f"｜今日盘中折算全天量≈{proj_yi:.2f}亿（对比昨全天量比={vr:.2f}x{vr5_s}，严禁拿盘中累计额直接当全天量）"

            # During INTRADAY, compute TODAY's real-time same-industry Main-Board limit-up count so LLM NEVER mistakes T-1 for today!
            if is_live and ind_name != "UNKNOWN":
                try:
                    snap_live, snap_as_of, _, _ = _get_live_market_snapshot_bundle(latest_td=last_td)
                    live_stats = _compute_snapshot_breadth_and_industries(snap_live)
                    ind_row = live_stats["ind_lu_df"][live_stats["ind_lu_df"]["industry"] == ind_name]
                    if not ind_row.empty:
                        ir = ind_row.iloc[0]
                        live_mb = int(ir["lu_main_cnt"])
                        live_all = int(ir["lu_all_cnt"])
                        live_avg = float(ir["avg_pct"])
                        live_leaders = "、".join(ir["leaders"][:3]) if ir["leaders"] else "无"
                        live_tag = "🔥今日盘中强共振" if live_mb >= 3 else ("🟡今日盘中零星活跃" if live_mb >= 1 else "❄️今日盘中无主板涨停")
                        early_warn = (
                            " ⚠️【早盘前15分钟警示：当前刚开盘不久，当日涨停梯队尚未展开，严禁仅凭此刻涨停家数偏少就武断判定“板块梯队断裂”！】"
                            if is_early_open
                            else ""
                        )
                        parts.append(
                            f"【{phase_cn}同行业热度 ({snap_as_of} · 申万行业[{ind_name}]口径 · 当日主证据)】"
                            f"今日主板涨停={live_mb}家（全市场非ST涨停={live_all}家｜行业均涨={live_avg:+.2f}%｜前排：{live_leaders}｜{live_tag}）{early_warn}"
                        )
                        # Abnormal independent crash detector (prevents AI from rationalizing insider leaks as "利空出尽/次日大概率反抽"!)
                        if (
                            "chg_pct" in locals()
                            and chg_pct <= -6.0
                            and (live_avg - chg_pct) >= 5.0
                            and "vr" in locals()
                            and vr >= 1.80
                        ):
                            parts.append(
                                f"🚨【疑似未披露重大利空/资金提前抢跑红警】"
                                f"申万[{ind_name}]行业均涨 {live_avg:+.2f}%，但该股放量 {vr:.2f}x 独立暴跌 {chg_pct:+.2f}%（超额跑输行业 {live_avg - chg_pct:.1f} 个百分点）！"
                                f"【硬禁令】严禁强行归因并断言“利空已落地/出尽”，严禁给出“明日大概率反抽”的乐观判断，严禁建议补仓，必须按“防范次日一字跌停流动性锁死”做最坏预案！"
                            )
                except Exception as exc:
                    log.warning("Live intraday industry lookup failed for %s (%s): %s", c, ind_name, exc)

            # Closed-session (T-1 during intraday, or today post-close) Shenwan industry limit-up resonance
            ind_res_str = ""
            try:
                ind_lu = wh.query(
                    "SELECT COUNT(DISTINCT code) AS cnt, MAX(streak_days) AS mb FROM daily_bars WHERE trade_date = ? AND industry = ? AND is_st = 0 AND is_limit_up = 1 AND board IN ('sh_main', 'sz_main')",
                    [last_td, ind_name],
                )
                if not ind_lu.empty:
                    icnt = int(ind_lu["cnt"].iloc[0] or 0)
                    imb = int(ind_lu["mb"].iloc[0] or 0)
                    if is_live and last_td < today_ymd:
                        ind_res_str = f"｜上一交易日({last_td})收盘同行业主板涨停={icnt}家(最高{imb}板·⚠️仅T-1参照，非今日实时！)"
                    else:
                        rtag = "🔥主线强共振" if icnt >= 3 else "⚠️孤立单点/无板块梯队"
                        ind_res_str = f"｜当日({last_td})收盘同行业主板涨停={icnt}家(最高{imb}板·{rtag})"
            except Exception:
                pass

            is_t1_stale = is_live and last_td < today_ymd
            hist_header = (
                f"【⚠️ 上一已收盘交易日历史量价与监管异动 ({last_td} · T-1收盘基准/intraday_available=false，非今日实时！)】"
                if is_t1_stale
                else f"【已收盘历史量价与监管异动 ({last_td} · CLOSED)】"
            )
            amt_day_label = (
                f"上一交易日({prev_vol_td})全天成交额"
                if (is_live and last_td >= today_ymd and prev_vol_td < last_td)
                else ("当日全天成交额" if last_td == today_ymd else f"上一交易日({last_td})全天成交额")
            )
            streak_label = f"截至{last_td}收盘连板" if is_t1_stale else f"{last_td}收盘连板"
            parts.append(
                f"{hist_header}申万行业={ind_name}{ind_res_str}｜{streak_label}={int(last['streak_days'])}板｜"
                f"近60日涨幅(截至{last_td})={gain60:+.1f}%｜流通市值={float(last['mktcap_float_yi']):.1f}亿｜"
                f"{amt_day_label}={prev_amt_yi:.2f}亿(换手{prev_turn:.2f}%，5日均额{amt5_avg_yi:.2f}亿){vol_proj_str}｜"
                f"均线(截至{last_td}) MA5={ma5:.2f} / MA20={ma20:.2f}｜"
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

    # 4.5 Unified RiskGate mandatory transparent check (dual-scope pledge + financials + 30d negative filings + 1y regulatory history + live 7x24 flash!)
    try:
        from src.strategy.risk_gate import evaluate_stock_risk_gate

        rg = evaluate_stock_risk_gate(
            c,
            stock_name=nm_s if "nm_s" in locals() else "",
            include_live_ann=True,
            include_live_news=True,
            wh=wh,
        )
        parts.append(f"【统一排雷硬闸门（必读·红/黄/未核验均严禁直接给🟢）】{rg['one_liner']}")
    except Exception as rg_exc:
        parts.append(f"【统一排雷硬闸门】排雷：[⚪接口未核验·禁给🟢]｜核验异常({rg_exc})，按保守风控禁止给🟢")

    # 5. Recent Eastmoney announcements (positive catalyst + negative veto)
    try:
        ann = fetch_stock_announcements(c, page_size=20)
        if not ann.empty:
            neg_rows = ann[ann["is_neg_veto"] == 1]
            cat_rows = ann[ann["catalyst_type"] != "NONE"]
            # Rank: 1) negative veto & hard catalysts, 2) substantive announcements (is_excluded==0), 3) routine attachments
            important = ann[(ann["is_neg_veto"] == 1) | (ann["catalyst_type"] != "NONE")]
            substantive = ann[
                (ann["is_neg_veto"] == 0)
                & (ann["catalyst_type"] == "NONE")
                & (ann.get("is_excluded", 0) == 0)
            ]
            routine = ann[
                (ann["is_neg_veto"] == 0)
                & (ann["catalyst_type"] == "NONE")
                & (ann.get("is_excluded", 0) == 1)
            ]
            max_show = 12
            shown = pd.concat([important, substantive, routine], ignore_index=True).head(max_show)

            def _fmt_ann_ts(ts_val: Any) -> str:
                s = str(ts_val or "").strip()
                if len(s) >= 16 and not s.endswith("00:00:00") and s[11:16] != "00:00":
                    return s[:16]
                return s[:10]

            recent_titles = [
                f"  - [{_fmt_ann_ts(r['publish_ts'])}] ({r['catalyst_type']}{'|🚨负面否决' if r['is_neg_veto'] else ''}) {r['title']}"
                for _, r in shown.iterrows()
            ]
            omitted = max(0, len(ann) - len(shown))
            omit_note = f"（另有 {omitted} 条程序性附件/较早公告未展开，严禁据此断言某公告不存在）" if omitted > 0 else ""
            parts.append(
                f"【近期东财公告（拉取{len(ann)}条，展示前{len(shown)}条）】命中硬催化 {len(cat_rows)} 条，命中负面排雷 {len(neg_rows)} 条{omit_note}：\n"
                + "\n".join(recent_titles)
            )
    except Exception as exc:
        parts.append(f"【近期公告】拉取失败({exc})")

    return "\n".join(parts)


def _compute_account_cash_summary(ops: OpsDB | None = None) -> dict[str, Any]:
    """Alias to unified single-source-of-truth cash & short-budget accounting in live_guardian."""
    return compute_account_cash_summary(ops)


def get_action_card_and_auction_context() -> str:
    ops = OpsDB()
    wh = DuckDBWarehouse()
    today = datetime.now().strftime("%Y-%m-%d")
    parts = []
    cash_info = _compute_account_cash_summary(ops)
    total_yuan = float(cash_info["total_yuan"])
    avail_cash_yuan = float(cash_info["avail_cash_yuan"])
    rem_short_yuan = float(cash_info["remaining_short_budget_yuan"])
    rel_short_yuan = float(cash_info["released_short_budget_yuan"])
    cap_short_yuan = float(cash_info["regime_short_cap_yuan"])

    sigs = ops.query_df(
        "SELECT * FROM daily_signals WHERE trade_date = (SELECT MAX(trade_date) FROM daily_signals WHERE trade_date <= ?) ORDER BY neg_flag ASC, capital_score DESC",
        (today,),
    )
    if not sigs.empty:
        td = str(sigs["trade_date"].iloc[0])
        # Pre-compute same-industry Main-Board limit-up counts on signal trade_date so isolated single-point stocks are visibly flagged!
        ind_lu_map: dict[str, int] = {}
        code_ind_map: dict[str, str] = {}
        if wh.has_table("daily_bars"):
            try:
                ind_df = wh.query(
                    "SELECT industry, COUNT(DISTINCT code) AS cnt FROM daily_bars WHERE trade_date = ? AND is_st = 0 AND is_limit_up = 1 AND board IN ('sh_main', 'sz_main') GROUP BY industry",
                    [td],
                )
                if not ind_df.empty:
                    ind_lu_map = {str(r["industry"]): int(r["cnt"] or 0) for _, r in ind_df.iterrows()}
                sig_codes = [str(x) for x in sigs["code"].tolist()]
                ph = ",".join(["?"] * len(sig_codes))
                ci_df = wh.query(
                    f"SELECT code, industry FROM daily_bars WHERE trade_date = ? AND code IN ({ph})",
                    [td, *sig_codes],
                )
                if not ci_df.empty:
                    code_ind_map = {str(r["code"]): str(r["industry"] or "UNKNOWN") for _, r in ci_df.iterrows()}
            except Exception:
                pass

        rem_warn = "（⚠️不足2,000元佣金门槛，若不平掉现有短线则暂不可新开！）" if 0 < rem_short_yuan < 2000 else ""
        parts.append(get_daily_primary_battlefield(str(cash_info["regime_state"])))
        parts.append(
            f"【账户短线预算头】情绪 `{cash_info['regime_state']}` 短线总上限 `{cash_info['regime_t1_cap']*100:.0f}%`（`{cap_short_yuan:.0f}`元）｜"
            f"实盘短线已占 `{cash_info['short_yuan']:.0f}`元｜可用现金 `{avail_cash_yuan:.0f}`元｜"
            f"**继续持仓时剩余可新开短线预算=`{rem_short_yuan:.0f}`元**{rem_warn}｜若现有短线止损/平仓释放后可用短线额度=`{rel_short_yuan:.0f}`元"
        )
        parts.append(f"【最新盘后筛选作战卡 ({td})】共 {len(sigs)} 只（含有效候选与晚间负面否决标的）：")
        for _, r in sigs.iterrows():
            c = str(r["code"])
            role_s = "独立/待核实" if pd.isna(r["role"]) or str(r["role"]).lower() == "nan" else str(r["role"])
            tier_s = "独立/无主线" if pd.isna(r["theme_tier"]) or str(r["theme_tier"]).lower() == "nan" else str(r["theme_tier"])
            neg_flag = int(r["neg_flag"])
            # Dual-scope resonance badge: THS concept mainline (>=5 stocks & multi-tier) OR Shenwan industry (>=3 stocks)!
            # Prevents mislabeling cross-industry concept leaders (e.g. 人形机器人 19家) as isolated single-points!
            ind_nm = code_ind_map.get(c, "")
            ind_lu_cnt = ind_lu_map.get(ind_nm, 0) if ind_nm else 0
            m_th = re.search(r"\[(\d+)家\|([^\]]+)\]", tier_s)
            concept_cnt = int(m_th.group(1)) if m_th else 0
            concept_has_ladder = bool(m_th and "-" in m_th.group(2))
            is_concept_mainline = concept_cnt >= 5 and concept_has_ladder
            if is_concept_mainline:
                ind_tag = f"🔥概念主线强共振({tier_s}｜申万[{ind_nm or '未知'}]{ind_lu_cnt}家，属跨行业真主线，严禁按细分行业家数误判为孤立单点)"
            elif ind_nm:
                ind_tag = (
                    f"🔥申万[{ind_nm}]同行业涨停{ind_lu_cnt}家(主线共振)"
                    if ind_lu_cnt >= 3
                    else (
                        f"🟡申万[{ind_nm}]同行业涨停{ind_lu_cnt}家"
                        if ind_lu_cnt == 2
                        else f"⚠️申万[{ind_nm}]同行业仅{ind_lu_cnt}家涨停且无强概念主线(孤立单点/无板块梯队)"
                    )
                )
            else:
                ind_tag = ""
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
            px_raw = float(r["price_raw"] or 0.0)
            omax_px = float(r.get("open_max_px") or px_raw)
            cap_yuan = total_yuan * float(r["pos_cap"] or 0.12)
            # Check affordability & commission dead-zone at the worst-case valid open price (open_max_px)
            eval_px = max(px_raw, omax_px)
            one_lot_yuan = eval_px * 100.0
            max_lots = int(cap_yuan // one_lot_yuan) if one_lot_yuan > 0 else 0
            min_fee_lots = math.ceil(2000.0 / one_lot_yuan) if one_lot_yuan > 0 else 1
            if max_lots >= 1:
                if min_fee_lots > max_lots:
                    afford_str = (
                        f"⚠️佣金-上限整数手数死区(1手≈{one_lot_yuan:.0f}元<2000元佣金损耗高，买{min_fee_lots}手≈{min_fee_lots*one_lot_yuan:.0f}元超单票上限{cap_yuan:.0f}元)"
                    )
                elif one_lot_yuan < 2000.0:
                    afford_str = f"可买{min_fee_lots}~{max_lots}手（起买≥{min_fee_lots}手摊薄5元最低佣金，1手≈{one_lot_yuan:.0f}元）"
                else:
                    afford_str = f"可买≤{max_lots}手({max_lots*100}股，1手≈{one_lot_yuan:.0f}元)"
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
            ind_seg = f"｜{ind_tag}" if ind_tag else ""
            parts.append(
                f"- {status_tag} {c} {r['name']}（{r['track']}｜{role_s}｜{r['stage']}）\n"
                f"  题材：{tier_s}{ind_seg}｜潜龙分：{r['capital_score']}｜真实自由盘：{r['pit_free_yi']}亿（{inst_str}）｜{px_lbl}：{px_raw:.2f}元{track_hint}\n"
                f"  监管异动：{r['reg_status']}（距10日+100%红线剩 {r['boards_left']} 板）｜公告催化：{r['catalyst_tag']}{neg_detail}\n"
                f"  下交易日09:25有效竞价区间：{r['open_min_px']}~{r['open_max_px']}元（竞价额 {r['auc_amt_min_yi']}~{r['auc_amt_max_yi']}亿）｜单票上限：{float(r['pos_cap'])*100:.0f}%（{afford_str}）\n"
                f"  系统纪律备注：{r['action_note']}"
            )
        # Supplement: Mainline 1-2 board turnover leaders (strictly enforces negative-announcement & RED reg-pressure vetoes!)
        try:
            if wh.has_table("limit_up_pool") and wh.has_table("daily_bars"):
                p_td = wh.query("SELECT * FROM limit_up_pool WHERE trade_date = ?", [td])
                b_td = wh.query(
                    "SELECT code, name, board, industry, close_raw, amount, turnover, is_yizi_up, streak_days, mktcap_float_yi FROM daily_bars WHERE trade_date = ? AND board IN ('sh_main', 'sz_main') AND is_st = 0 AND is_limit_up = 1",
                    [td],
                )
                if not p_td.empty and not b_td.empty:
                    cl_td, _ = cluster_daily_themes(p_td)
                    m_sup = b_td.merge(
                        cl_td[["code", "main_theme", "theme_cnt", "role", "first_time"]],
                        on="code",
                        how="inner",
                    )
                    card_codes = set(sigs["code"].astype(str).tolist())
                    # Hard veto #1: exclude recent 15-day negative announcements (is_neg_veto=1)
                    sup_neg_codes: set[str] = set()
                    if wh.has_table("announcements"):
                        try:
                            since_15d = (datetime.strptime(td, "%Y-%m-%d") - timedelta(days=15)).strftime("%Y-%m-%d")
                            na_sup = wh.query(
                                "SELECT DISTINCT code FROM announcements WHERE substr(publish_ts, 1, 10) >= ? AND is_neg_veto = 1",
                                [since_15d],
                            )
                            if not na_sup.empty:
                                sup_neg_codes = {normalize_code(str(x)) for x in na_sup["code"].tolist()}
                        except Exception:
                            pass
                    m_sup["ind_lu"] = m_sup["industry"].map(lambda x: int(ind_lu_map.get(str(x), 0)))
                    m_sup["_ft_sort"] = m_sup["first_time"].fillna("").astype(str).replace("", "99:99:99")
                    sup_cand = m_sup[
                        (~m_sup["code"].isin(card_codes))
                        & (~m_sup["code"].isin(sup_neg_codes))
                        & (m_sup["streak_days"].between(1, 2))
                        & (m_sup["is_yizi_up"] == 0)
                        & ((m_sup["theme_cnt"] >= 4) | (m_sup["ind_lu"] >= 3))
                        & (m_sup["role"] != "TAIL_FOLLOWER")
                    ].sort_values(
                        ["streak_days", "theme_cnt", "ind_lu", "_ft_sort"],
                        ascending=[False, False, False, True],
                    )
                    if not sup_cand.empty:
                        # Hard veto #2: exclude RED severe regulatory anomaly candidates before taking top 4
                        idx_maps_sup: dict[str, pd.Series] = {}
                        if wh.has_table("index_bars"):
                            try:
                                idf_s = wh.query("SELECT trade_date, index_key, close FROM index_bars WHERE trade_date >= '2026-01-01' ORDER BY trade_date")
                                if not idf_s.empty:
                                    idx_maps_sup = {k: g.set_index("trade_date")["close"] for k, g in idf_s.groupby("index_key")}
                            except Exception:
                                pass
                        sup_items: list[str] = []
                        for _, sr in sup_cand.head(12).iterrows():
                            sc_code = str(sr["code"])
                            if idx_maps_sup:
                                try:
                                    s_bars = wh.query(
                                        "SELECT * FROM daily_bars WHERE code = ? AND trade_date <= ? ORDER BY trade_date DESC LIMIT 45",
                                        [sc_code, td],
                                    )
                                    if not s_bars.empty:
                                        s_bars = s_bars.sort_values("trade_date").reset_index(drop=True)
                                        rp_s = compute_reg_pressure_series(s_bars, idx_maps_sup)
                                        if not rp_s.empty and str(rp_s["reg_status"].iloc[-1]) == "RED":
                                            continue
                                except Exception:
                                    pass
                            s_px = float(sr["close_raw"] or 0.0)
                            s_lot = int(round(s_px * 100.0))
                            if s_lot > avail_cash_yuan:
                                s_tag = f"🏷️1手{s_lot}元(⚠️超可用现金{avail_cash_yuan:.0f}元)"
                            elif s_lot > total_yuan * 0.12:
                                s_tag = f"🏷️1手{s_lot}元(略超单票上限)"
                            elif s_lot < 2000:
                                s_tag = f"🏷️1手{s_lot}元(起买≥{math.ceil(2000 / max(1, s_lot))}手)"
                            else:
                                s_tag = f"1手{s_lot}元"
                            sup_items.append(
                                f"{sc_code}{sr['name']}({int(sr['streak_days'])}板换手｜{sr['main_theme']}[{int(sr['theme_cnt'])}家]｜收{s_px:.2f}｜{s_tag})"
                            )
                            if len(sup_items) >= 4:
                                break
                        if sup_items:
                            parts.append(
                                f"【🔥 概念主线 1–2 板换手前排补充观察 ({td} · 已排负面公告/RED异动，不因高价潜龙分低而埋没)】"
                                + "；".join(sup_items)
                            )
        except Exception as sup_exc:
            log.warning("Action card 1-2 board mainline supplement skipped: %s", sup_exc)
    dec = ops.query_df(
        "SELECT * FROM auction_decisions WHERE trade_date = (SELECT MAX(trade_date) FROM auction_decisions WHERE trade_date <= ?)",
        (today,),
    )
    now_dt = datetime.now()
    hhmm_now = now_dt.strftime("%H:%M")
    sig_td = str(sigs["trade_date"].iloc[0]) if not sigs.empty else ""
    if not dec.empty and (str(dec["trade_date"].iloc[0]) == today or now_dt.weekday() >= 5 or hhmm_now < "09:25"):
        td2 = str(dec["trade_date"].iloc[0])
        parts.append(f"【最近已发生的 09:25 竞价定盘 ({td2})】：")
        # Live intraday verification for TODAY's GO stocks after 09:30 so afternoon replies NEVER praise a failed GO trap!
        go_live_map: dict[str, dict[str, Any]] = {}
        if td2 == today and now_dt.weekday() < 5 and ("09:30" <= hhmm_now <= "15:35"):
            go_codes = [str(x) for x in dec[dec["decision"] == "GO"]["code"].tolist()]
            if go_codes:
                try:
                    gq = fetch_auction_batch(go_codes)
                    if not gq.empty and "code" in gq.columns:
                        go_live_map = gq.set_index("code").to_dict("index")
                except Exception:
                    pass
        for _, r in dec.iterrows():
            c_dec = str(r["code"])
            live_suffix = ""
            if str(r["decision"]) == "GO" and c_dec in go_live_map:
                gq_r = go_live_map[c_dec]
                lpx = float(gq_r.get("last_px") or 0.0)
                vwap = float(gq_r.get("vwap") or 0.0)
                pre_c = float(gq_r.get("pre_close") or r.get("pre_close") or 0.0)
                opx = float(r.get("open_px") or 0.0)
                if lpx > 0 and pre_c > 0:
                    lpct = (lpx / pre_c - 1.0) * 100.0
                    from_open = ((lpx / opx) - 1.0) * 100.0 if opx > 0 else 0.0
                    vwap_ok = (vwap <= 0) or (lpx >= vwap * 0.997)
                    if vwap_ok and from_open >= -1.5:
                        vtag = "✅盘中承接有效"
                    else:
                        vtag = f"❌盘中承接失败/高开回落({from_open:+.1f}% vs开盘，破均线严禁再称为机会！)"
                    vw_s = f"/均线{vwap:.2f}" if vwap > 0 else ""
                    live_suffix = f" ｜ 【{hhmm_now}实时复核】现价{lpx:.2f}({lpct:+.2f}%{vw_s})→{vtag}"
            parts.append(f"- [{r['decision']}] {c_dec} {r['name']} 开{r['open_px']}({r['open_pct']:+.2f}%)：{r['reason']}{live_suffix}")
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
    total_yuan = get_account_total_yuan(ops)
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


def get_positions_context(ops: OpsDB | None = None, now: datetime | None = None) -> str:
    ops = ops or OpsDB()
    wh = DuckDBWarehouse()
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")
    hhmm = now.strftime("%H:%M")
    is_trading_day = now.weekday() < 5
    if is_trading_day and hhmm >= "09:16":
        try:
            from src.bot.live_guardian import is_today_a_share_trading_day

            is_trading_day = is_today_a_share_trading_day(now)
        except Exception:
            pass
    in_intraday = is_trading_day and ("09:25" <= hhmm <= "15:35")

    cfg_risk = load_settings().get("risk") or {}
    total_yuan = get_account_total_yuan(ops)
    pos = ops.query_df("SELECT * FROM positions WHERE status = 'OPEN' ORDER BY entry_date DESC")
    closed_today = ops.query_df(
        "SELECT pos_id, code, name, shares, entry_price, exit_price, pnl_pct FROM positions WHERE status = 'CLOSED' AND exit_date = ? ORDER BY pos_id DESC",
        (today,),
    )
    alerts = ops.list_price_alerts(active_only=True)
    if pos.empty:
        base = f"【当前持仓】空仓（0 只 OPEN 持仓｜参考总资产 {total_yuan:.0f} 元，可用现金 100%）。"
        if not closed_today.empty:
            c_items = "；".join(
                f"{r['code']}{r['name']}({int(r.get('shares') or 0)}股@{float(r.get('exit_price') or 0):.2f}, {float(r.get('pnl_pct') or 0):+.2f}%)"
                for _, r in closed_today.iterrows()
            )
            base += f"\n【今日已平仓流水（仅此处属今日已卖出）】{c_items}"
        if not alerts.empty:
            al_str = "；".join(
                f"#{int(a['alert_id'])} {a['code']}{a['name']} {'≥' if a['direction']=='GTE' else '≤'}{a['trigger_px']}({a['action_text']})"
                for _, a in alerts.head(6).iterrows()
            )
            base += f"\n【已激活的自动价格提醒】{al_str}"
        return base

    # During A-share intraday hours, pull real-time quotes once for all OPEN positions so
    # PREFETCHED_GROUND_TRUTH NEVER evaluates stale T-1 close prices or contradicts holdings_brief!
    qmap: dict[str, dict[str, Any]] = {}
    if in_intraday:
        try:
            open_codes = list(dict.fromkeys(pos["code"].astype(str).tolist()))
            quotes = fetch_auction_batch(open_codes)
            if not quotes.empty and "code" in quotes.columns:
                qmap = quotes.set_index("code").to_dict("index")
        except Exception as exc:
            log.warning("get_positions_context live quote fetch failed (falling back to daily_bars): %s", exc)

    long_pct = 0.0
    short_pct = 0.0
    lines = [f"【当前持仓（严格以 OPEN 状态为准，共 {len(pos)} 只；未列入下方已平仓流水的均未卖出）】"]
    for _, p in pos.iterrows():
        c = str(p["code"])
        latest_bar = {"close_raw": float(p["entry_price"]), "is_limit_up": 0, "is_limit_down": 0}
        ma5 = None
        vwap_px = None
        vol_ratio = None
        prev_amt_yi = 0.0
        latest_td = ""
        if wh.has_table("daily_bars"):
            b = wh.query(
                "SELECT trade_date, close_raw, adj_factor, amount, is_limit_up, is_limit_down FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 5",
                [c],
            )
            if not b.empty:
                latest_td = str(b["trade_date"].iloc[0] or "")
                latest_bar = b.iloc[0].to_dict()
                if len(b) >= 5:
                    cur_af = float(b["adj_factor"].iloc[0]) or 1.0
                    ma5 = float((b["close_raw"] * b["adj_factor"]).mean() / cur_af)
            b_prev = wh.query(
                "SELECT amount FROM daily_bars WHERE code = ? AND trade_date < ? ORDER BY trade_date DESC LIMIT 1",
                [c, today],
            )
            if not b_prev.empty and pd.notna(b_prev["amount"].iloc[0]):
                prev_amt_yi = float(b_prev["amount"].iloc[0]) / 1e8

        ref_c = float(latest_bar.get("close_raw") or 0.0)
        if latest_td == today:
            px_tag = f"今日收盘({latest_td}) {ref_c:.2f}"
        elif latest_td:
            px_tag = f"昨收({latest_td}) {ref_c:.2f}"
        else:
            px_tag = "参考价"
        q = qmap.get(c, {})
        if in_intraday and q and latest_td < today:
            live_px = float(q.get("last_px") or q.get("open_px") or 0.0)
            pre_c = float(q.get("pre_close") or latest_bar.get("close_raw") or 0.0)
            if live_px > 0:
                chg_pct = ((live_px / pre_c) - 1.0) * 100.0 if pre_c > 0 else 0.0
                latest_bar = {
                    "close_raw": live_px,
                    "is_limit_up": int(chg_pct >= 9.7),
                    "is_limit_down": int(chg_pct <= -9.7),
                }
                v_raw = float(q.get("vwap") or 0.0)
                vwap_px = v_raw if v_raw > 0 else None
                cur_amt_yi = float(q.get("auc_amt_yi") or 0.0)
                proj_yi, mins = estimate_intraday_volume_projection(cur_amt_yi, now)
                if proj_yi is not None and mins > 0 and prev_amt_yi > 0:
                    vol_ratio = proj_yi / prev_amt_yi
                vr_s = f"/量比{vol_ratio:.2f}x" if vol_ratio is not None else ""
                if hhmm > "15:00":
                    px_tag = f"今日收盘快照({hhmm})现价{live_px:.2f}({chg_pct:+.2f}%{vr_s})"
                else:
                    px_tag = f"实时{hhmm}现价{live_px:.2f}({chg_pct:+.2f}%{vr_s})"

        adv = evaluate_live_position_exit(
            p.to_dict(),
            latest_bar,
            ma5=ma5,
            vwap=vwap_px,
            vol_ratio=vol_ratio,
            now=now,
        )
        acc = str(p.get("account_type") or p["track"])
        sh = int(p.get("shares") or 0)
        pp = float(p.get("pos_pct") or 0.0)
        if acc == "LONG_CORE" or str(p["track"]) == "LONG_CORE":
            long_pct += pp
        elif acc != "SIM_SHORT":
            short_pct += pp
        sh_s = f"｜{sh}股" if sh > 0 else ""
        rnote = str(p.get("review_note") or "").strip()
        rn_s = f"｜备注：{rnote[:350]}" if rnote else ""
        lines.append(
            f"- #{int(p['pos_id'])} {c} {p['name']} (账户:{acc} / 轨道:{p['track']}) "
            f"成本{float(p['entry_price']):.2f}｜{px_tag}{sh_s} 仓位{pp*100:.0f}%{rn_s} → 指令 `{adv.action}`：{adv.reason}"
        )

    if not closed_today.empty:
        c_items = "；".join(
            f"{r['code']}{r['name']}({int(r.get('shares') or 0)}股@{float(r.get('exit_price') or 0):.2f}, {float(r.get('pnl_pct') or 0):+.2f}%)"
            for _, r in closed_today.iterrows()
        )
        lines.append(f"【今日已平仓流水（仅此处属今日已卖出，上方 OPEN 持仓均仍在持有）】{c_items}")

    # Explicit separated dual-track capital accounting via unified single-source-of-truth helper!
    cash_info = _compute_account_cash_summary(ops)
    cash_yuan = float(cash_info["avail_cash_yuan"])
    cash_pct = float(cash_info["cash_pct"])
    long_pct_real = float(cash_info["long_pct"])
    short_pct_real = float(cash_info["short_pct"])
    rem_short = float(cash_info["remaining_short_budget_yuan"])
    rel_short = float(cash_info["released_short_budget_yuan"])
    cap_short = float(cash_info["regime_short_cap_yuan"])
    t1_single_yuan = min(cash_yuan, total_yuan * float(cfg_risk.get("track1_single_pos_cap", 0.12)))
    t3_single_yuan = min(cash_yuan, total_yuan * float(cfg_risk.get("track3_single_pos_cap", 0.15)))
    rem_warn = "（⚠️<2000元佣金门槛，平掉现有短线前暂不宜新开短线！）" if 0 < rem_short < 2000 else ""
    lines.append(
        f"【双轨资金池独立核算（严禁把长线底仓从短线轨一上限里重复扣减！卖出/止损现有持仓属回笼现金不占资金！）】\n"
        f"- 资金明细：参考总资产≈{total_yuan:.0f}元｜长线底仓已用≈{cash_info['long_yuan']:.0f}元({long_pct_real*100:.1f}%)｜"
        f"实盘短线已用≈{cash_info['short_yuan']:.0f}元({short_pct_real*100:.1f}%)｜剩余可用现金≈{cash_yuan:.0f}元({cash_pct*100:.1f}%)\n"
        f"- 短线剩余额度：当前情绪 `{cash_info['regime_state']}` 短线总上限 `{cash_info['regime_t1_cap']*100:.0f}%`({cap_short:.0f}元) → "
        f"继续持有现有短线时**剩余可新开短线预算仅 `{rem_short:.0f}` 元**{rem_warn}；若现有短线止损/平仓释放后恢复至 **`{rel_short:.0f}` 元**\n"
        f"- 单票上限参考：轨一单票上限≈{t1_single_yuan:.0f}元 / 轨三反转单票上限≈{t3_single_yuan:.0f}元"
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
    risk = fetch_stock_risk_profile(c)
    val = data.get("valuation") or {}
    name = val.get("name") or nm or c
    lines = [f"【基本面与财务排雷：{c} {name}】"]
    board_warn = get_non_mainboard_warning(c)
    if board_warn:
        lines.append(board_warn)
    if val:
        pe_s = f"{val['pe_dyn']:.1f}x" if val.get("pe_dyn") is not None else "N/A"
        pb_s = f"{val['pb']:.2f}x" if val.get("pb") is not None else "N/A"
        tmc = f"{val['total_mktcap_yi']:.1f}亿" if val.get("total_mktcap_yi") is not None else "N/A"
        fmc = f"{val['float_mktcap_yi']:.1f}亿" if val.get("float_mktcap_yi") is not None else "N/A"
        roe = f"{val['roe_pct']:.2f}%" if val.get("roe_pct") is not None else "N/A"
        gm = f"{val['gross_margin_pct']:.1f}%" if val.get("gross_margin_pct") is not None else "N/A"
        nm_val = val.get("net_margin_pct") if val.get("net_margin_pct") is not None else risk.get("net_margin_pct")
        nm_p = f"{nm_val:.1f}%" if nm_val is not None else "N/A"
        debt_val = val.get("debt_ratio_pct") if val.get("debt_ratio_pct") is not None else risk.get("debt_ratio_pct")
        debt = f"{debt_val:.1f}%" if debt_val is not None else "N/A"
        ryoy = f"{val['rev_yoy_pct']:+.1f}%" if val.get("rev_yoy_pct") is not None else "N/A"
        pyoy = f"{val['profit_yoy_pct']:+.1f}%" if val.get("profit_yoy_pct") is not None else "N/A"
        lines.append(
            f"- 估值与市值：总市值 {tmc}｜流通市值 {fmc}｜动态PE {pe_s}｜PB {pb_s}\n"
            f"- 盈利与偿债：最新报告期营收同比 {ryoy}｜归母净利同比 {pyoy}｜ROE {roe}｜毛利率 {gm}｜净利率 {nm_p}｜资产负债率 {debt}"
        )
    flags = list(data.get("red_flags") or [])
    for rf in (risk.get("risk_flags") or []):
        if rf not in flags:
            flags.append(rf)

    # Local 3-year adjusted price percentile from 8-year warehouse
    wh_f = DuckDBWarehouse()
    pct_3y_str = ""
    if wh_f.has_table("daily_bars"):
        b3 = wh_f.query(
            "SELECT close_raw, adj_factor FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 750",
            [c],
        )
        if not b3.empty and len(b3) >= 60:
            af3 = pd.to_numeric(b3["adj_factor"], errors="coerce").where(lambda s: s > 0, 1.0).fillna(1.0)
            adj3 = pd.to_numeric(b3["close_raw"], errors="coerce") * af3
            adj3 = adj3.dropna()
            if len(adj3) >= 60:
                cur_adj = float(adj3.iloc[0])
                pct_3y = float((adj3 <= cur_adj).mean() * 100.0)
                pct_3y_str = f"｜近3年复权股价历史分位 **{pct_3y:.0f}%**（{'低位区' if pct_3y <= 35 else ('中位区' if pct_3y <= 70 else '高位区')}）"

    kf_s = (
        f"扣非净利 {risk['koufei_profit_yi']:.2f}亿({risk['koufei_yoy_pct']:+.1f}%)"
        if risk.get("koufei_profit_yi") is not None and risk.get("koufei_yoy_pct") is not None
        else "扣非净利 N/A"
    )
    c2p_s = f"净现比 {risk['cash_to_profit_ratio']:.2f}" if risk.get("cash_to_profit_ratio") is not None else "净现比 N/A"
    gw_s = f"商誉/净资产 {risk['goodwill_equity_pct']:.1f}%" if risk.get("goodwill_equity_pct") is not None else "商誉 N/A"
    plg_s = f"股权质押 {risk['pledge_ratio_pct']:.1f}%({risk['pledge_date']})" if risk.get("pledge_ratio_pct") is not None else "质押 无显著记录"
    unl_list = risk.get("upcoming_unlocks") or []
    unl_s = (
        "；".join(
            f"{u['free_date']}解禁{u.get('ratio_scope', '占比')}{u['free_ratio_pct']:.2f}%"
            + (f"({u['market_cap_yi']:.1f}亿)" if u.get("market_cap_yi") else "")
            for u in unl_list[:2]
        )
        if unl_list
        else "未来90天无限售解禁"
    )
    hld_s = ""
    if risk.get("holder_num"):
        hr = f"{risk['holder_ratio_pct']:+.1f}%" if risk.get("holder_ratio_pct") is not None else "-"
        hf = f"·{risk['holder_focus']}" if risk.get("holder_focus") else ""
        hld_s = f"\n- 股东户数（截至 {risk['holder_end_date']}）：{risk['holder_num']:,} 户（环比 {hr}{hf}）"
    r4_s = ""
    if risk.get("rev_4q_all_positive") is True:
        r4_s = "｜✅近4季营收连续正增长"
    elif risk.get("rev_4q_all_positive") is False:
        r4_s = "｜⚠️近4季营收未全部正增长"

    lines.append(
        f"- 深度排雷四件套：{kf_s}｜{c2p_s}｜{gw_s}｜{plg_s}｜解禁：{unl_s}{r4_s}{pct_3y_str}{hld_s}"
    )
    lines.append(f"- 财务排雷结论：{'；'.join(flags) if flags else '✅ 通过扣非/现金流/商誉/质押/解禁全项排雷，暂未触发显著财务红线'}")
    quarters = data.get("quarters") or []
    if quarters:
        latest_q = str(quarters[0].get("report_date") or "")
        q_anchor = {
            "03-31": "一季报（下一关注期：中报）",
            "06-30": "中报（下一关注期：三季报）",
            "09-30": "三季报（下一关注期：年报，严禁误说“等三季报确认”）",
            "12-31": "年报（下一关注期：一季报）",
        }.get(latest_q[5:], latest_q)
        lines.append(f"- 近几期财报趋势（最新已披露：{latest_q[:4]}{q_anchor}）：")
        for q in quarters[:4]:
            r_yi = f"{q['rev_yi']:.2f}亿" if q.get("rev_yi") is not None else "-"
            ry = f"{q['rev_yoy']:+.1f}%" if q.get("rev_yoy") is not None else "-"
            np_yi = f"{q['net_profit_yi']:.2f}亿" if q.get("net_profit_yi") is not None else "-"
            py = f"{q['profit_yoy']:+.1f}%" if q.get("profit_yoy") is not None else "-"
            roe_s = f"{q['roe']:.2f}%" if q.get("roe") is not None else "-"
            lines.append(f"  - [{q['report_date']}] 营收 {r_yi}({ry})｜归母净利 {np_yi}({py})｜ROE {roe_s}")
    return "\n".join(lines)


def get_capital_flow_and_lhb_context(stock: str) -> str:
    """Tool: recent 5-day main capital flow + latest Dragon-Tiger List seat archetype analysis (with strict intraday freshness tags)."""
    c, nm, is_inv = _resolve_single_stock(stock)
    if is_inv or not c:
        return f"未查到有效 A 股标的 `{stock}`。"
    now_dt = datetime.now()
    today_ymd = now_dt.strftime("%Y-%m-%d")
    is_live = _is_trading_hours()
    session_status = "INTRADAY" if is_live else "CLOSED"
    lines = [
        f"【资金流向与龙虎榜席位画像：{c} {nm}】",
        f"【数据时效头】as_of={now_dt.strftime('%Y-%m-%d %H:%M:%S')}｜session_status={session_status}",
    ]

    flow = fetch_capital_flow(c, days=5)
    days = flow.get("days") or []
    if days:
        latest_flow_d = str(days[-1].get("date") or "")[:10]
        stale_note = "（⚠️网络瞬断降级缓存）" if flow.get("stale_fallback") else ""
        src_tag = str(flow.get("source") or "eastmoney")
        if src_tag == "sina_fallback":
            lines.append(
                "- 🚨【数据源降级警示：东财主力资金接口暂不可用，当前已自动降级为新浪财经 Level-1 分单口径】"
                "新浪口径在大跌/分歧日与东财、同花顺终端的 Level-2「主力净额」可能显著偏离甚至方向相反！"
                "**严禁单凭以下新浪数值下“主力吸筹/资金承接”结论，必须主动向用户说明已降级，并优先以折算量比+分时均线判断承接！**"
            )
        if is_live and latest_flow_d < today_ymd:
            lines.append(
                f"- ⚠️【仅收盘有效 / intraday_available=false{stale_note}】近 {len(days)} 个已收盘交易日（截至 {latest_flow_d}，不含今日盘中分单！）主力净流入合计：{flow['sum_main_yi']:+.2f} 亿（超大单合计 {flow['sum_super_yi']:+.2f} 亿）。"
                f"【盘中纪律：仅作趋势背景，严禁表述为“今日主力仍在流入”；判断今日盘中资金承接请以 get_stock_xray 折算量比+分时均线替代！】"
            )
        else:
            lines.append(
                f"- 近 {len(days)} 个交易日主力净流入合计（截至 {latest_flow_d}{stale_note}）：{flow['sum_main_yi']:+.2f} 亿（超大单合计 {flow['sum_super_yi']:+.2f} 亿）"
            )
        for d in days[-5:]:
            lines.append(
                f"  - {d['date']} 收{d['close']}({d['pct']:+.2f}%)｜主力净流入 {d['main_yi']:+.2f}亿(占比{d['main_ratio_pct']:+.1f}%)｜超大单 {d['super_yi']:+.2f}亿"
            )
    else:
        lines.append("- 资金流向：暂未拉取到近 5 日主力资金明细（盘中可用折算量比 + 分时均线/MA20 相对位置替代评估资金承接）。")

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
        lhb_tag = (
            "（⚠️仅盘后18:00+公布 / intraday_available=false，盘中无今日席位，仅作历史筹码参照）"
            if (is_live and latest_lhb_d < today_ymd)
            else "（盘后交易所公布）"
        )
        lines.append(f"- 最近龙虎榜 ({latest_lhb_d}){lhb_tag}｜席位定性：{lhb['seat_summary']}")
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
            f"- 龙虎榜：近 30 天未触发交易所龙虎榜（该股历史最近一次上榜为 {latest_lhb_d}，属陈年旧榜已自动忽略，并非数据未更新；请以近 5 日主力资金流或今日量价为准）。"
        )
    else:
        lines.append("- 龙虎榜：该股近期未触发交易所龙虎榜（当日龙虎榜仅收盘后 18:00+ 公布）。")
    return "\n".join(lines)


def compare_stocks_context(stocks: list[str]) -> str:
    """Tool: side-by-side comparison table across 2-5 stocks (live quote + short-term + fundamental + flow)."""
    resolved: list[tuple[str, str]] = []
    for raw in (stocks or [])[:5]:
        c, nm, inv = _resolve_single_stock(raw)
        if c and not inv and all(c != x[0] for x in resolved):
            resolved.append((c, nm))
    if len(resolved) < 1:
        return "未能识别出有效的对比标的，请提供 2-5 只股票代码或简称。"

    wh = DuckDBWarehouse()
    ops = OpsDB()
    now_dt = datetime.now()
    today_ymd = now_dt.strftime("%Y-%m-%d")
    is_live = _is_trading_hours()
    session_status = "INTRADAY" if is_live else "CLOSED"
    live_qmap: dict[str, dict[str, Any]] = {}
    if is_live:
        try:
            qdf = fetch_auction_batch([c for c, _ in resolved])
            if not qdf.empty and "code" in qdf.columns:
                live_qmap = qdf.set_index("code").to_dict("index")
        except Exception:
            pass

    lines = [
        "【多股核心维度横向对比（含估值/四件套排雷/120日CYQ筹码/资金流）】",
        f"【数据时效头】as_of={now_dt.strftime('%Y-%m-%d %H:%M:%S')}｜session_status={session_status}",
    ]
    from concurrent.futures import ThreadPoolExecutor

    def _fetch_compare_bundle(code_k: str) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
        return code_k, fetch_stock_fundamentals(code_k), fetch_stock_risk_profile(code_k), fetch_capital_flow(code_k, days=5)

    bundle_map: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=min(5, max(1, len(resolved)))) as ex:
        for ck, fd, rk, fl in ex.map(lambda x: _fetch_compare_bundle(x[0]), resolved):
            bundle_map[ck] = (fd, rk, fl)

    for c, nm in resolved:
        fund, risk, flow = bundle_map.get(c, ({}, {}, {}))
        val = fund.get("valuation") or {}
        name = val.get("name") or nm or c
        lq = live_qmap.get(c, {})
        px = float(lq["last_px"]) if lq.get("last_px") else val.get("price")
        live_pct_s = ""
        if is_live and lq.get("last_px") and lq.get("pre_close") and float(lq["pre_close"]) > 0:
            lpct = (float(lq["last_px"]) / float(lq["pre_close"]) - 1.0) * 100.0
            live_pct_s = f"(今日实时{lpct:+.2f}%)"
        fmc = val.get("float_mktcap_yi")
        pe = val.get("pe_dyn")
        pb = val.get("pb")
        pyoy = val.get("profit_yoy_pct")

        streak_s = "-"
        reg_s = "-"
        gain60_s = "-"
        cyq_s = ""
        last_td = ""
        if wh.has_table("daily_bars") and wh.has_table("index_bars"):
            bars = wh.query("SELECT * FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 125", [c])
            if not bars.empty:
                bars = bars.sort_values("trade_date").reset_index(drop=True)
                chip = compute_chip_distribution(bars, current_price=px if (px and px > 0) else None)
                if chip:
                    ov = f"/套牢峰{chip['overhead_peak_px']:.2f}" if chip.get("overhead_peak_px") else ""
                    cyq_s = f"｜CYQ获利盘{chip['profit_ratio_pct']:.0f}%/均本{chip['avg_cost']:.2f}{ov}"
                rp_bars = bars.tail(65).reset_index(drop=True)
                idx_df = wh.query("SELECT trade_date, index_key, close FROM index_bars WHERE trade_date >= ?", [rp_bars["trade_date"].iloc[0]])
                idx_maps = {k: g.set_index("trade_date")["close"] for k, g in idx_df.groupby("index_key")}
                rp = compute_reg_pressure_series(rp_bars, idx_maps)
                last = rp.iloc[-1]
                last_td = str(last["trade_date"])
                streak_s = f"{int(last['streak_days'])}板(截至{last_td}收盘)"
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
            sig_s = f"作战卡({sr['trade_date']})潜龙分{sr['capital_score']}｜角色{sr['role']}｜负面否决={sr['neg_flag']}"

        flow_days = flow.get("days") or []
        kf_s = f"扣非{risk['koufei_profit_yi']:.1f}亿({risk['koufei_yoy_pct']:+.0f}%)" if (risk.get("koufei_profit_yi") is not None and risk.get("koufei_yoy_pct") is not None) else "扣非N/A"
        c2p_s = f"净现比{risk['cash_to_profit_ratio']:.2f}" if risk.get("cash_to_profit_ratio") is not None else "净现比N/A"
        gw_s = f"商誉{risk['goodwill_equity_pct']:.1f}%" if risk.get("goodwill_equity_pct") is not None else "商誉N/A"
        plg_s = f"质押{risk['pledge_ratio_pct']:.1f}%" if risk.get("pledge_ratio_pct") is not None else "质押0/无"
        r4_s = "4季连增" if risk.get("rev_4q_all_positive") is True else ("非4季连增" if risk.get("rev_4q_all_positive") is False else "")
        rf_s = ("；".join(risk.get("risk_flags") or [])) or "无显著红线"
        risk_line = f"  排雷四件套：{kf_s}｜{c2p_s}｜{gw_s}｜{plg_s}｜{r4_s}｜结论：{rf_s}{cyq_s}"
        flow_td = str(flow_days[-1]["date"])[:10] if flow_days else "暂无"
        flow_lbl = (
            f"近5日主力(截至{flow_td}收盘·非今日实时) {flow['sum_main_yi']:+.2f}亿"
            if (is_live and flow_days and flow_td < today_ymd)
            else f"近5日主力(截至{flow_td}) {flow['sum_main_yi']:+.2f}亿"
        )

        px_s = f"{px:.2f}" if isinstance(px, (int, float)) else "-"
        lines.append(
            f"- **{c} {name}**：价 {px_s}元{live_pct_s}｜流通 {f'{fmc:.1f}亿' if fmc else '-'}｜PE {f'{pe:.1f}' if pe else '-'}｜PB {f'{pb:.2f}' if pb else '-'}｜净利同比 {f'{pyoy:+.1f}%' if pyoy is not None else '-'}\n"
            f"  短线筹码：连板 {streak_s}｜近60日 {gain60_s}｜异动 {reg_s}｜PIT {inst_s}｜{flow_lbl}｜{sig_s}\n"
            f"{risk_line}"
        )
    return "\n".join(lines)


def get_sector_rotation_and_leaders_context(theme_keyword: str = "") -> str:
    """Tool: dual-mode sector & limit-up analysis.
    - INTRADAY: computes REAL-TIME Shenwan industry limit-up counts + real-time THS concept theme limit-ups (primary evidence),
      while clearly fencing off the past 5 closed days as T-1 historical reference (intraday_available=false).
    - CLOSED: analyzes last 5 closed trading days of limit-up theme rotation, persistence & leader ladders.
    """
    wh = DuckDBWarehouse()
    now_dt = datetime.now()
    today_ymd = now_dt.strftime("%Y-%m-%d")
    is_live, session_status, phase_cn, is_early_open = _get_live_session_meta(now_dt)
    kw = (theme_keyword or "").strip()

    lines = [
        "【主线板块轮动与涨停梯队透视（双口径：申万行业 / 概念题材）】",
        f"【数据时效头】as_of={now_dt.strftime('%Y-%m-%d %H:%M:%S')}｜session_status={session_status}｜phase={phase_cn}｜intraday_realtime={'true' if is_live else 'false'}",
    ]

    # --- SECTION 1: INTRADAY REAL-TIME SECTOR & THEME LIMIT-UP COUNTS (PRIMARY EVIDENCE) ---
    if is_live:
        try:
            snap, snap_as_of, _, is_deg = _get_live_market_snapshot_bundle()
            stats = _compute_snapshot_breadth_and_industries(snap)
            deg_s = "（⚠️网络降级复用今日稍早快照）" if is_deg else ""
            early_s = " ⚠️【早盘09:25-09:40提示：刚开盘涨停尚未充分展开，禁据此武断判定“板块梯队断裂”】" if is_early_open else ""
            lines.append(
                f"\n【🔥 {phase_cn}板块涨停热度 ({snap_as_of} · 当日主证据{deg_s})】"
                f"全市场非ST实时涨停 {stats['lu_all']} 家（主板 {stats['lu_main_non_st']} 家）｜跌停 {stats['ld_all']} 家{early_s}"
            )
            ind_hot = stats["ind_lu_df"][stats["ind_lu_df"]["lu_all_cnt"] >= 1].head(8)
            if not ind_hot.empty:
                lines.append("- **申万行业实时涨停榜（口径：申万行业 · 主板/全市场非ST）**：")
                for _, r in ind_hot.iterrows():
                    ldr = "、".join(r["leaders"][:3]) if r["leaders"] else "-"
                    lines.append(
                        f"  - {r['industry']}：主板实时涨停 **{int(r['lu_main_cnt'])}** 家 / 全市场 {int(r['lu_all_cnt'])} 家｜行业均涨 {float(r['avg_pct']):+.2f}%｜前排：{ldr}"
                    )
            else:
                lines.append("- 申万行业实时涨停榜：当前全市场暂无非ST涨停股。")

            if kw:
                ind_df = stats["ind_lu_df"]
                ind_hit = ind_df[ind_df["industry"].astype(str).str.contains(re.escape(kw), case=False, na=False)]
                if not ind_hit.empty:
                    lines.append(f"- **关键词 `{kw}` 今日盘中实时匹配（口径：申万行业 · {snap_as_of}）**：")
                    for _, r in ind_hit.iterrows():
                        ldr = "、".join(r["leaders"][:5]) if r["leaders"] else "无"
                        lines.append(
                            f"  - {r['industry']}：今日盘中主板实时涨停 **{int(r['lu_main_cnt'])}** 家 / 全市场 {int(r['lu_all_cnt'])} 家｜均涨 {float(r['avg_pct']):+.2f}%｜涨停股：{ldr}"
                        )
                else:
                    lines.append(f"- 关键词 `{kw}` 在今日盘中申万行业列表中未直接命中。")
        except Exception as exc:
            lines.append(f"\n【今日盘中实时申万行业涨停】拉取失败({exc})")

        # Live THS concept theme limit-up pool (separate scope from Shenwan industry!)
        live_ths, ths_as_of = _get_live_ths_intraday_pool(today_ymd)
        if not live_ths.empty:
            cl_live, sm_live = cluster_daily_themes(live_ths)
            if not sm_live.empty:
                lines.append(f"- **同花顺概念题材实时涨停梯队（口径：概念题材 · {ths_as_of} 实时抓取，共 {len(live_ths)} 家）**：")
                for _, r in sm_live.head(6).iterrows():
                    th = str(r["theme"])
                    sub = cl_live[cl_live["main_theme"] == th].sort_values(["boards", "order_amount"], ascending=[False, False])
                    leaders = "、".join(
                        f"{x['code']}{x['name']}({str(x.get('high_days') or '').strip() or str(int(x['boards'])) + '板'})"
                        for _, x in sub.head(3).iterrows()
                    )
                    lines.append(f"  - {th}：实时 {int(r['theme_cnt'])} 家｜梯队 {r['ladder']}｜前排：{leaders}")
            if kw and not cl_live.empty:
                hit_live = cl_live[
                    cl_live["main_theme"].astype(str).str.contains(re.escape(kw), case=False, na=False)
                    | cl_live["raw_reason"].astype(str).str.contains(re.escape(kw), case=False, na=False)
                ].sort_values(["boards", "order_amount"], ascending=[False, False])
                if not hit_live.empty:
                    lines.append(f"- **关键词 `{kw}` 今日盘中实时匹配（口径：概念题材 · {ths_as_of}，共 {len(hit_live)} 家）**：")
                    for _, x in hit_live.head(8).iterrows():
                        lines.append(
                            f"  - {x['code']} {x['name']}：{int(x['boards'])}板｜首封 {x['first_time']}｜开板 {x['open_num']}次｜原因：{str(x['raw_reason'])[:50]}"
                        )
                else:
                    lines.append(f"- 关键词 `{kw}` 今日盘中同花顺概念涨停池实时命中 **0 家**。")
        else:
            lines.append("- 同花顺概念题材实时涨停池暂未返回数据，盘中请以上方【申万行业实时涨停榜】为主证据。")

    # --- SECTION 2: CLOSED HISTORICAL 5-DAY ROTATION (T-1 BENCHMARK DURING INTRADAY!) ---
    if not wh.has_table("limit_up_pool"):
        lines.append("\n本地已收盘涨停池表尚未就绪。")
        return "\n".join(lines)

    dates_df = wh.query("SELECT DISTINCT trade_date FROM limit_up_pool ORDER BY trade_date DESC LIMIT 5")
    if dates_df.empty:
        lines.append("\n暂无近期已收盘涨停池数据。")
        return "\n".join(lines)
    recent_dates = sorted(dates_df["trade_date"].tolist())
    latest_d = str(recent_dates[-1])

    theme_days: dict[str, list[tuple[str, int, str]]] = {}
    latest_clustered = pd.DataFrame()
    latest_summary = pd.DataFrame()

    for d in recent_dates:
        pool = wh.query("SELECT * FROM limit_up_pool WHERE trade_date = ?", [d])
        if pool.empty:
            continue
        cl, sm = cluster_daily_themes(pool)
        if str(d) == latest_d:
            latest_clustered = cl
            latest_summary = sm
        for _, r in sm.head(8).iterrows():
            th = str(r["theme"])
            theme_days.setdefault(th, []).append((str(d), int(r["theme_cnt"]), str(r["ladder"])))

    if is_live and latest_d < today_ymd:
        lines.append(
            f"\n【⚠️ 仅收盘有效 · 近 5 个已收盘交易日主线轮动参照（截至 {latest_d} · intraday_available=false，仅作T-1背景，严禁当作今日盘中实时家数！）】"
        )
    else:
        lines.append(f"\n【已收盘近 5 个交易日主线板块轮动（最新已收盘交易日：{latest_d} · 口径：同花顺概念题材）】")

    if not latest_summary.empty:
        lines.append(f"- 已收盘交易日 ({latest_d}) 最强概念主线梯队：")
        for _, r in latest_summary.head(8).iterrows():
            th = str(r["theme"])
            persist = len(theme_days.get(th, []))
            sub = latest_clustered[latest_clustered["main_theme"] == th].sort_values(
                ["boards", "order_amount"], ascending=[False, False]
            )
            leaders = "、".join(
                f"{x['code']}{x['name']}({str(x.get('high_days') or '').strip() or str(int(x['boards'])) + '板'})"
                for _, x in sub.head(4).iterrows()
            )
            lines.append(
                f"  - **{th}**：({latest_d}收盘) {int(r['theme_cnt'])}家涨停｜梯队 {r['ladder']}｜近5日上榜 {persist} 天｜核心前排：{leaders}"
            )

    if kw and not latest_clustered.empty:
        hit = latest_clustered[
            latest_clustered["main_theme"].astype(str).str.contains(re.escape(kw), case=False, na=False)
            | latest_clustered["raw_reason"].astype(str).str.contains(re.escape(kw), case=False, na=False)
        ].sort_values(["boards", "order_amount"], ascending=[False, False])
        if not hit.empty:
            lines.append(f"- 关键词 `{kw}` 在已收盘日 ({latest_d}) 概念涨停池关联股（共 {len(hit)} 家 · 仅作历史对照）：")
            for _, x in hit.head(8).iterrows():
                lines.append(
                    f"  - {x['code']} {x['name']}：({latest_d}收盘){int(x['boards'])}板｜首封 {x['first_time']}｜开板 {x['open_num']}次｜原因：{str(x['raw_reason'])[:60]}"
                )
        else:
            lines.append(f"- 已收盘交易日 ({latest_d}) 概念涨停池中未直接命中关键词 `{kw}`。")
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
    ann_limit = max(12, min(25, int(limit or 12)))
    kw_tokens = [tok.strip() for tok in re.split(r"[\s:：,，;；]+", kw) if tok.strip()]
    resolved_code, _, is_inv_code = _resolve_single_stock(kw_tokens[0] if kw_tokens else kw)
    if is_inv_code:
        resolved_code = ""
    ann_matched = False
    if wh.has_table("announcements"):
        try:
            where_clauses: list[str] = []
            sql_params: list[Any] = []
            if len(kw_tokens) > 1:
                tok_conds = []
                for tok in kw_tokens[:4]:
                    tok_conds.append("title LIKE ?")
                    sql_params.append(f"%{tok}%")
                where_clauses.append("(" + " AND ".join(tok_conds) + ")")
            else:
                where_clauses.append("title LIKE ?")
                sql_params.append(f"%{kw}%")
            if resolved_code:
                if len(kw_tokens) > 1:
                    # Stock code + remaining topic keywords
                    sub_toks = [t for t in kw_tokens[1:4] if t]
                    if sub_toks:
                        sub_sql = " AND ".join(["title LIKE ?"] * len(sub_toks))
                        where_clauses.append(f"(code = ? AND {sub_sql})")
                        sql_params.append(resolved_code)
                        sql_params.extend([f"%{t}%" for t in sub_toks])
                else:
                    where_clauses.append("code = ?")
                    sql_params.append(resolved_code)
            sql = (
                f"SELECT publish_ts, code, title, catalyst_type, is_neg_veto FROM announcements "
                f"WHERE {' OR '.join(where_clauses)} ORDER BY publish_ts DESC LIMIT {ann_limit}"
            )
            ann = wh.query(sql, sql_params)
            if not ann.empty:
                ann_matched = True
                out.append(f"• 本地公告库命中（{len(ann)} 条）：")
                for _, r in ann.iterrows():
                    flag = "🚨负面" if int(r["is_neg_veto"]) else str(r["catalyst_type"])
                    pts = str(r["publish_ts"] or "")
                    ts_disp = pts[:16] if (len(pts) >= 16 and not pts.endswith("00:00:00") and pts[11:16] != "00:00") else pts[:10]
                    out.append(f"  - [{ts_disp}] {r['code']} ({flag}) {r['title']}")
        except Exception as exc:
            log.warning("Local announcement search failed: %s", exc)
    # Live Eastmoney announcement fallback when local warehouse missed a stock-specific query
    if not ann_matched and resolved_code:
        try:
            live_ann = fetch_stock_announcements(resolved_code, page_size=25)
            if not live_ann.empty:
                sub_toks = [t for t in kw_tokens[1:] if t] if len(kw_tokens) > 1 else []
                if sub_toks:
                    mask = live_ann["title"].astype(str).apply(lambda s: all(t in s for t in sub_toks))
                    live_ann = live_ann[mask]
                if not live_ann.empty:
                    out.append(f"• 实时东财公告命中（{len(live_ann.head(ann_limit))} 条）：")
                    for _, r in live_ann.head(ann_limit).iterrows():
                        flag = "🚨负面" if int(r["is_neg_veto"]) else str(r["catalyst_type"])
                        pts = str(r["publish_ts"] or "")
                        ts_disp = pts[:16] if (len(pts) >= 16 and not pts.endswith("00:00:00") and pts[11:16] != "00:00") else pts[:10]
                        out.append(f"  - [{ts_disp}] {r['code']} ({flag}) {r['title']}")
        except Exception as exc:
            log.warning("Live announcement search fallback failed for %s: %s", resolved_code, exc)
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
    total_capital_yuan: float = 0.0,
    available_cash_yuan: float | None = None,
) -> str:
    """Tool: read/write live or simulated positions, real-time intraday price alerts, account capital, 60-trade stats, and watchlists."""
    ops = OpsDB()
    act = (action or "list_positions").strip().lower()
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    today = datetime.now().strftime("%Y-%m-%d")

    if act == "set_account_capital":
        tot = float(total_capital_yuan or 0.0)
        has_cash_in = available_cash_yuan is not None and float(available_cash_yuan) >= 0.0
        cash_in = float(available_cash_yuan) if has_cash_in else -1.0
        if tot <= 0 and price and float(price) >= 1000.0:
            tot = float(price)
        old_tot = get_account_total_yuan(ops)
        open_df = ops.query_df(
            "SELECT pos_id, code, account_type, track, shares, entry_price, pos_pct FROM positions WHERE status = 'OPEN'"
        )
        if tot <= 0 and has_cash_in:
            # Reconstruct total equity on the EXACT same cost basis as compute_account_cash_summary
            # so avail_cash_yuan == cash_in with zero unrealized-PnL drift (also supports cash_in == 0 for 满仓!).
            hold_cost = 0.0
            if not open_df.empty:
                for _, r in open_df.iterrows():
                    if str(r.get("account_type") or r.get("track") or "") == "SIM_SHORT":
                        continue
                    sh_i = int(r.get("shares") or 0)
                    ep_i = float(r.get("entry_price") or 0.0)
                    if sh_i > 0 and ep_i > 0:
                        hold_cost += sh_i * ep_i
                    else:
                        hold_cost += old_tot * float(r.get("pos_pct") or 0.0)
            tot = round(cash_in + hold_cost, 2)
        if tot < 1000.0:
            return "账户总资产更新失败：请提供有效的 total_capital_yuan（≥1000元）或 available_cash_yuan（≥0元）。"
        ops.set_setting("account_total_yuan", f"{tot:.2f}")
        updated_pos = 0
        if not open_df.empty:
            for _, r in open_df.iterrows():
                if str(r.get("account_type") or r.get("track") or "") == "SIM_SHORT":
                    continue
                sh_i = int(r.get("shares") or 0)
                ep_i = float(r.get("entry_price") or 0.0)
                if sh_i > 0 and ep_i > 0:
                    new_p = round((sh_i * ep_i) / tot, 4)
                    ops.execute(
                        "UPDATE positions SET pos_pct = ?, updated_at = ? WHERE pos_id = ?",
                        (new_p, now_s, int(r["pos_id"])),
                    )
                    updated_pos += 1
        ci_new = compute_account_cash_summary(ops)
        # Keep L2 USER_PREF memory consistent: archive stale non-seed asset memories whenever total capital changed materially
        try:
            if abs(tot - old_tot) >= 50.0:
                stale_m = ops.query_df(
                    "SELECT id, content FROM bot_memory_items WHERE category = 'USER_PREF' AND status = 'active' "
                    "AND COALESCE(source, '') != 'seed'"
                )
                asset_kw_re = re.compile(r"总资产|可用现金|可用资金|账户本金|账户资金")
                if not stale_m.empty:
                    for _, mr in stale_m.iterrows():
                        cnt_txt = str(mr.get("content") or "")
                        if asset_kw_re.search(cnt_txt) and re.search(r"\d", cnt_txt):
                            ops.execute(
                                "UPDATE bot_memory_items SET status = 'archived', updated_at = ? WHERE id = ?",
                                (now_s, int(mr["id"])),
                            )
        except Exception:
            pass
        return (
            f"✅ 已将账户参考总资产由 `{old_tot:.0f}` 元持久化更新为 **`{tot:.0f}` 元**（已同步重算 `{updated_pos}` 只实盘持仓仓位占比）。\n"
            f"- 最新统一口径：长线底仓已用 `{ci_new['long_yuan']:.0f}` 元（`{ci_new['long_pct']*100:.1f}%`）｜"
            f"实盘短线已用 `{ci_new['short_yuan']:.0f}` 元（`{ci_new['short_pct']*100:.1f}%`）｜"
            f"估算可用现金 `{ci_new['avail_cash_yuan']:.0f}` 元（`{ci_new['cash_pct']*100:.1f}%`）｜"
            f"当前情绪 `{ci_new['regime_state']}` 短线总上限 `{ci_new['regime_short_cap_yuan']:.0f}` 元（剩余可新开 `{ci_new['remaining_short_budget_yuan']:.0f}` 元）。"
        )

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

    if act == "update_price_alert":
        aid = int(alert_id)
        if aid <= 0:
            return "修改提醒失败：请提供有效的 alert_id 编号。"
        existing = ops.query_df("SELECT * FROM price_alerts WHERE alert_id = ? LIMIT 1", (aid,))
        if existing.empty:
            return f"修改提醒失败：未找到编号为 `#{aid}` 的价格提醒。"
        er = existing.iloc[0]
        new_px = float(trigger_px or price or 0.0)
        if new_px <= 0:
            new_px = float(er["trigger_px"])
        raw_dir = str(direction or "").strip().upper()
        if raw_dir in ("GTE", ">=", "UP", "ABOVE"):
            new_dir = "GTE"
        elif raw_dir in ("LTE", "<=", "DOWN", "BELOW"):
            new_dir = "LTE"
        else:
            new_dir = str(er["direction"]).upper()
        raw_type = str(alert_type or "").strip().upper()
        new_type = raw_type if raw_type else str(er["alert_type"]).upper()
        new_note = note.strip() if (note and note.strip()) else str(er.get("action_text") or "")
        ops.execute(
            "UPDATE price_alerts SET trigger_px = ?, direction = ?, alert_type = ?, action_text = ?, status = 'ACTIVE' WHERE alert_id = ?",
            (new_px, new_dir, new_type, new_note, aid),
        )
        sym = "≥" if new_dir == "GTE" else "≤"
        return f"✅ 已原子更新价格提醒 `#{aid}`：`{er['code']} {er['name']}` **{sym} `{new_px:.2f}` 元**（{new_type}｜{new_note}）。"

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
        # Sanity check: prevent mistaking 1-lot cost (e.g. 4560 or 6870 yuan) for per-share price!
        try:
            wh_chk = DuckDBWarehouse()
            if wh_chk.has_table("daily_bars"):
                ref_df = wh_chk.query(
                    "SELECT close_raw FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 1",
                    [c],
                )
                if not ref_df.empty:
                    ref_px = float(ref_df["close_raw"].iloc[0] or 0.0)
                    if ref_px > 0 and (px > ref_px * 3.0 or px < ref_px * 0.2):
                        return (
                            f"❌ 价格提醒拦截：`{c} {nm}` 触发价 `{px:.2f}` 元与最新收盘价 `{ref_px:.2f}` 元偏离过大（>3倍或<0.2倍），"
                            f"疑似误将【一手金额】当成了【每股价格】！请核对每股单价后重新调用。"
                        )
        except Exception:
            pass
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

    def _cleanup_closed_position_side_effects(code_k: str) -> list[str]:
        """Auto-archive stale STOCK_THESIS memories & delete orphan holding price alerts once a code has 0 OPEN positions."""
        notes: list[str] = []
        rem_open = ops.query_df("SELECT 1 FROM positions WHERE code = ? AND status = 'OPEN' LIMIT 1", (code_k,))
        if not rem_open.empty:
            return notes
        try:
            m_df = ops.query_df(
                "SELECT id FROM bot_memory_items WHERE entity_code = ? AND category = 'STOCK_THESIS' AND status = 'active'",
                (code_k,),
            )
            if not m_df.empty:
                ops.execute(
                    "UPDATE bot_memory_items SET status = 'archived', updated_at = ? WHERE entity_code = ? AND category = 'STOCK_THESIS' AND status = 'active'",
                    (now_s, code_k),
                )
                notes.append(f"已自动归档旧持仓记忆 {len(m_df)} 条（防止后续对话误引已平仓旧规则）")
        except Exception as exc:
            log.warning("Auto-archive closed memory failed for %s: %s", code_k, exc)
        try:
            al_df = ops.query_df(
                "SELECT alert_id, alert_type, action_text FROM price_alerts WHERE code = ? AND status = 'ACTIVE'",
                (code_k,),
            )
            if not al_df.empty:
                del_ids = [
                    int(r["alert_id"])
                    for _, r in al_df.iterrows()
                    if not (str(r.get("alert_type") or "").upper() == "BREAKOUT" and "轨四" in str(r.get("action_text") or ""))
                ]
                for aid_k in del_ids:
                    ops.delete_price_alert(aid_k)
                if del_ids:
                    notes.append(f"已自动清理该股旧持仓提醒 {len(del_ids)} 条({','.join('#'+str(i) for i in del_ids)})")
        except Exception as exc:
            log.warning("Auto-cleanup closed alerts failed for %s: %s", code_k, exc)
        return notes

    def _sync_realized_pnl_to_capital(acc_type: str, tr_name: str, sell_shares: int, entry_px_v: float, exit_px_v: float) -> float:
        """Adjust persistent account_total_yuan by realized PnL on live-account sells so total equity & cash stay accurate."""
        if str(acc_type or tr_name or "") == "SIM_SHORT":
            return 0.0
        if sell_shares <= 0 or entry_px_v <= 0 or exit_px_v <= 0:
            return 0.0
        realized = round((float(exit_px_v) - float(entry_px_v)) * int(sell_shares), 2)
        if abs(realized) < 0.5:
            return realized
        try:
            old_tot = get_account_total_yuan(ops)
            new_tot = round(old_tot + realized, 2)
            if new_tot >= 1000.0:
                ops.set_setting("account_total_yuan", f"{new_tot:.2f}")
        except Exception as exc:
            log.warning("Failed to sync realized PnL to account_total_yuan: %s", exc)
        return realized

    def _format_cash_snapshot_line() -> str:
        """Return authoritative post-trade cash & short-budget line so LLM never hand-computes set_account_capital."""
        try:
            ci = compute_account_cash_summary(ops)
            return (
                f"\n- 💰 **最新统一资金快照（系统已自动重算，严禁自行手算再次调用 `set_account_capital`）**："
                f"参考总资产 `{ci['total_yuan']:.0f}` 元｜长线已用 `{ci['long_yuan']:.0f}` 元｜"
                f"实盘短线已用 `{ci['short_yuan']:.0f}` 元（`{ci['short_pct']*100:.1f}%`）｜"
                f"估算可用现金 **`{ci['avail_cash_yuan']:.0f}` 元**（`{ci['cash_pct']*100:.1f}%`）｜"
                f"情绪 `{ci['regime_state']}` 短线剩余可新开 `{ci['remaining_short_budget_yuan']:.0f}` 元。"
            )
        except Exception:
            return ""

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
            _sync_realized_pnl_to_capital(
                str(row.get("account_type") or ""), str(row.get("track") or ""), cur_sh if cur_sh > 0 else sell_sh, entry_px, float(price)
            )
            c_notes = _cleanup_closed_position_side_effects(c)
            c_str = ("｜" + "；".join(c_notes)) if c_notes else ""
            lock_now, lock_reason = evaluate_and_update_daily_lock(ops=ops, today=today)
            lock_banner = (
                f"\n- 🔒 **当日亏损封盘锁已触发（今日只卖不买）**：{lock_reason}。今日系统已硬屏蔽一切新开仓/选股买入，明日自动解锁。"
                if lock_now
                else ""
            )
            return f"✅ 已全部平仓：`{c} {nm}` {sell_sh}股 @ `{price:.2f}`（成本 `{entry_px:.2f}`｜盈亏 **`{pnl_pct:+.2f}%`**）{c_str}。{_format_cash_snapshot_line()}{lock_banner}"
        rem_sh = cur_sh - sell_sh
        _sync_realized_pnl_to_capital(
            str(row.get("account_type") or ""), str(row.get("track") or ""), sell_sh, entry_px, float(price)
        )
        total_yuan = get_account_total_yuan(ops)
        old_pct = float(row.get("pos_pct") or 0.10)
        new_pct = round((rem_sh * entry_px) / total_yuan, 4) if (total_yuan > 0 and entry_px > 0) else round(old_pct * (rem_sh / cur_sh), 4)
        diluted_cost = round((entry_px * cur_sh - float(price) * sell_sh) / rem_sh, 3) if rem_sh > 0 else entry_px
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
        old_rnote = str(row.get("review_note") or "").strip()
        old_rnote = re.sub(r"^(?:【[^】]*已减仓[^】]*当前剩余\d+股】\s*)+", "", old_rnote).strip()
        reduce_stamp = f"【{today} 已减仓{sell_sh}股@{price:.2f}，当前剩余{rem_sh}股】"
        updated_rnote = f"{reduce_stamp} {old_rnote}".strip()[:600]
        ops.execute(
            "UPDATE positions SET shares = ?, pos_pct = ?, review_note = ?, updated_at = ? WHERE pos_id = ?",
            (rem_sh, new_pct, updated_rnote, now_s, pid),
        )
        # Auto-sync share count text on remaining ACTIVE price_alerts for this stock so old alerts never quote stale share counts!
        synced_alerts: list[str] = []
        active_alerts_list: list[str] = []
        try:
            al_df = ops.query_df(
                "SELECT alert_id, trigger_px, direction, alert_type, action_text FROM price_alerts WHERE code = ? AND status = 'ACTIVE' ORDER BY alert_id ASC",
                (c,),
            )
            if not al_df.empty:
                # Match standalone '500股'/'1500股'/'1,500股' without corrupting larger numbers like '1500股' when cur_sh=500
                old_sh_re = re.compile(rf"(?:全部|剩余|合计)?\s*(?<![\d,])(?:{cur_sh}|{cur_sh:,})\s*股")
                for _, alr in al_df.iterrows():
                    aid_i = int(alr["alert_id"])
                    atxt = str(alr.get("action_text") or "")
                    sym = "≥" if str(alr.get("direction") or "").upper() == "GTE" else "≤"
                    if old_sh_re.search(atxt):
                        new_atxt = old_sh_re.sub(f"剩余{rem_sh}股", atxt)
                        ops.execute(
                            "UPDATE price_alerts SET action_text = ? WHERE alert_id = ?",
                            (new_atxt, aid_i),
                        )
                        synced_alerts.append(f"#{aid_i}({sym}{float(alr['trigger_px']):.2f})")
                        atxt = new_atxt
                    active_alerts_list.append(f"#{aid_i} {sym}{float(alr['trigger_px']):.2f}({alr['alert_type']}): {atxt[:40]}")
        except Exception as exc:
            log.warning("Auto-sync alerts on reduce_position failed for %s: %s", c, exc)
        al_sync_note = f"\n- 🔄 已自动同步旧提醒股数为剩余 `{rem_sh}` 股：{', '.join(synced_alerts)}" if synced_alerts else ""
        al_list_note = (
            f"\n- 🔔 该股当前仍在生效的提醒（请核对是否需调整价位）：{' ｜ '.join(active_alerts_list)}"
            if active_alerts_list
            else ""
        )
        lock_now_p, lock_reason_p = evaluate_and_update_daily_lock(ops=ops, today=today)
        lock_banner_p = (
            f"\n- 🔒 **当日亏损封盘锁已触发（今日只卖不买）**：{lock_reason_p}。今日系统已硬屏蔽一切新开仓/选股买入，明日自动解锁。"
            if lock_now_p
            else ""
        )
        return (
            f"✅ 已记录部分减仓：`{c} {nm}` 卖出 **`{sell_sh}` 股** @ `{price:.2f}`（原成本 `{entry_px:.2f}`｜该笔盈亏 **`{pnl_pct:+.2f}%`**）。\n"
            f"- 剩余持仓：`{rem_sh}` 股（估算仓位 `{new_pct*100:.1f}%`）｜**双口径成本参考**：原买入价 `{entry_px:.2f}` 元 / 理论摊薄成本(含已实现盈亏) **`{diluted_cost:.3f}` 元**（若券商显示摊薄成本有差异，可用 `update_position` 同步券商口径，修改旧提醒请用 `update_price_alert` 原子更新）。"
            f"{al_sync_note}{al_list_note}{_format_cash_snapshot_line()}{lock_banner_p}"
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
            "LONG_CORE"
            if tr == "LONG_CORE"
            else (
                "LIVE_SHORT"
                if tr in ("TRACK1_RELAY", "SHORT_SWING", "TRACK3_REVERSAL", "TRACK4_SECOND_WAVE", "TRACK5_QUIET_TREND", "TRACK2_CAPACITY")
                else "SIM_SHORT"
            )
        )
        total_yuan = get_account_total_yuan(ops)
        if pos_pct and float(pos_pct) > 0:
            raw_pct = float(pos_pct)
            norm_pct = raw_pct / 100.0 if raw_pct > 1.0 else raw_pct
        elif int(shares) > 0 and total_yuan > 0:
            norm_pct = round((int(shares) * float(price)) / total_yuan, 4)
        else:
            norm_pct = 0.10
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
        # Gate #3: Auto-create default hard stop-loss price_alert for newly opened live positions if none exists
        auto_sl_note = ""
        if acc != "SIM_SHORT":
            try:
                existing_sl = ops.query_df(
                    "SELECT alert_id, trigger_px FROM price_alerts WHERE code = ? AND status = 'ACTIVE' AND direction = 'LTE' AND alert_type = 'STOP_LOSS' LIMIT 1",
                    (c,),
                )
                if existing_sl.empty:
                    sl_pct = get_default_stop_loss_pct(tr)
                    sl_px = round(float(price) * (1.0 + sl_pct / 100.0), 2)
                    if sl_px > 0:
                        sl_aid = ops.add_price_alert(
                            code=c,
                            trigger_px=sl_px,
                            direction="LTE",
                            alert_type="STOP_LOSS",
                            action_text=f"默认硬止损({sl_pct:.0f}%·{tr})：跌破果断离场，严禁下跌补仓",
                            name=nm,
                        )
                        auto_sl_note = f"\n- 🛡️ **买前止损已自动落锁**：已自动开通硬止损提醒 `#{sl_aid}`（≤ **`{sl_px:.2f}` 元** / `{sl_pct:.0f}%`，可用 `update_price_alert` 按实际支撑位微调）。"
            except Exception as exc:
                log.warning("Auto stop-loss alert creation skipped for %s: %s", c, exc)
        note_str = f"｜备注：{norm_note}" if norm_note else ""
        return f"✅ 已记录开仓：`{c} {nm}`｜账户 `{acc}`｜轨道 `{tr}`｜情绪 `{cur_reg}`｜成本 `{price:.2f}` 元｜股数 `{int(shares)}`｜仓位 `{norm_pct*100:.0f}%`｜⚠️T+1今日不可卖{note_str}。{auto_sl_note}{_format_cash_snapshot_line()}"

    if act == "update_position":
        open_pos = ops.query_df(
            "SELECT * FROM positions WHERE code = ? AND status = 'OPEN' ORDER BY pos_id DESC LIMIT 1",
            (c,),
        )
        if open_pos.empty:
            return f"修改失败：未找到 `{c} {nm}` 的 OPEN 持仓记录。"
        row = open_pos.iloc[0]
        pid = int(row["pos_id"])
        old_tr = str(row["track"])
        old_acc = str(row.get("account_type") or "SIM_SHORT")
        old_px = float(row["entry_price"])
        old_sh = int(row.get("shares") or 0)
        entry_dt = str(row.get("entry_date") or "")[:10]
        tr_in = (track or "").strip()
        acc_in = (account_type or "").strip()
        new_tr = tr_in if tr_in else old_tr
        if acc_in:
            new_acc = acc_in
        elif tr_in:
            if new_tr == "LONG_CORE":
                new_acc = "LONG_CORE"
            elif new_tr in ("TRACK1_RELAY", "SHORT_SWING", "TRACK3_REVERSAL", "TRACK4_SECOND_WAVE", "TRACK5_QUIET_TREND", "TRACK2_CAPACITY"):
                new_acc = "LIVE_SHORT"
            else:
                new_acc = "SIM_SHORT"
        else:
            new_acc = old_acc
        new_px = float(price) if price and float(price) > 0 else float(row["entry_price"])
        new_sh = int(shares) if shares and int(shares) > 0 else int(row.get("shares") or 0)
        raw_pct = float(pos_pct) if pos_pct and float(pos_pct) > 0 else 0.0
        total_yuan = get_account_total_yuan(ops)
        if raw_pct > 0:
            new_pct = raw_pct / 100.0 if raw_pct > 1.0 else raw_pct
        elif new_sh > 0 and new_px > 0 and total_yuan > 0 and (
            (shares and int(shares) > 0) or (price and float(price) > 0)
        ):
            new_pct = round((new_sh * new_px) / total_yuan, 4)
        else:
            new_pct = float(row.get("pos_pct") or 0.10)
        old_note = str(row.get("review_note") or "").strip()
        if note and note.strip():
            new_note = note.strip()
        else:
            new_note = old_note
        ops.execute(
            """
            UPDATE positions
            SET track = ?, account_type = ?, entry_price = ?, shares = ?, pos_pct = ?, review_note = ?, updated_at = ?
            WHERE pos_id = ?
            """,
            (new_tr, new_acc, new_px, new_sh, new_pct, new_note, now_s, pid),
        )
        sync_hints: list[str] = []
        # Synchronize long-term memory items whenever track, account, shares, OR price changes so stale thesis NEVER conflicts with live position!
        if new_tr != old_tr or new_acc != old_acc or new_sh != old_sh or abs(new_px - old_px) >= 1e-4:
            try:
                old_mems = ops.query_df(
                    "SELECT id, chat_id FROM bot_memory_items WHERE entity_code = ? AND status = 'active'",
                    (c,),
                )
                target_chat = str(old_mems["chat_id"].iloc[0]) if not old_mems.empty else "global"
                t1_tag = "（今日新建仓·T+1今日不可卖）" if entry_dt == today else (f"（建仓{entry_dt}）" if entry_dt else "")
                if new_tr != old_tr or new_acc != old_acc:
                    mem_content = (
                        f"持仓改轨同步：{c} {nm}（{new_sh}股 @ {new_px:.2f}元{t1_tag}）已由 {old_tr}/{old_acc} 调整为 "
                        f"{new_tr}/{new_acc}。最新纪律：{new_note[:100] if new_note else '按新轨道纪律执行'}"
                    )
                else:
                    mem_content = (
                        f"持仓同步：{c} {nm} 当前持有 {new_sh}股 @ 成本{new_px:.2f}元{t1_tag}，按 {new_tr}/{new_acc} 跟踪。"
                    )
                ops.execute(
                    """
                    INSERT INTO bot_memory_items (chat_id, category, entity_code, content, salience, valid_until, status, source, created_at, updated_at)
                    VALUES (?, 'STOCK_THESIS', ?, ?, 0.85, ?, 'active', 'position_sync', ?, ?)
                    """,
                    (
                        target_chat,
                        c,
                        mem_content,
                        (datetime.now() + timedelta(days=21)).strftime("%Y-%m-%d"),
                        now_s,
                        now_s,
                    ),
                )
                new_mid_df = ops.query_df("SELECT MAX(id) AS mid FROM bot_memory_items WHERE entity_code = ?", (c,))
                new_mid = int(new_mid_df["mid"].iloc[0]) if not new_mid_df.empty else None
                if not old_mems.empty:
                    for mid in old_mems["id"].tolist():
                        ops.execute(
                            "UPDATE bot_memory_items SET status = 'superseded', superseded_by = ?, updated_at = ? WHERE id = ?",
                            (new_mid, now_s, int(mid)),
                        )
                    sync_hints.append(f"已自动将旧持仓记忆({len(old_mems)}条)置为失效并同步最新记忆#{new_mid}")
                elif new_mid is not None:
                    sync_hints.append(f"已同步最新持仓记忆#{new_mid}")
            except Exception as exc:
                log.warning("Memory sync on update_position failed for %s: %s", c, exc)

        # Surface T+1 split whenever adding shares to an existing pre-today position so reply NEVER omits sellable old shares!
        if new_sh > old_sh and old_sh > 0 and entry_dt and entry_dt < today:
            added_sh = new_sh - old_sh
            sync_hints.append(
                f"⚠️ T+1仓位拆分：老仓 {old_sh} 股（{entry_dt}买入，今日可卖）｜今日新增 {added_sh} 股（T+1锁定，最早下交易日可卖），"
                f"回复用户时必须明确分别交代老仓与新仓处置"
            )

        # Always surface active alerts whenever track, account, shares, OR price changed so stale alerts (e.g. old share count/cost) get updated!
        if new_tr != old_tr or new_acc != old_acc or new_sh != old_sh or abs(new_px - old_px) >= 1e-4:
            try:
                al_df = ops.list_price_alerts(active_only=True)
                c_al = al_df[al_df["code"] == c] if not al_df.empty else pd.DataFrame()
                if not c_al.empty:
                    al_s = "；".join(
                        f"#{int(r['alert_id'])} {('≥' if str(r['direction']).upper()=='GTE' else '≤')}{float(r['trigger_px']):.2f}({r['alert_type']}: {str(r.get('action_text') or '')[:26]})"
                        for _, r in c_al.iterrows()
                    )
                    sync_hints.append(f"⚠️ 该股仍有 {len(c_al)} 条活跃提醒需核对同步：{al_s}（请用 update_price_alert / delete_price_alert 更新或清理过期提醒）")
            except Exception:
                pass
        hint_str = ("｜" + "；".join(sync_hints)) if sync_hints else ""
        t1_disp = "｜⚠️T+1今日不可卖" if entry_dt == today else (f"｜建仓{entry_dt}" if entry_dt else "")
        return f"✅ 已更新持仓 `#{pid}` `{c} {nm}`｜账户 `{new_acc}`｜轨道 `{new_tr}`｜成本 `{new_px:.2f}` 元｜股数 `{new_sh}`｜仓位 `{new_pct*100:.0f}%`{t1_disp}{hint_str}。{_format_cash_snapshot_line()}"

    if act == "delete_position":
        open_pos = ops.query_df(
            "SELECT pos_id, track, shares, entry_price FROM positions WHERE code = ? AND status = 'OPEN' ORDER BY pos_id DESC",
            (c,),
        )
        if open_pos.empty:
            return f"删除失败：未找到 `{c} {nm}` 的 OPEN 持仓记录。"
        pid = int(open_pos["pos_id"].iloc[0])
        ops.execute("DELETE FROM positions WHERE pos_id = ?", (pid,))
        c_notes = _cleanup_closed_position_side_effects(c)
        c_str = ("｜" + "；".join(c_notes)) if c_notes else ""
        return f"🗑️ 已删除错记/重复持仓 `#{pid}`（`{c} {nm}` 原轨道 `{open_pos['track'].iloc[0]}`）{c_str}。"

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
        close_sh = int(open_pos["shares"].iloc[0] or 0) or int(shares or 0)
        pnl_pct = ((float(price) / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0
        ops.execute(
            """
            UPDATE positions
            SET status = 'CLOSED', exit_date = ?, exit_price = ?, exit_reason = ?, review_note = ?, pnl_pct = ?, updated_at = ?
            WHERE pos_id = ?
            """,
            (today, float(price), note or "飞书指令平仓", note or "", pnl_pct, now_s, pid),
        )
        _sync_realized_pnl_to_capital(
            str(open_pos["account_type"].iloc[0] or ""), str(open_pos["track"].iloc[0] or ""), close_sh, entry_px, float(price)
        )
        c_notes = _cleanup_closed_position_side_effects(c)
        c_str = ("｜" + "；".join(c_notes)) if c_notes else ""
        lock_now, lock_reason = evaluate_and_update_daily_lock(ops=ops, today=today)
        lock_banner = (
            f"\n- 🔒 **当日亏损封盘锁已触发（今日只卖不买）**：{lock_reason}。今日系统已硬屏蔽一切新开仓/选股买入，明日自动解锁。"
            if lock_now
            else ""
        )
        extra = ""
        if pnl_pct <= -3.0:
            extra = "\n📝 **复盘提醒**：本笔亏损达到 `-3%` 以上，建议直接回一句 `记住教训：...`（追高违纪 / 龙头核按钮拖累 / 炸板未走），自动沉淀进你的错题本！"
        return f"✅ 已记录平仓：`{c} {nm}`｜成本 `{entry_px:.2f}` → 卖出 `{price:.2f}`｜盈亏 **`{pnl_pct:+.2f}%`**（原因：{note or '手动平仓'}）{c_str}。{_format_cash_snapshot_line()}{lock_banner}{extra}"

    return f"不支持的 portfolio action: `{act}`。"


def get_second_wave_pool_context(auto_discover: bool = True) -> str:
    """Tool: Track-4 (Monster Stock Second-Wave) dynamic monitor (auto-updates daily MA5, T+N, shrinkage ratio & breakout)."""
    from src.strategy.second_wave import evaluate_second_wave_pool, format_second_wave_markdown_lines

    now_dt = datetime.now()
    is_live, session_status, phase_cn, _ = _get_live_session_meta(now_dt)
    items = evaluate_second_wave_pool(
        include_live_quotes=is_live,
        auto_discover=bool(auto_discover),
        now=now_dt,
    )
    header = (
        f"【数据时效头】as_of={now_dt.strftime('%Y-%m-%d %H:%M:%S')}｜session_status={session_status}｜phase={phase_cn}\n"
        "【轨四纪律】①只做前期绝对龙头(≥4板/主线身位第一)；②T+1~T+2为禁区严禁接飞刀，T+3~T+10才进观察窗；"
        "③须满足缩量≤断板峰量30% + 站上动态MA5 + 放量破前日高才触发买点；二波高度预期为首波30~50%(2~3板)，止损放启动K线最低点，不占轨一上限。\n"
    )
    return header + "\n".join(format_second_wave_markdown_lines(items, compact=False))


def screen_long_term_stocks_context(
    min_roe_ann: float = 12.0,
    min_rev_yoy: float = 10.0,
    min_profit_yoy: float = 15.0,
    max_pe: float = 35.0,
    min_mktcap_yi: float = 50.0,
    max_mktcap_yi: float = 1000.0,
    industry_keyword: str = "",
    max_one_lot_yuan: float = 0.0,
    exclude_cyclical: bool = True,
    limit: int = 8,
) -> str:
    """Tool: True full-market Main-Board (60/00) long-term quality growth screener."""
    from src.strategy.fundamental_screener import screen_full_market_long_term

    res = screen_full_market_long_term(
        min_roe_ann=float(min_roe_ann),
        min_rev_yoy=float(min_rev_yoy),
        min_profit_yoy=float(min_profit_yoy),
        max_pe=float(max_pe),
        min_mktcap_yi=float(min_mktcap_yi),
        max_mktcap_yi=float(max_mktcap_yi),
        industry_keyword=str(industry_keyword or ""),
        max_one_lot_yuan=float(max_one_lot_yuan or 0.0),
        main_board_only=True,
        strict_risk_filter=True,
        exclude_cyclical=bool(exclude_cyclical),
        limit=int(limit or 8),
    )
    if res.get("error"):
        return f"全市场基本面筛选暂时失败：{res['error']}"
    rd = res.get("report_date") or "-"
    veto_n = int(res.get("vetoed_by_risk") or 0)
    veto_s = f"（已自动排雷剔除 {veto_n} 只负经营现金流/高负债/商誉/扣非/非4季连增/大额解禁红牌股）" if veto_n > 0 else "（已通过商誉/扣非/现金流/负债/质押/解禁全套排雷）"
    cyc_s = "｜已剔除强周期" if (exclude_cyclical and not industry_keyword) else ""
    lines = [
        f"【全市场沪深主板(60/00)长线基本面+四件套排雷筛选｜最新财报期：{rd}】",
        f"筛选口径：剔除双创(30/688)/北交所/ST{cyc_s}｜年化ROE≥{min_roe_ann:.0f}%｜毛利≥15%｜营收同比≥{min_rev_yoy:.0f}%｜净利同比≥{min_profit_yoy:.0f}%｜实时PE≤{max_pe:.0f}｜市值 {min_mktcap_yi:.0f}~{max_mktcap_yi:.0f}亿"
        + (f"｜行业含`{industry_keyword}`" if industry_keyword else "")
        + (f"｜1手≤{max_one_lot_yuan:.0f}元" if max_one_lot_yuan > 0 else ""),
        f"全市场主板初筛成长库 `{res['total_scanned']}` 只 → 命中 **`{res['matched']}`** 只{veto_s}，精选展示前 {len(res['items'])} 只：",
    ]
    if not res["items"]:
        lines.append("⚪ 当前条件下命中 0 只，可适当放宽 PE 上限、市值或关闭 exclude_cyclical 重试。")
        return "\n".join(lines)
    for idx, x in enumerate(res["items"], 1):
        ma60_val = x.get("ma60")
        ma60_s = f"MA60={ma60_val:.2f}({x['dist_ma60_pct']:+.1f}%)" if (ma60_val is not None and pd.notna(ma60_val)) else "MA60=-"
        gm_val = x.get("gross_margin")
        gm_s = f"｜毛利{gm_val:.1f}%" if (gm_val is not None and pd.notna(gm_val)) else ""
        p3y = f"｜3年分位{x['price_pct_3y']:.0f}%" if x.get("price_pct_3y") is not None else ""
        kf_s = f"扣非{x['koufei_profit_yi']:.1f}亿({x['koufei_yoy_pct']:+.0f}%)" if (x.get("koufei_profit_yi") is not None and x.get("koufei_yoy_pct") is not None) else "扣非-"
        gw_s = f"商誉{x['goodwill_equity_pct']:.1f}%" if x.get("goodwill_equity_pct") is not None else "商誉-"
        c2p_s = f"净现比{x['cash_to_profit_ratio']:.2f}" if x.get("cash_to_profit_ratio") is not None else "净现比-"
        debt_s = f"｜负债{x['debt_ratio_pct']:.0f}%" if x.get("debt_ratio_pct") is not None else ""
        ctrl_p = x.get("est_ctrl_pledge_pct")
        ctrl_s = f"(控股约{ctrl_p:.0f}%)" if ctrl_p is not None else ""
        plg_s = f"｜质押{x['pledge_ratio_pct']:.1f}%{ctrl_s}" if x.get("pledge_ratio_pct") is not None else "｜质押0"
        ul_list = x.get("upcoming_unlocks") or []
        ul_s = f"｜⚠️90天解禁{len(ul_list)}笔" if ul_list else "｜90天无解禁"
        r4_s = "✅4季连增" if x.get("rev_4q_all_positive") is True else ("⚠️非4季连增" if x.get("rev_4q_all_positive") is False else "")
        hr_s = f"｜户数{x['holder_ratio_pct']:+.1f}%" if x.get("holder_ratio_pct") is not None else ""
        lot_y = int(x["one_lot_yuan"])
        fee_hint = f"(建议≥{math.ceil(2000 / lot_y)}手摊薄佣金)" if 0 < lot_y < 2000 else ""
        lines.append(
            f"{idx}. **`{x['code']}` {x['name']}**（{x['industry']}｜总市值 `{x['mktcap_yi']:.0f}亿`｜现价 `{x['price']:.2f}` / 1手约 `{lot_y}元`{fee_hint}）\n"
            f"   估值与位置：实时PE `{x['pe_est']:.1f}`｜PB `{x['pb_est']:.2f}`｜{ma60_s}{p3y}\n"
            f"   最新财报({rd})：年化ROE `{x['roe_ann']:.1f}%`(报告期{x['roe_raw']:.1f}%)｜营收 `{x['revenue_yi']:.1f}亿`({x['rev_yoy']:+.1f}%)｜净利 `{x['net_profit_yi']:.1f}亿`({x['profit_yoy']:+.1f}%){gm_s}\n"
            f"   排雷体检：{kf_s}｜{gw_s}｜{c2p_s}{debt_s}{plg_s}{ul_s}｜{r4_s}{hr_s}｜综合分 `{x['score']:.1f}`"
        )
    lines.append(
        "⚠️ *提示：本筛选覆盖全市场沪深主板、已采用实时动态PE核验并跑完商誉/扣非/经营现金流/负债/质押/90天解禁排雷与近3年股价分位；单手<2,000元标的建仓建议买≥2手摊薄最低5元佣金。*"
    )
    return "\n".join(lines)


def get_rps_trend_candidates_context(
    max_price: float = 48.0,
    max_float_yi: float = 0.0,
    industry_keyword: str = "",
    limit: int = 6,
) -> str:
    """Tool: Track-5 (7-year PIT backtest verified: OOS 2024-2026 T+20 WR=55.7%, PF=1.75) quiet low-vol RPS trend pullback to MA20."""
    from src.strategy.rps_trend import format_rps_trend_markdown_lines, scan_quiet_rps_trend_candidates

    res = scan_quiet_rps_trend_candidates(
        max_price=float(max_price),
        max_float_yi=float(max_float_yi),
        industry_keyword=str(industry_keyword or ""),
        limit=int(limit or 6),
    )
    header = (
        "【轨五·低波强趋势回踩 MA20 波段（2020–2026.12.16 7年实证：纯持满T+20均收+0.73%/PF=1.24/p=0.010；注意2026风格偏弱宜轻仓分散）】\n"
        "纪律：只做全主板 RPS120∈[65,92] + 低波动(后40%) + 低换手(后35%) + 均线多头温和回踩 MA20；"
        "核心铁律：持满 15–20 交易日 + 仅用 -10% 极端宽止损（7年消融证实破 MA5/MA60 紧止损会把正期望洗成负期望！）。\n"
    )
    return header + "\n".join(format_rps_trend_markdown_lines(res, compact=False))


def screen_full_market_stocks_context(
    mode: str = "intraday_breakout",
    min_pct: float | None = None,
    max_pct: float | None = None,
    min_float_yi: float = 15.0,
    max_float_yi: float = 500.0,
    max_one_lot_yuan: float = 0.0,
    min_ind_lu: int = 0,
    max_gain60_pct: float | None = None,
    max_gain20_pct: float | None = None,
    min_rps120: float | None = None,
    industry_keyword: str = "",
    above_ma20: bool = False,
    limit_up_only: bool = False,
    exclude_limit_up: bool | None = None,
    limit: int = 8,
) -> str:
    """Tool: Universal full-market Main-Board (3,100+ stocks) dynamic screener (supports live intraday + post-close!)."""
    from src.strategy.market_screener import screen_full_market_mainboard

    now_dt = datetime.now()
    is_live, session_status, phase_cn, _ = _get_live_session_meta(now_dt)
    live_snap = None
    snap_as_of = ""
    if is_live:
        try:
            live_snap, snap_as_of, _, _ = _get_live_market_snapshot_bundle()
        except Exception as exc:
            log.warning("Live snapshot fetch failed in screen_full_market_stocks: %s", exc)

    res = screen_full_market_mainboard(
        mode=mode,
        min_pct=min_pct,
        max_pct=max_pct,
        min_float_yi=min_float_yi,
        max_float_yi=max_float_yi,
        max_one_lot_yuan=max_one_lot_yuan,
        min_ind_lu=min_ind_lu,
        max_gain60_pct=max_gain60_pct,
        max_gain20_pct=max_gain20_pct,
        min_rps120=min_rps120,
        industry_keyword=industry_keyword,
        above_ma20=above_ma20,
        limit_up_only=limit_up_only,
        exclude_limit_up=exclude_limit_up,
        live_snap=live_snap,
        snap_as_of=snap_as_of,
        limit=limit,
    )
    if res.get("error"):
        return f"全市场选股暂时失败：{res['error']}"
    mode_cn = {
        "intraday_breakout": "板块热度与未封板跟风观察（⚠️7年实证追买未封板跟风股为负期望-0.83%/2026年-1.70%，仅作观察，严禁直接当买点推荐！）",
        "oversold_rebound": "盈利股低位超跌真缩量企稳反抽",
        "custom": "自定义多维全市场筛选",
    }.get(res.get("mode", ""), res.get("mode", ""))
    lu_ex = int(res.get("sealed_lu_excluded") or 0)
    lu_note = f"（另有 {lu_ex} 只已封死涨停股，前排已在下方单独列出不隐藏；已按单行业≤3只均衡分散）" if lu_ex > 0 else ""
    total_yuan = get_account_total_yuan()
    single_cap_ref = total_yuan * 0.12
    rv_cnt = int(res.get("risk_vetoed_cnt") or 0)
    rv_note = (
        f"；统一排雷硬闸门已自动剔除 `{rv_cnt}` 只高危/高质押/负面公告股（{'、'.join((res.get('risk_vetoed_samples') or [])[:4])}）"
        if rv_cnt > 0
        else "；已全量通过双口径质押/财报/实时公告排雷"
    )
    lines = [
        f"【全市场沪深主板(60/00)动态选股｜模式：{mode_cn}】",
        f"【数据时效头】as_of={res.get('as_of')}｜session_status={session_status}｜phase={phase_cn}",
        f"全主板扫描 `{res['total_scanned']}` 只（已剔除300/688/北交所/ST及近15日负面公告股{rv_note}；默认不因资金/额度过滤）→ 可买启动命中 **`{res['matched']}`** 只{lu_note}，展示前 {len(res['items'])} 只：",
    ]
    if not res["items"]:
        lines.append("⚪ 当前条件下全主板未封板启动命中 0 只，可放宽涨跌幅/行业涨停共振/流通市值条件重试。")
    for idx, x in enumerate(res["items"], 1):
        lu_tag = "🔥涨停(⚠️已封板难买进)" if x["is_lu"] == 1 else f"{x['pct']:+.2f}%"
        vr_parts: list[str] = []
        if x.get("vol_ratio_1d") is not None:
            vr_parts.append(f"vs昨`{x['vol_ratio_1d']:.2f}x`")
        if x.get("vol_ratio_5d") is not None:
            vr_parts.append(f"vs5日`{x['vol_ratio_5d']:.2f}x`")
        vr_s = f"｜量比({'/'.join(vr_parts)})" if vr_parts else ""
        if x.get("is_pre_open_auction"):
            amt_s = f"竞价`{x.get('raw_amt_yi', x['amt_yi']):.2f}亿`(折算全天`{x['amt_yi']:.2f}亿`)｜折算换手 `{x['turn_pct']:.1f}%`"
        elif x.get("is_intraday_proj"):
            amt_s = f"累计`{x.get('raw_amt_yi', x['amt_yi']):.2f}亿`(折算全天`{x['amt_yi']:.2f}亿`)｜折算换手 `{x['turn_pct']:.1f}%`"
        else:
            amt_s = f"全天成交 `{x['amt_yi']:.2f}亿`｜换手 `{x['turn_pct']:.1f}%`"
        lu10_s = f"｜10日涨停`{x['lu_10d']}`次" if int(x.get("lu_10d") or 0) > 0 else ""
        cyq_s = f"｜获利盘`{x['profit_ratio_pct']:.0f}%`" if x.get("profit_ratio_pct") is not None else ""
        lot_y = int(x["one_lot_yuan"])
        fee_tag = ""
        if lot_y > single_cap_ref and single_cap_ref > 0:
            fee_tag = f" 🏷️高价标的(1手>{single_cap_ref:.0f}元单票建议上限，仅标注不拦截)"
        elif 0 < lot_y < 2000:
            min_l = math.ceil(2000 / lot_y)
            max_l = int(single_cap_ref // lot_y)
            if min_l > max_l:
                fee_tag = f" ⚠️佣金-上限死区(1手<2000元,{min_l}手={min_l*lot_y}元超单票上限{single_cap_ref:.0f}元)"
            else:
                fee_tag = f" (起买≥{min_l}手摊薄5元佣金)"
        risk_line_s = f"\n   🛡️ {x['risk_one_liner']}" if x.get("risk_one_liner") else ""
        lines.append(
            f"{idx}. **`{x['code']}` {x['name']}**（{x['industry']} · 同行业主板涨停`{x['ind_lu_cnt']}`家｜流通`{x['float_yi']:.0f}亿`｜1手约`{lot_y}元`{fee_tag}）\n"
            f"   盘口与位置：现价 `{x['price']:.2f}`（{lu_tag}）｜{amt_s}{vr_s}｜MA20 `{x['ma20']:.2f}`｜60日 `{x['gain60_pct']:+.1f}%`｜RPS120 `{x['rps_120']:.0f}`{lu10_s}{cyq_s}{risk_line_s}"
        )
    sealed_leaders = res.get("sealed_lu_leaders") or []
    if sealed_leaders:
        sl_str = "；".join(
            f"`{s['code']}`{s['name']}({s['industry']}{s['ind_lu_cnt']}家｜{s['price']:.2f} {s['pct']:+.1f}%｜1手{s['one_lot_yuan']}元｜⚠️已封涨停难买进)"
            for s in sealed_leaders
        )
        lines.append(f"\n【🔥 主线已封涨停前排（仅展示提醒，不隐藏）】{sl_str}")
    lines.append("💡 *提示：本工具突破固定小池子限制、直接全主板扫描且不因资金/一字板隐藏候选；对看中的前 1~2 只请再调 `get_stock_xray` + `get_capital_flow_and_lhb` 做最终排雷与买点确认。*")
    return "\n".join(lines)


# OpenAI-compatible Function Calling schemas for DeepSeek-V4.1
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_market_regime_and_breadth",
            "description": "获取双轨大盘行情：轨B（盘中实时全市场涨跌广度、成交额、实时情绪粗判、申万行业实时涨停榜与领涨领跌行业）+ 轨A（上一已收盘交易日S0-S3情绪状态机与T-1主线聚类参照）。盘中每次分析必须重新调用拉取最新实时快照。",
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
            "description": "获取板块涨停热度与轮动：盘中时段优先返回【今日盘中实时申万行业涨停榜 + 同花顺概念题材实时涨停梯队（主证据）】，并附带近5个已收盘交易日主线轮动作为T-1历史参照；休市时段返回近5日已收盘轮动。",
            "parameters": {
                "type": "object",
                "properties": {
                    "theme_keyword": {"type": "string", "description": "可选，指定查询某个行业或题材关键词如 通信、半导体、算力、机器人；留空返回全部最强主线"}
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
            "description": "查询或记录用户的实盘/模拟盘持仓（含开仓 open_position / 修改 update_position / 部分减仓 reduce_position / 删除 delete_position / 平仓 close_position / 更新总资产与可用现金 set_account_capital / 实时持仓简报 holdings_brief）、管理真实的盘中自动飞书价格提醒（add_price_alert / update_price_alert / list_price_alerts / delete_price_alert，开盘 09:25–10:00 与尾盘 14:35–14:58 每 30 秒、盘中每 90 秒自动扫描触价即推飞书卡片）、查询60笔模拟盘统计及自选池。",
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
                            "update_price_alert",
                            "list_price_alerts",
                            "delete_price_alert",
                            "set_account_capital",
                        ],
                    },
                    "stock": {"type": "string", "description": "股票代码或简称（写操作必填）"},
                    "bucket": {"type": "string", "enum": ["SHORT", "LONG"], "description": "自选池分类：SHORT(短线情绪) 或 LONG(长线底仓)"},
                    "track": {"type": "string", "description": "持仓轨道：TRACK1_SIM / TRACK1_RELAY(连板接力) / SHORT_SWING(非连板短线波段/试错) / TRACK4_SECOND_WAVE(轨四妖股二波) / TRACK5_QUIET_TREND(轨五低波强趋势波段) / TRACK3_REVERSAL / LONG_CORE；update_position 不修改可留空"},
                    "account_type": {"type": "string", "description": "账户类型：SIM_SHORT / LIVE_SHORT / LONG_CORE；update_position 不修改可留空"},
                    "price": {"type": "number", "description": "买入或卖出成交价"},
                    "shares": {"type": "integer", "description": "股数（open_position/update_position 为持有股数，reduce_position 为本次卖出股数）"},
                    "pos_pct": {"type": "number", "description": "仓位占比(0-1)，如 0.44 表示 44%；update_position 不修改可留空"},
                    "total_capital_yuan": {"type": "number", "description": "仅在用户明确报出券商真实总资产或出入金时使用（如转出资金后为 21535）；严禁在买卖股票后自行手算调用 set_account_capital！"},
                    "available_cash_yuan": {"type": "number", "description": "仅在用户明确报出券商端最新可用现金或新入金到账时使用；买卖平仓/减仓已由系统自动重算现金，严禁自行口算现金调用！"},
                    "target_buy_px": {"type": "number", "description": "可选，加自选时设置的目标低吸提醒价（元）"},
                    "trigger_px": {"type": "number", "description": "设置盘中自动提醒时的触发价（元）"},
                    "direction": {"type": "string", "enum": ["LTE", "GTE"], "description": "触发方向：LTE(跌破/<=，用于止损或低吸) 或 GTE(突破/>=，用于止盈或突破)"},
                    "alert_type": {"type": "string", "enum": ["STOP_LOSS", "TAKE_PROFIT", "REDUCE", "BUY_DIP", "BREAKOUT", "CUSTOM"], "description": "提醒类型"},
                    "alert_id": {"type": "integer", "description": "修改(update_price_alert)或删除(delete_price_alert)价格提醒时的 alert_id 编号"},
                    "note": {"type": "string", "description": "备注、买卖/复盘理由，或触价时推送的提醒操作指令"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_second_wave_pool",
            "description": "获取【轨四·前期妖股二波观察池】动态监控状态（自动合并用户自选轨四池与近15日主板≥4板绝对龙头），实时计算断板T+N天数、动态每日MA5、缩量比(vs断板峰量≤30%)、及放量破前日高买点触发信号。问妖股二波/九阳股份/轨四进度时必调。",
            "parameters": {
                "type": "object",
                "properties": {
                    "auto_discover": {"type": "boolean", "description": "是否自动补充近15日主板≥4板前期龙头，默认 true"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screen_long_term_stocks",
            "description": "真正的全市场沪深主板(60/00)长线优质成长股筛选器！直接扫描全市场最新财报并关联本地实时市值/PE/PB/MA60/1手金额，严禁再凭印象抽查几只蓝筹。问全市场长线选股、中小盘优质成长股、对比中兴寻找更优长线标的时必调。",
            "parameters": {
                "type": "object",
                "properties": {
                    "min_roe_ann": {"type": "number", "description": "最低年化ROE(%)，默认 12"},
                    "min_rev_yoy": {"type": "number", "description": "最低营收同比增速(%)，默认 10"},
                    "min_profit_yoy": {"type": "number", "description": "最低净利同比增速(%)，默认 15"},
                    "max_pe": {"type": "number", "description": "最高估算PE，默认 35"},
                    "min_mktcap_yi": {"type": "number", "description": "最小总市值(亿元)，默认 50"},
                    "max_mktcap_yi": {"type": "number", "description": "最大总市值(亿元)，中小市值成长可填 300~500，默认 1000"},
                    "industry_keyword": {"type": "string", "description": "可选申万行业关键词过滤，支持多行业如 通信或电子、半导体、医药、化工、汽车"},
                    "max_one_lot_yuan": {"type": "number", "description": "可选1手最高金额(元)，如 5000 表示只看1手≤5000元的小资金友好标的，默认 0 不限"},
                    "exclude_cyclical": {"type": "boolean", "description": "是否默认剔除航运/养殖/化工/钢铁/有色/地产/金融等强周期行业(防盈利高点低PE陷阱)，默认 true；若用户明确想看周期股设为 false"},
                    "limit": {"type": "integer", "description": "返回前 N 只，默认 8"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_rps_trend_candidates",
            "description": "【轨五·低波强趋势回踩 MA20 波段（经本地7年4,750笔PIT回测验证：2024-2026样本外T+20胜率55.7%/PF=1.75）】扫描全主板3,000+股，筛出RPS120∈[65,92]+低波动+低换手+均线多头温和回踩MA20的稳健波段标的（含CYQ筹码获利盘）。解决连板空仓期无稳健波段机会的问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_price": {"type": "number", "description": "最高股价(元)，默认 48（对应1手≤4800元适配小资金）"},
                    "max_float_yi": {"type": "number", "description": "可选最大流通市值(亿元)，如想避开大银行只看中小盘可传 300，默认 0 不限"},
                    "industry_keyword": {"type": "string", "description": "可选申万行业关键词过滤"},
                    "limit": {"type": "integer", "description": "返回前 N 只，默认 6"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screen_full_market_stocks",
            "description": "【全市场沪深主板(3,100+股)实时/盘后通用多条件选股器】彻底突破昨晚作战卡小池子限制！支持盘中实时+盘后扫描全主板：mode='intraday_breakout'(主线强共振低中位启动/首板突破)、mode='oversold_rebound'(低位超跌缩量反抽)、mode='custom'(自定义涨跌幅/市值/1手金额/RPS/同行业涨停数/行业过滤)。当作战卡全PASS或用户问“全市场还有没有其他能做的票”时必调！",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["intraday_breakout", "oversold_rebound", "custom"], "description": "选股模式，默认 intraday_breakout"},
                    "min_pct": {"type": "number", "description": "最低当日涨跌幅(%)"},
                    "max_pct": {"type": "number", "description": "最高当日涨跌幅(%)"},
                    "min_float_yi": {"type": "number", "description": "最小流通市值(亿元)，默认 15"},
                    "max_float_yi": {"type": "number", "description": "最大流通市值(亿元)，默认 500"},
                    "max_one_lot_yuan": {"type": "number", "description": "可选1手最高金额(元)，默认 0 表示不因资金拦截、一律展示并仅作风险标注"},
                    "min_ind_lu": {"type": "integer", "description": "最低同行业当日主板涨停家数（强共振可设 3）"},
                    "max_gain60_pct": {"type": "number", "description": "最高近60日涨幅(%)，防高位透支"},
                    "max_gain20_pct": {"type": "number", "description": "最高近20日涨幅(%)，防短期暴涨高位股"},
                    "min_rps120": {"type": "number", "description": "最低120日RPS相对强度(0-100)"},
                    "industry_keyword": {"type": "string", "description": "可选申万行业关键词过滤，支持多行业如 通信或电子"},
                    "above_ma20": {"type": "boolean", "description": "是否要求现价站在MA20上方"},
                    "limit_up_only": {"type": "boolean", "description": "是否仅看今日涨停股"},
                    "exclude_limit_up": {"type": "boolean", "description": "是否排除已封死涨停股（intraday_breakout 默认 true，确保结果可买入）"},
                    "limit": {"type": "integer", "description": "返回前 N 只，默认 8"},
                },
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
    {
        "type": "function",
        "function": {
            "name": "get_crisis_stock_monitor",
            "description": "黑天鹅/跌停专项实时盯盘工具。实时拉取指定标的及关联 A/H 联动股的五档盘口与跌停卖一封单金额、换手、最新实时东财公告与 7x24 快讯，并给出分阶段（竞价/跌停锁死/开板撬板/盘后）后续操作研判；也可用于开启、关闭或查看后台专项自动盯盘清单。",
            "parameters": {
                "type": "object",
                "properties": {
                    "stock": {"type": "string", "description": "6位股票代码或简称（留空则查询当前已开启的专项监控标的）"},
                    "action": {
                        "type": "string",
                        "enum": ["status", "enable", "disable", "list"],
                        "description": "status=拉取最新五档封单/公告/舆情与操作研判；enable=开启某股后台专项盯盘；disable=关闭专项盯盘；list=列出当前专项盯盘清单",
                    },
                    "peers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：关联同系联动股代码列表（enable 时使用）",
                    },
                    "reason": {"type": "string", "description": "可选：开启专项监控的事由说明"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_ic_committee",
            "description": "AI 投委会（固定五角色：老陈价值/阿K游资/林博士产业/周总排雷/苏总监量化）深度研判与档案查询工具。支持 action='list'(列出已归档调研报告的股票清单)、action='get'(秒查某只股票已保存的最新五专家综合报告，不重跑)、action='l1'(快速单人排雷预审，约8秒)、action='l2'(发起全新五专家两轮博弈并自动生成HTML综合研报，约50秒)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "get", "l1", "l2"], "description": "list=查已有调研报告的股票列表；get=读取某股最新已存报告；l1=发起L1快速排雷；l2=发起全新L2五专家深度博弈(默认l2)"},
                    "code": {"type": "string", "description": "6位A股主板股票代码，如 000063（action=list时可留空）"},
                    "horizon": {"type": "string", "enum": ["SHORT_5D", "MID_20D", "LONG_60D"], "description": "评估周期：SHORT_5D短线 / MID_20D中线(默认) / LONG_60D长线"},
                    "l1_only": {"type": "boolean", "description": "兼容旧参数：true 等同于 action='l1'"},
                },
                "required": [],
            },
        },
    },
]


def get_ic_reports_summary_context(ops: OpsDB | None = None, limit: int = 12) -> str:
    """List already-archived L2 AI Investment Committee reports from ops.db (instant, zero LLM cost)."""
    ops = ops or OpsDB()
    df = ops.query_df(
        """
        SELECT session_id, as_of_date, code, name, horizon, data_health, base_price,
               final_rating, vetoed_by, pos_cap_pct, entry_zone, stop_px, report_path, created_at
        FROM ic_sessions
        WHERE mode != 'L1_SCREEN'
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,),
    )
    if df.empty:
        return "当前暂无已归档的 L2 五专家调研报告。可发送 `/ic 000063` 发起首次深度调研。"

    lines = [f"共查到最新 **`{len(df)}`** 份已归档的五专家深度调研报告（发送 `/ic_get 代码` 秒查某股详情，或 `/ic 代码` 重跑最新研判）：\n"]
    seen_codes: set[str] = set()
    for _, r in df.iterrows():
        c = str(r["code"])
        dup_tag = "" if c not in seen_codes else " *(较早版本)*"
        seen_codes.add(c)
        veto_s = f"｜否决:{r['vetoed_by']}" if str(r.get("vetoed_by") or "").strip() else ""
        rpath = str(r.get("report_path") or "").strip()
        fname = rpath.replace("\\", "/").split("/")[-1] if rpath else "未落盘"
        lines.append(
            f"- **`{c}` {r['name']}**{dup_tag}（`{r['as_of_date']}`｜现价 `{float(r['base_price'] or 0):.2f}`｜体检 `{r['data_health']}`）\n"
            f"  评级：**`{r['final_rating']}`**{veto_s}｜仓位上限 `{float(r['pos_cap_pct'] or 0)*100:.0f}%`｜止损 `{float(r['stop_px'] or 0):.2f}`｜买点 `{r['entry_zone'] or '观望'}`\n"
            f"  HTML 研报：`reports/ic/{fname}`"
        )
    lines.append("\n💡 *电脑端打开 Streamlit「AI 投委会研报与进化」看板 →「历史研判档案回放」可直接预览排版或一键下载 `.html` 文档。*")
    return "\n".join(lines)


def get_ic_saved_report_context(code: str, ops: OpsDB | None = None) -> str:
    """Fetch the latest saved L2 5-expert IC report for a given stock from ops.db."""
    ops = ops or OpsDB()
    c = normalize_code(code)
    df = ops.query_df(
        """
        SELECT session_id, as_of_date, code, name, horizon, data_health, base_price,
               final_rating, vetoed_by, pos_cap_pct, entry_zone, target_px, stop_px,
               fact_digest_md, verdict_md, joint_report_md, report_path, created_at
        FROM ic_sessions
        WHERE code = ? AND mode != 'L1_SCREEN'
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (c,),
    )
    if df.empty:
        return f"暂未找到 `{c}` 已归档的五专家调研报告。直接发送 `/ic {c}` 即可立即发起全新深度调研。"
    r = df.iloc[0]
    jmd = str(r.get("joint_report_md") or "")
    # Extract executive synthesis if present; otherwise fall back to verdict_md
    i1 = jmd.find("## 一、五位专家联合综合研判综述")
    i2 = jmd.find("## 二、五位固定专家立场全景对比")
    synth = jmd[i1:i2].strip() if (i1 >= 0 and i2 > i1) else ""
    rating = str(r.get("final_rating") or "WATCH")
    base_px = float(r.get("base_price") or 0.0)
    one_lot = round(base_px * 100.0, 0) if base_px > 0 else 0.0
    al_df = ops.query_df(
        "SELECT alert_id, direction, trigger_px, alert_type FROM price_alerts WHERE code = ? AND status = 'ACTIVE' ORDER BY alert_id ASC",
        (c,),
    )
    al_records = al_df.to_dict("records") if not al_df.empty else []
    al_line = ""
    if al_records:
        al_items = " ｜ ".join(
            f"`#{int(a['alert_id'])}` {('≤' if str(a['direction']).upper()=='LTE' else '≥')}`{float(a['trigger_px']):.2f}`({a['alert_type']})"
            for a in al_records
        )
        al_line = f"\n- **🔔 生效中的飞书盯盘提醒**：{al_items}"
    from src.ic.report_html import build_quick_action_advice, build_stock_quick_classification

    cat_line, fit_line = build_stock_quick_classification(
        {"code": c, "name": str(r.get("name") or c), "fact_digest_md": str(r.get("fact_digest_md") or "")},
        horizon=str(r.get("horizon") or "MID_20D"),
        final_rating=rating,
        base_px=base_px,
    )
    adv_lines = "\n".join(
        f"- 🎯 {b}"
        for b in build_quick_action_advice(
            final_rating=rating,
            entry_zone=str(r.get("entry_zone") or "观望"),
            target_px=float(r.get("target_px") or 0.0),
            stop_px=float(r.get("stop_px") or 0.0),
            pos_cap_pct=float(r.get("pos_cap_pct") or 0.0),
            base_px=base_px,
            auto_alerts=al_records,
        )
    )
    quick_hdr = (
        f"### ⚡ 10 秒速览 · `{c}` {r['name']}（**`{rating}`**｜现价 `{base_px:.2f}` / 1手≈`{one_lot:.0f}`元）\n"
        f"- **🏷️ 标的归类**：{cat_line} ｜ {fit_line}\n"
        f"- **执行锚点**：买点 `{r.get('entry_zone') or '观望'}` ｜ 目标 `{float(r.get('target_px') or 0):.2f}` ｜ 硬止损 **`{float(r.get('stop_px') or 0):.2f}`** ｜ 上限 `{float(r.get('pos_cap_pct') or 0)*100:.0f}%`\n"
        f"{adv_lines}"
        f"{al_line}"
    )
    parts = [
        quick_hdr,
        f"\n**归档时间**：`{r['created_at']}` ｜ **档案编号**：`{r['session_id']}`",
        str(r.get("verdict_md") or ""),
    ]
    if synth:
        parts.append("\n" + synth[:1800])
    rpath = str(r.get("report_path") or "").strip()
    if rpath:
        parts.append(f"\n📄 **完整独立 HTML 研报路径**：`{rpath}`")
    parts.append(f"\n*如需按最新行情重跑，请发 `/ic {c}`；查看全部已调研标的，请发 `/ic_list`。*")
    return "\n".join(parts)


def get_crisis_stock_monitor_context(
    stock: str = "",
    action: str = "status",
    peers: list[str] | None = None,
    reason: str = "",
) -> str:
    """Tool wrapper for real-time crisis/limit-down stock monitor (5-level seal, peer联动, live news/ann, action guidance)."""
    from src.bot.crisis_monitor import (
        build_crisis_status_report,
        disable_crisis_target,
        enable_crisis_target,
        get_crisis_targets,
    )

    ops = OpsDB()
    act = (action or "status").strip().lower()
    if act == "list":
        targets = get_crisis_targets(ops)
        if not targets:
            return "当前暂无已配置的专项危机盯盘标的。发送 `/crisis_on 股票代码` 即可开启。"
        lines = ["【当前专项危机/跌停盯盘清单】"]
        for c, cfg in targets.items():
            st = "🟢开启" if cfg.get("enabled", True) else "⚪已关闭"
            ps = "、".join(cfg.get("peers") or []) or "无"
            hk_ps = "、".join(f"{x}.HK" for x in (cfg.get("hk_peers") or []))
            hk_s = f"｜港股锚：{hk_ps}" if hk_ps else ""
            lines.append(f"- `{c}` {cfg.get('name') or c}（{st}）｜同系风向标：{ps}{hk_s}｜事由：{cfg.get('reason') or '-'}")
        return "\n".join(lines)

    raw_s = (stock or "").strip()
    c = ""
    nm = ""
    if raw_s:
        c, nm, inv = _resolve_single_stock(raw_s)
        if inv or not c:
            c = normalize_code(raw_s) if re.fullmatch(r"\d{6}", raw_s) else ""
            nm = c
    if not c:
        targets = get_crisis_targets(ops)
        enabled = [k for k, v in targets.items() if isinstance(v, dict) and v.get("enabled", True)]
        if act == "status" and enabled:
            c = enabled[0]
            nm = str(targets[c].get("name") or c)
        elif act == "status":
            title, _, md = build_crisis_status_report("", ops=ops, include_news=False)
            return f"{title}\n\n{md}"
        else:
            return f"请提供有效的 6 位 A 股股票代码或简称（当前输入：`{stock}`）。"

    if act == "enable":
        cfg = enable_crisis_target(c, name=nm, peers=peers, reason=reason, ops=ops)
        return (
            f"✅ 已开启 **`{cfg['code']}` {cfg['name']}** 黑天鹅/跌停专项实时监控：\n"
            f"- 09:15–15:02 每 30–60 秒盯五档跌停封单（封单骤减 ≥35% / 撬板开板 / 回封跌停秒推飞书，含 09:18 竞价初探，09:25 封单合并进 09:26 早盘总卡）\n"
            f"- 08:00–23:30 每 3–5 分钟全天候盯实时东财公告 + 7×24 快讯（关键词：{', '.join(cfg.get('keywords') or [])}），有新消息立即推送。"
        )
    if act == "disable":
        ok = disable_crisis_target(c, ops=ops)
        return f"✅ 已关闭 `{c}` 的后台专项实时监控。" if ok else f"未找到 `{c}` 的专项监控配置。"

    title, _, md = build_crisis_status_report(c, ops=ops, include_news=True)
    return f"{title}\n\n{md}"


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
                total_capital_yuan=float(args.get("total_capital_yuan") or 0.0),
                available_cash_yuan=float(args["available_cash_yuan"]) if args.get("available_cash_yuan") is not None else None,
            )
        elif name == "get_second_wave_pool":
            res = get_second_wave_pool_context(bool(args.get("auto_discover", True)))
        elif name == "screen_long_term_stocks":
            res = screen_long_term_stocks_context(
                min_roe_ann=float(args["min_roe_ann"]) if args.get("min_roe_ann") is not None else 12.0,
                min_rev_yoy=float(args["min_rev_yoy"]) if args.get("min_rev_yoy") is not None else 10.0,
                min_profit_yoy=float(args["min_profit_yoy"]) if args.get("min_profit_yoy") is not None else 15.0,
                max_pe=float(args["max_pe"]) if args.get("max_pe") is not None else 35.0,
                min_mktcap_yi=float(args["min_mktcap_yi"]) if args.get("min_mktcap_yi") is not None else 50.0,
                max_mktcap_yi=float(args["max_mktcap_yi"]) if args.get("max_mktcap_yi") is not None else 1000.0,
                industry_keyword=str(args.get("industry_keyword") or ""),
                max_one_lot_yuan=float(args["max_one_lot_yuan"]) if args.get("max_one_lot_yuan") is not None else 0.0,
                exclude_cyclical=bool(args.get("exclude_cyclical", True)),
                limit=int(args["limit"]) if args.get("limit") is not None else 8,
            )
        elif name == "get_rps_trend_candidates":
            res = get_rps_trend_candidates_context(
                max_price=float(args["max_price"]) if args.get("max_price") is not None else 48.0,
                max_float_yi=float(args["max_float_yi"]) if args.get("max_float_yi") is not None else 0.0,
                industry_keyword=str(args.get("industry_keyword") or ""),
                limit=int(args["limit"]) if args.get("limit") is not None else 6,
            )
        elif name == "screen_full_market_stocks":
            res = screen_full_market_stocks_context(
                mode=str(args.get("mode") or "intraday_breakout"),
                min_pct=float(args["min_pct"]) if args.get("min_pct") is not None else None,
                max_pct=float(args["max_pct"]) if args.get("max_pct") is not None else None,
                min_float_yi=float(args["min_float_yi"]) if args.get("min_float_yi") is not None else 15.0,
                max_float_yi=float(args["max_float_yi"]) if args.get("max_float_yi") is not None else 500.0,
                max_one_lot_yuan=float(args["max_one_lot_yuan"]) if args.get("max_one_lot_yuan") is not None else 0.0,
                min_ind_lu=int(args["min_ind_lu"]) if args.get("min_ind_lu") is not None else 0,
                max_gain60_pct=float(args["max_gain60_pct"]) if args.get("max_gain60_pct") is not None else None,
                max_gain20_pct=float(args["max_gain20_pct"]) if args.get("max_gain20_pct") is not None else None,
                min_rps120=float(args["min_rps120"]) if args.get("min_rps120") is not None else None,
                industry_keyword=str(args.get("industry_keyword") or ""),
                above_ma20=bool(args.get("above_ma20", False)),
                limit_up_only=bool(args.get("limit_up_only", False)),
                exclude_limit_up=bool(args["exclude_limit_up"]) if args.get("exclude_limit_up") is not None else None,
                limit=int(args["limit"]) if args.get("limit") is not None else 8,
            )
        elif name == "query_stock_knowledge":
            res = query_stock_knowledge(str(args.get("topic") or ""))
        elif name == "get_crisis_stock_monitor":
            res = get_crisis_stock_monitor_context(
                stock=str(args.get("stock") or ""),
                action=str(args.get("action") or "status"),
                peers=args.get("peers") if isinstance(args.get("peers"), list) else None,
                reason=str(args.get("reason") or ""),
            )
        elif name == "run_ic_committee":
            from src.ic.debate_engine import format_ic_feishu_card, run_ic_debate, run_l1_quick_screen

            act = str(args.get("action") or "").strip().lower()
            if not act:
                act = "l1" if bool(args.get("l1_only", False)) else ("l2" if args.get("code") else "list")
            ic_c = normalize_code(str(args.get("code") or ""))
            ic_h = str(args.get("horizon") or "MID_20D")
            if act == "list":
                res = get_ic_reports_summary_context()
            elif act == "get":
                res = get_ic_saved_report_context(ic_c) if ic_c else get_ic_reports_summary_context()
            elif act == "l1":
                r_l1 = run_l1_quick_screen(ic_c, horizon=ic_h)
                res = f"⚡ L1 预审 `{r_l1['code']}` {r_l1['name']}：{r_l1['decision']}（数据体检 `{r_l1['data_health']}`）\n{r_l1.get('summary', '')}"
            else:
                r_l2 = run_ic_debate(ic_c, horizon=ic_h, mode=f"L2_{ic_h.split('_')[0]}")
                t_ic, _, m_ic = format_ic_feishu_card(r_l2)
                res = f"{t_ic}\n\n{m_ic}"
        else:
            res = f"未知工具 `{name}`"
    except Exception as exc:
        log.warning("Tool %s(%s) failed: %s", name, args, exc)
        res = f"工具 `{name}` 调用暂时异常：{exc}"
    return str(res)[:4500]

