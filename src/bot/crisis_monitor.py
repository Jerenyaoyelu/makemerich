from __future__ import annotations

from datetime import datetime
import hashlib
import json
import re
import threading
import time
from typing import Any

import pandas as pd

from src.collectors.em_announcements import fetch_stock_announcements
from src.infra.calendar import normalize_code
from src.infra.http_client import build_session
from src.infra.logger import get_logger
from src.infra.notifier import send_feishu_card
from src.infra.storage import DuckDBWarehouse, OpsDB, write_partitioned_by_year

log = get_logger("bot.crisis_monitor")

_CRISIS_SETTINGS_KEY = "crisis_watch_targets"
_STATE_LOCK = threading.Lock()
_LAST_NEWS_POLL_TS: float = 0.0
_LAST_ANN_POLL_TS: float = 0.0
# Per-day intraday orderbook state: (today, code) -> dict
_INTRADAY_STATE: dict[tuple[str, str], dict[str, Any]] = {}

_KNOWN_GROUP_PROFILES: dict[str, dict[str, Any]] = {
    "002015": {
        "code": "002015",
        "name": "协鑫能科",
        "peers": ["002506"],
        "hk_peers": ["03800"],
        "keywords": [
            "协鑫能科",
            "002015",
            "协鑫集团",
            "朱共山",
            "协鑫集成",
            "002506",
            "协鑫科技",
            "03800",
            "时代数字",
            "00451",
            "中国信达",
            "蚂蚁鑫能",
            "问询函",
        ],
        "reason": "间接控股股东协鑫集团及实际控制人朱共山收到证监会《立案告知书》",
        "enabled": True,
    }
}
# Backward-compatible alias (no longer auto-seeded on empty DB!)
DEFAULT_002015_CONFIG: dict[str, Any] = _KNOWN_GROUP_PROFILES["002015"]

_SEVERE_NEG_RE = re.compile(
    r"立案|调查|行政处罚|警示函|问询函|关注函|监管工作函|监管函|退市|ST|强平|平仓|冻结|"
    r"轮候冻结|违约|债务逾期|违规担保|资金占用|业绩预亏|下修|大额减值|资产减值|抽贷|断贷|"
    r"银行账户.*冻结|财务总监.*辞|审计机构.*变更|会计师.*辞|非标|无法表示意见|保留意见|"
    r"募集资金.*永久补充流动资金|募投.*延期"
)
_RELIEF_POS_RE = re.compile(
    r"增持|回购|中标|重大合同|核查完成|调查结束|撤销|澄清|不涉及.*本公司|无实质影响|补充质押|解除质押|国资.*入主|战略投资"
)


def _qt_symbol(code: str) -> str:
    c = normalize_code(code)
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("0", "2", "3")):
        return f"sz{c}"
    return f"bj{c}"


def normalize_hk_code(code: str) -> str:
    """Normalize HK stock code to 5-digit string (e.g. '3800', '03800.HK', 'hk03800' -> '03800')."""
    s = re.sub(r"[^0-9]", "", str(code or "").strip())
    if not s:
        return ""
    return s.zfill(5)[-5:]


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def get_crisis_targets(ops: OpsDB | None = None) -> dict[str, dict[str, Any]]:
    """Load configured crisis watch targets from ops.db (generic; never auto-seeds hardcoded tickers on an empty DB)."""
    ops = ops or OpsDB()
    raw = str(ops.get_setting(_CRISIS_SETTINGS_KEY, "") or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            changed = False
            for c_key, profile in _KNOWN_GROUP_PROFILES.items():
                cfg = data.get(c_key)
                if isinstance(cfg, dict):
                    if not cfg.get("hk_peers") and profile.get("hk_peers"):
                        cfg["hk_peers"] = list(profile["hk_peers"])
                        changed = True
                    kws = list(cfg.get("keywords") or [])
                    for kw in profile.get("keywords") or []:
                        if kw not in kws:
                            kws.append(kw)
                            changed = True
                    cfg["keywords"] = kws
            if changed:
                try:
                    ops.set_setting(_CRISIS_SETTINGS_KEY, json.dumps(data, ensure_ascii=False))
                except Exception:
                    pass
            return data
    except Exception as exc:
        log.warning("Failed to parse crisis_watch_targets: %s", exc)
    return {}


def save_crisis_targets(targets: dict[str, dict[str, Any]], ops: OpsDB | None = None) -> None:
    ops = ops or OpsDB()
    ops.set_setting(_CRISIS_SETTINGS_KEY, json.dumps(targets, ensure_ascii=False))


def enable_crisis_target(
    code: str,
    name: str = "",
    peers: list[str] | None = None,
    hk_peers: list[str] | None = None,
    keywords: list[str] | None = None,
    reason: str = "",
    ops: OpsDB | None = None,
) -> dict[str, Any]:
    ops = ops or OpsDB()
    c = normalize_code(code)
    targets = get_crisis_targets(ops)
    existing = targets.get(c, {})
    if not existing and c in _KNOWN_GROUP_PROFILES:
        existing = dict(_KNOWN_GROUP_PROFILES[c])
    nm = name or existing.get("name") or c
    raw_hk = hk_peers if hk_peers is not None else existing.get("hk_peers") or []
    cfg = {
        "code": c,
        "name": nm,
        "peers": [normalize_code(p) for p in (peers if peers is not None else existing.get("peers") or []) if p],
        "hk_peers": [normalize_hk_code(p) for p in raw_hk if normalize_hk_code(p)],
        "keywords": keywords if keywords is not None else (existing.get("keywords") or [nm, c]),
        "reason": reason or existing.get("reason") or "黑天鹅/跌停专项实时盯盘",
        "enabled": True,
    }
    targets[c] = cfg
    save_crisis_targets(targets, ops)
    return cfg


def disable_crisis_target(code: str, ops: OpsDB | None = None) -> bool:
    ops = ops or OpsDB()
    c = normalize_code(code)
    targets = get_crisis_targets(ops)
    if c in targets:
        targets[c]["enabled"] = False
        save_crisis_targets(targets, ops)
        return True
    return False


def fetch_orderbook_l1(codes: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch real-time 5-level bid/ask order book and limit-up/down bounds via Tencent qt.gtimg.cn."""
    clean_codes = list(dict.fromkeys(normalize_code(c) for c in codes if c))
    if not clean_codes:
        return {}
    syms = ",".join(_qt_symbol(c) for c in clean_codes)
    out: dict[str, dict[str, Any]] = {}
    try:
        with build_session() as s:
            r = s.get(f"https://qt.gtimg.cn/q={syms}", timeout=6)
            r.encoding = "gbk"
            text = r.text
    except Exception as exc:
        log.warning("Tencent L1 orderbook fetch failed (%s): %s", syms, exc)
        return {}

    for line in text.splitlines():
        line = line.strip()
        if '="' not in line:
            continue
        body = line.split('="', 1)[1].rstrip('";')
        parts = body.split("~")
        if len(parts) < 49:
            continue
        code = normalize_code(parts[2])
        name = str(parts[1]).strip()
        last_px = _safe_float(parts[3])
        pre_close = _safe_float(parts[4])
        open_px = _safe_float(parts[5])
        vol_lots = _safe_int(parts[6])
        amt_wan = _safe_float(parts[37])
        amount_yi = round(amt_wan / 1e4, 4)
        pct = _safe_float(parts[32])
        high_px = _safe_float(parts[33])
        low_px = _safe_float(parts[34])
        turnover_pct = _safe_float(parts[38])
        limit_up_px = _safe_float(parts[47])
        limit_down_px = _safe_float(parts[48])
        quote_ts = str(parts[30]).strip() if len(parts) > 30 else ""

        bids: list[tuple[float, int]] = []
        asks: list[tuple[float, int]] = []
        for i in range(5):
            bids.append((_safe_float(parts[9 + i * 2]), _safe_int(parts[10 + i * 2])))
            asks.append((_safe_float(parts[19 + i * 2]), _safe_int(parts[20 + i * 2])))

        vwap_px = round((amt_wan * 1e4) / (vol_lots * 100.0), 3) if vol_lots > 0 and amt_wan > 0 else 0.0
        out[code] = {
            "code": code,
            "name": name,
            "last_px": last_px,
            "pre_close": pre_close,
            "open_px": open_px,
            "high_px": high_px,
            "low_px": low_px,
            "pct": pct,
            "vol_lots": vol_lots,
            "amount_yi": amount_yi,
            "turnover_pct": turnover_pct,
            "limit_up_px": limit_up_px,
            "limit_down_px": limit_down_px,
            "vwap_px": vwap_px,
            "bids": bids,
            "asks": asks,
            "quote_ts": quote_ts,
        }
    return out


def fetch_hk_quotes(hk_codes: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch HK peer quotes via Tencent qt.gtimg.cn/q=hkXXXXX (note: free web feed has ~15-min intraday delay)."""
    clean_codes = list(dict.fromkeys(normalize_hk_code(c) for c in hk_codes if normalize_hk_code(c)))
    if not clean_codes:
        return {}
    syms = ",".join(f"hk{c}" for c in clean_codes)
    out: dict[str, dict[str, Any]] = {}
    try:
        with build_session() as s:
            r = s.get(f"https://qt.gtimg.cn/q={syms}", timeout=6)
            r.encoding = "gbk"
            text = r.text
    except Exception as exc:
        log.warning("Tencent HK quote fetch failed (%s): %s", syms, exc)
        return {}

    for line in text.splitlines():
        line = line.strip()
        if '="' not in line:
            continue
        body = line.split('="', 1)[1].rstrip('";')
        parts = body.split("~")
        if len(parts) < 38:
            continue
        code = normalize_hk_code(parts[2])
        if not code:
            continue
        name = str(parts[1]).strip()
        last_px = _safe_float(parts[3])
        pre_close = _safe_float(parts[4])
        open_px = _safe_float(parts[5])
        vol_shares = _safe_float(parts[6])
        quote_ts = str(parts[30]).strip() if len(parts) > 30 else ""
        pct = _safe_float(parts[32])
        high_px = _safe_float(parts[33])
        low_px = _safe_float(parts[34])
        amt_hkd = _safe_float(parts[37])
        if last_px <= 0 and open_px > 0:
            last_px = open_px
        if pct == 0.0 and last_px > 0 and pre_close > 0:
            pct = round((last_px / pre_close - 1.0) * 100.0, 2)
        out[code] = {
            "code": code,
            "symbol": f"{code}.HK",
            "name": name,
            "last_px": last_px,
            "pre_close": pre_close,
            "open_px": open_px,
            "high_px": high_px,
            "low_px": low_px,
            "pct": pct,
            "vol_shares": vol_shares,
            "amount_hkd_yi": round(amt_hkd / 1e8, 3),
            "quote_ts": quote_ts,
            "delay_note": "免费源约15分钟延迟",
        }
    return out


def _is_hk_today_quote(hq: dict[str, Any], now: datetime) -> bool:
    qts = re.sub(r"[^0-9]", "", str(hq.get("quote_ts") or ""))
    return (not qts) or qts.startswith(now.strftime("%Y%m%d"))


def classify_hk_sentiment(hq: dict[str, Any]) -> tuple[str, str]:
    """Classify HK peer mood for A-share contagion/relief reference: (badge, level='POS'|'NEUTRAL'|'WEAK'|'PANIC')."""
    pct = float(hq.get("pct") or 0.0)
    if pct >= 1.5:
        return "🟢港股止跌翻红反弹", "POS"
    if pct >= -2.0:
        return "🟡港股止跌企稳震荡", "NEUTRAL"
    if pct > -8.0:
        return "🟠港股延续承压走弱", "WEAK"
    return "🔴港股再度深跌恐慌", "PANIC"


def format_hk_peer_lines(hk_quotes: dict[str, dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for code, hq in hk_quotes.items():
        badge, _ = classify_hk_sentiment(hq)
        ts_short = str(hq.get("quote_ts") or "")[5:16] or str(hq.get("quote_ts") or "")
        lines.append(
            f"- **港股情绪锚 `{code}.HK` {hq['name']}**：现价 **`{hq['last_px']:.3f}`** 港元（`{hq['pct']:+.2f}%`｜开 `{hq['open_px']:.3f}`｜高 `{hq['high_px']:.3f}`｜低 `{hq['low_px']:.3f}`）"
            f"｜成交 `{hq['amount_hkd_yi']:.2f}亿港元`｜{badge}（`{ts_short}`，{hq.get('delay_note', '约15分钟延迟')}）"
        )
    return lines


def analyze_orderbook_seal(q: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    """Compute limit-down seal status, seal amount (亿元), and session phase from L1 orderbook."""
    now = now or datetime.now()
    hhmm = now.strftime("%H:%M")
    is_wkd = now.weekday() >= 5
    if is_wkd or hhmm < "09:15" or hhmm > "15:02":
        phase = "CLOSED"
    elif "09:15" <= hhmm < "09:25":
        phase = "AUCTION"
    elif "09:25" <= hhmm < "09:30":
        phase = "OPEN_SETTLED"
    elif "11:32" < hhmm < "12:58":
        phase = "LUNCH"
    else:
        phase = "INTRADAY"

    ld = float(q.get("limit_down_px") or 0.0)
    last_px = float(q.get("last_px") or 0.0)
    bids = q.get("bids") or [(0.0, 0)]
    asks = q.get("asks") or [(0.0, 0)]
    bid1_px, bid1_lots = bids[0]
    ask1_px, ask1_lots = asks[0]

    # Guard against pre-open stale quote showing yesterday's sealed book before 09:15
    today_ymd = now.strftime("%Y%m%d")
    q_ts = str(q.get("quote_ts") or "")
    is_today_quote = (not q_ts) or q_ts.startswith(today_ymd)

    is_sealed_down = False
    seal_lots = 0
    seal_yi = 0.0

    if ld > 0:
        if phase == "AUCTION" and is_today_quote:
            # In call auction, ask1 near limit-down with ask1_lots > bid1_lots indicates limit-down pressure
            if ask1_px > 0 and ask1_px <= ld + 0.005 and ask1_lots > 0 and (bid1_lots == 0 or ask1_lots > bid1_lots):
                is_sealed_down = True
                seal_lots = ask1_lots
                seal_yi = round(ask1_lots * 100.0 * ld / 1e8, 3)
        else:
            if last_px > 0 and last_px <= ld + 0.005 and ask1_lots > 0 and (ask1_px <= ld + 0.005 or bid1_lots == 0):
                is_sealed_down = True
                seal_lots = ask1_lots
                seal_yi = round(ask1_lots * 100.0 * ld / 1e8, 3)

    buy5_lots = sum(int(x[1]) for x in bids)
    sell5_lots = sum(int(x[1]) for x in asks)
    buy5_yi = round(sum(float(x[0]) * int(x[1]) * 100.0 for x in bids) / 1e8, 3)
    sell5_yi = round(sum(float(x[0]) * int(x[1]) * 100.0 for x in asks) / 1e8, 3)
    next_ld_px = round(last_px * 0.90, 2) if last_px > 0 else 0.0

    return {
        "phase": phase,
        "is_today_quote": is_today_quote,
        "is_sealed_down": is_sealed_down,
        "seal_lots": seal_lots,
        "seal_yi": seal_yi,
        "bid1_px": bid1_px,
        "bid1_lots": bid1_lots,
        "ask1_px": ask1_px,
        "ask1_lots": ask1_lots,
        "buy5_lots": buy5_lots,
        "sell5_lots": sell5_lots,
        "buy5_yi": buy5_yi,
        "sell5_yi": sell5_yi,
        "next_ld_px": next_ld_px,
    }


def classify_crisis_text(title: str) -> tuple[str, str]:
    """Classify announcement/news headline impact: (tag, severity='HIGH'|'POS'|'NORMAL')."""
    t = (title or "").strip()
    if _SEVERE_NEG_RE.search(t):
        return "🚨利空升级", "HIGH"
    if _RELIEF_POS_RE.search(t):
        return "🟢缓和/对冲", "POS"
    return "📄常规披露", "NORMAL"


def fetch_crisis_announcements(codes: list[str], page_size: int = 12) -> list[dict[str, Any]]:
    """Fetch live Eastmoney announcements for target & peer stocks and best-effort persist to parquet."""
    all_rows: list[dict[str, Any]] = []
    dfs: list[pd.DataFrame] = []
    for c in list(dict.fromkeys(normalize_code(x) for x in codes if x)):
        try:
            df = fetch_stock_announcements(c, page_size=page_size)
            if df is not None and not df.empty:
                dfs.append(df)
                for _, r in df.head(page_size).iterrows():
                    title = str(r.get("title") or "").strip()
                    tag, sev = classify_crisis_text(title)
                    if int(r.get("is_neg_veto") or 0) == 1 and sev != "HIGH":
                        tag, sev = "🚨负面否决", "HIGH"
                    all_rows.append(
                        {
                            "ann_id": str(r.get("ann_id") or ""),
                            "code": c,
                            "publish_ts": str(r.get("publish_ts") or ""),
                            "title": title,
                            "is_neg_veto": int(r.get("is_neg_veto") or 0),
                            "is_excluded": int(r.get("is_excluded") or 0),
                            "tag": tag,
                            "severity": sev,
                        }
                    )
        except Exception as exc:
            log.warning("Live announcement fetch failed for %s: %s", c, exc)

    if dfs:
        try:
            merged = pd.concat(dfs, ignore_index=True)
            if not merged.empty:
                write_partitioned_by_year(merged, "announcements", date_col="effective_trade_date", dedup_keys=["ann_id"])
        except Exception as exc:
            log.debug("Crisis announcement parquet persist skipped: %s", exc)

    all_rows.sort(key=lambda x: x["publish_ts"], reverse=True)
    return all_rows


def fetch_crisis_flash_news(keywords: list[str], limit: int = 15) -> list[dict[str, Any]]:
    """Fetch live 7x24 Eastmoney & Sina financial flash headlines filtered by crisis keywords."""
    kws = [k.strip().lower() for k in keywords if k and k.strip()]
    if not kws:
        return []
    hits: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    def _add(ts: str, src: str, text: str) -> None:
        clean = re.sub(r"<[^>]+>", "", text or "").strip()
        if not clean:
            return
        low = clean.lower()
        if not any(k in low for k in kws):
            return
        h = hashlib.md5(clean[:80].encode("utf-8", errors="ignore")).hexdigest()[:12]
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        tag, sev = classify_crisis_text(clean)
        hits.append({"id": h, "ts": ts[:16], "source": src, "text": clean[:220], "tag": tag, "severity": sev})

    with build_session() as s:
        for col in (102, 103):
            try:
                r = s.get(
                    "https://np-weblist.eastmoney.com/comm/web/getFastNewsList",
                    params={"client": "web", "biz": "web_724", "fastColumn": col, "sortEnd": "", "pageSize": 50, "req_trace": "1"},
                    timeout=6,
                ).json()
                for x in (r.get("data") or {}).get("fastNewsList") or []:
                    ts = str(x.get("showTime") or "")
                    title = str(x.get("title") or "").strip()
                    summary = str(x.get("summary") or "").strip()
                    txt = f"{title}：{summary}" if (title and summary and title not in summary) else (title or summary)
                    _add(ts, "东财7x24", txt)
            except Exception as exc:
                log.debug("Crisis EM 7x24 col %s failed: %s", col, exc)

        try:
            r2 = s.get(
                "https://zhibo.sina.com.cn/api/zhibo/feed",
                params={"page": 1, "page_size": 40, "zhibo_id": 152, "tag_id": 0, "type": 0},
                timeout=6,
            ).json()
            feed_data = (r2.get("result") or {}).get("data") or {}
            for x in (feed_data.get("focus") or []) + ((feed_data.get("feed") or {}).get("list") or []):
                _add(str(x.get("create_time") or ""), "新浪7x24", str(x.get("rich_text") or ""))
        except Exception as exc:
            log.debug("Crisis Sina 7x24 failed: %s", exc)

    hits.sort(key=lambda x: x["ts"], reverse=True)
    return hits[:limit]


def _load_position_and_prev_bar(code: str, ops: OpsDB, now: datetime) -> tuple[dict[str, Any] | None, float]:
    pos_df = ops.query_df(
        "SELECT code, name, entry_price, shares, entry_date, review_note FROM positions WHERE code = ? AND status = 'OPEN' LIMIT 1",
        (code,),
    )
    pos = pos_df.iloc[0].to_dict() if not pos_df.empty else None
    prev_amt_yi = 0.0
    try:
        wh = DuckDBWarehouse()
        if wh.has_table("daily_bars"):
            today = now.strftime("%Y-%m-%d")
            b = wh.query(
                "SELECT trade_date, amount FROM daily_bars WHERE code = ? AND trade_date < ? ORDER BY trade_date DESC LIMIT 1",
                [code, today],
            )
            if not b.empty:
                prev_amt_yi = round(float(b["amount"].iloc[0] or 0.0) / 1e8, 3)
    except Exception:
        pass
    return pos, prev_amt_yi


def build_crisis_action_guidance(
    q: dict[str, Any],
    seal: dict[str, Any],
    peer_quotes: dict[str, dict[str, Any]],
    peer_seals: dict[str, dict[str, Any]],
    pos: dict[str, Any] | None,
    prev_amt_yi: float,
    hk_quotes: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Generate blunt, stage-specific operational guidance for a crisis/limit-down position."""
    phase = seal["phase"]
    is_sealed = seal["is_sealed_down"]
    seal_yi = seal["seal_yi"]
    last_px = float(q.get("last_px") or 0.0)
    vwap_px = float(q.get("vwap_px") or 0.0)
    amt_yi = float(q.get("amount_yi") or 0.0)
    turn_pct = float(q.get("turnover_pct") or 0.0)
    next_ld = seal["next_ld_px"]

    peer_still_sealed = any(ps.get("is_sealed_down") for ps in peer_seals.values())
    peer_opened = bool(peer_seals) and all(not ps.get("is_sealed_down") for ps in peer_seals.values())

    advice: list[str] = []
    if pos:
        ep = float(pos.get("entry_price") or 0.0)
        sh = int(pos.get("shares") or 0)
        if ep > 0 and sh > 0 and last_px > 0:
            pnl_pct = (last_px / ep - 1.0) * 100.0
            pnl_yuan = (last_px - ep) * sh
            nxt_yuan = (next_ld - ep) * sh if next_ld > 0 else 0.0
            advice.append(
                f"- **当前持仓敞口**：`{sh}` 股（成本 `{ep:.3f}`）｜现价 `{last_px:.2f}` 浮亏 **`{pnl_pct:+.2f}%`（约 `{pnl_yuan:+.0f}` 元）**"
                + (f"｜若下一交易日再跌停至 `{next_ld:.2f}`，累计浮亏约 **`{nxt_yuan:+.0f}` 元**" if phase == "CLOSED" and next_ld > 0 else "")
            )

    if phase == "CLOSED":
        ratio_s = f"（为今日全天成交 `{amt_yi:.2f}亿` 的 **`{seal_yi / amt_yi:.2f}x`**）" if amt_yi > 0 and is_sealed else ""
        if is_sealed and seal_yi >= 2.0:
            advice.append(
                f"- **流动性研判**：收盘跌停封单高达 **`{seal_yi:.2f} 亿`**{ratio_s}，且换手仅 `{turn_pct:.2f}%`，恐慌抛盘尚未出清，**次日继续一字跌停或大幅低开概率高**。"
            )
            advice.append(
                "- **次日 09:15 操作预案**：① 若决定止损离场，**09:15:00 集合竞价第一时间按跌停价挂卖单抢时间优先**；"
                "② 紧盯 `09:18 / 09:25` 封单监控——若封单缩至 `<0.5亿` 或出现开板，第一时间按分时承接分批逃生；"
                "③ **绝对禁止追加一分钱补仓赌撬板**。"
            )
        elif is_sealed:
            advice.append(
                f"- **流动性研判**：收盘封单 **`{seal_yi:.2f} 亿`**{ratio_s}，体量中等；次日早盘存在松动或盘中撬板可能，盯紧 `09:18 / 09:25` 封单变化，开板优先视作减仓/止损逃生窗口，**禁止补仓**。"
            )
        else:
            advice.append(
                "- **流动性研判**：当前未封死跌停，已有流动退出通道；次日开盘若弱于分时均线或反抽无力，优先执行止损降敞口，**严禁补仓**。"
            )
    elif phase in ("AUCTION", "OPEN_SETTLED"):
        if is_sealed and seal_yi >= 2.0:
            advice.append(
                f"- **竞价研判（重度封死）**：当前跌停卖一压单 **`{seal_yi:.2f} 亿`**，开盘大概率继续一字锁死。若决意离场，尽快按跌停价排队抢时间优先；严禁挂高价等反抽，严禁补仓。"
            )
        elif is_sealed and seal_yi >= 0.5:
            advice.append(
                f"- **竞价研判（中度压单）**：当前跌停压单 **`{seal_yi:.2f} 亿`**，较重度封单有所收敛；盯紧 09:20 不可撤单后封单是否继续锐减，盘中一旦撬板即进入逃生窗口。"
            )
        else:
            advice.append(
                "- **竞价研判（封单极薄/已打开）**：当前未形成巨单封死，流动性窗口有望打开！切勿盲目幻想直接 V 型反转，优先在开盘前 15 分钟观察分时均线承接，反抽无力果断分批减仓/清仓。"
            )
    else:
        # INTRADAY / LUNCH
        if is_sealed:
            ratio_prev = f"（vs 昨全天 `{prev_amt_yi:.2f}亿`）" if prev_amt_yi > 0 else ""
            advice.append(
                f"- **盘中研判（跌停封死）**：卖一封单 **`{seal_yi:.2f} 亿`**（`{seal['seal_lots']:,}` 手），已成交 `{amt_yi:.2f} 亿`{ratio_prev}、换手 `{turn_pct:.2f}%`。当前流动性锁死，系统正每 30–60 秒盯盘，**封单骤减 ≥35% 或开板瞬间会秒推飞书**。严禁加仓。"
            )
        else:
            vw_note = ""
            if vwap_px > 0:
                vw_note = f"当前在分时均线 `{vwap_px:.2f}` **上方**" if last_px >= vwap_px else f"当前跌破分时均线 `{vwap_px:.2f}`"
            peer_note = "⚠️ 同系 `002506` 仍封死跌停，警惕诱多回封！" if peer_still_sealed else ("✅ 同系 `002506` 已同步打开跌停。" if peer_opened else "")
            advice.append(
                f"- **盘中研判（🔥 已开板/有流动性！）**：现价 **`{last_px:.2f}`**（`{q['pct']:+.2f}%`），{vw_note}，成交 `{amt_yi:.2f} 亿`、换手 `{turn_pct:.2f}%`。{peer_note}"
            )
            if vwap_px > 0 and last_px < vwap_px or peer_still_sealed:
                advice.append(
                    "- **执行建议（逃生优先）**：弱撬板极易二次回封跌停锁死！建议**趁当前有买盘流动性果断分批/全部离场止损**，保住本金，绝不恋战、绝不补仓。"
                )
            else:
                advice.append(
                    "- **执行建议（分批降敞口）**：放量换手撬板后，可先减仓至少一半把风险敞口降下来；剩余仓位以**分时均线/开板低点**作最后防守线，跌破无条件清仓，严禁回买或加仓。"
                )

    if hk_quotes:
        for hcode, hq in hk_quotes.items():
            badge, level = classify_hk_sentiment(hq)
            if level == "POS":
                hint = "港股先行企稳翻红，情绪边际缓和；若 A 股同步放量开板，可优先借反抽分批减仓降敞口（勿盲目排地板自杀）。"
            elif level == "NEUTRAL":
                hint = "港股跌势趋缓，重点观察 A 股封单是否同步松动与放量换手承接。"
            elif level == "PANIC":
                hint = "港股情绪仍在深跌探底，极易向 A 股传导压制；警惕弱开回封陷阱，开板优先果断逃生，严禁补仓！"
            else:
                hint = "港股仍偏弱承压，A 股反抽持续性受限，冲高优先降仓。"
            advice.append(
                f"- **港股情绪锚研判（`{hcode}.HK` {hq['name']} `{hq['pct']:+.2f}%`｜{badge}）**：{hint}（提示：免费港股接口约 15 分钟延迟，09:15–09:25 关键撤单窗口请同步核对券商 App 实时价）"
            )

    return advice


def build_crisis_status_report(
    code: str = "",
    ops: OpsDB | None = None,
    now: datetime | None = None,
    include_news: bool = True,
) -> tuple[str, str, str]:
    """Build complete real-time crisis cockpit report (title, feishu_color, markdown)."""
    ops = ops or OpsDB()
    now = now or datetime.now()
    targets = get_crisis_targets(ops)
    c = normalize_code(code) if (code or "").strip() else ""
    if not c:
        enabled_codes = [k for k, v in targets.items() if isinstance(v, dict) and v.get("enabled", True)]
        if not enabled_codes:
            return (
                "🛡️ 当前无启用中的专项危机盯盘标的",
                "blue",
                "当前未开启任何黑天鹅/跌停专项盯盘。\n- 发送 `/crisis_on 股票代码`（或 `盯紧 002015`）即可开启专项盘口/公告/快讯监控；\n- 发送 `/crisis_off 股票代码` 可随时关闭。",
            )
        c = enabled_codes[0]
    cfg = targets.get(c) or (dict(_KNOWN_GROUP_PROFILES[c]) if c in _KNOWN_GROUP_PROFILES else {"code": c, "name": c, "peers": [], "keywords": [c], "reason": "专项监控", "enabled": True})
    peers = [normalize_code(p) for p in (cfg.get("peers") or []) if p]
    hk_peers = [normalize_hk_code(p) for p in (cfg.get("hk_peers") or []) if normalize_hk_code(p)]
    keywords = list(cfg.get("keywords") or [cfg.get("name") or c, c])

    ob_map = fetch_orderbook_l1([c] + peers)
    hk_map = fetch_hk_quotes(hk_peers) if hk_peers else {}
    q = ob_map.get(c)
    if not q:
        return (
            f"⚠️ 专项监控暂未拉到盘口 · {c}",
            "orange",
            f"时间 `{now.strftime('%Y-%m-%d %H:%M:%S')}`：暂时无法获取 `{c}` 五档盘口，请稍后重试。",
        )

    seal = analyze_orderbook_seal(q, now)
    peer_quotes = {p: ob_map[p] for p in peers if p in ob_map}
    peer_seals = {p: analyze_orderbook_seal(pq, now) for p, pq in peer_quotes.items()}
    hk_quotes = {hp: hk_map[hp] for hp in hk_peers if hp in hk_map}
    pos, prev_amt_yi = _load_position_and_prev_bar(c, ops, now)

    anns = fetch_crisis_announcements([c] + peers, page_size=8) if include_news else []
    news = fetch_crisis_flash_news(keywords, limit=8) if include_news else []

    nm = q["name"] or cfg.get("name") or c
    status_badge = "🔴 跌停封死" if seal["is_sealed_down"] else "🟢 未封死/可交易"
    color = "red" if seal["is_sealed_down"] else "orange"
    title = f"🛡️ 黑天鹅专项实时监控 · {c} {nm}（{status_badge}）"

    lines: list[str] = [
        f"**时间**：`{now.strftime('%Y-%m-%d %H:%M:%S')}` ｜ **时段**：`{seal['phase']}` ｜ **监控状态**：`{'开启' if cfg.get('enabled', True) else '已关闭'}`",
        f"**触发事由**：{cfg.get('reason') or '专项盯盘'}",
        "",
        "### 一、五档盘口与跌停封单实时监测",
        f"- **主标的 `{c}` {nm}**：现价 **`{q['last_px']:.2f}`**（`{q['pct']:+.2f}%`｜开 `{q['open_px']:.2f}`｜高 `{q['high_px']:.2f}`｜低 `{q['low_px']:.2f}`｜跌停价 `{q['limit_down_px']:.2f}`）",
        f"- **量能换手**：成交 **`{q['amount_yi']:.2f} 亿`**（`{q['vol_lots']:,}` 手）｜换手率 **`{q['turnover_pct']:.2f}%`**"
        + (f"｜分时均线 `{q['vwap_px']:.2f}`" if q["vwap_px"] > 0 else ""),
    ]
    if seal["is_sealed_down"]:
        lines.append(
            f"- **🚨 跌停卖一封单**：**`{seal['seal_lots']:,}` 手 ≈ `{seal['seal_yi']:.2f} 亿元`**（买一 `{seal['bid1_px']:.2f}` / `{seal['bid1_lots']}` 手｜卖五合计 `{seal['sell5_yi']:.2f} 亿`）"
        )
    else:
        lines.append(
            f"- **盘口挂单**：买一 `{seal['bid1_px']:.2f}`（`{seal['bid1_lots']:,}` 手）｜卖一 `{seal['ask1_px']:.2f}`（`{seal['ask1_lots']:,}` 手）｜买五 `{seal['buy5_yi']:.2f}亿` vs 卖五 `{seal['sell5_yi']:.2f}亿`"
        )

    for p, pq in peer_quotes.items():
        ps = peer_seals[p]
        p_stat = f"🔴封死跌停（封单 **`{ps['seal_yi']:.2f}亿`** / `{ps['seal_lots']:,}`手）" if ps["is_sealed_down"] else f"🟢已开板（`{pq['pct']:+.2f}%`）"
        lines.append(
            f"- **同系风向标 `{p}` {pq['name']}**：现价 `{pq['last_px']:.2f}`（`{pq['pct']:+.2f}%`）｜成交 `{pq['amount_yi']:.2f}亿`（换手 `{pq['turnover_pct']:.2f}%`）｜{p_stat}"
        )

    if hk_quotes:
        lines.extend(format_hk_peer_lines(hk_quotes))

    lines.append("")
    lines.append("### 二、后续操作研判与硬纪律")
    lines.extend(build_crisis_action_guidance(q, seal, peer_quotes, peer_seals, pos, prev_amt_yi, hk_quotes=hk_quotes))

    if include_news:
        lines.append("")
        lines.append("### 三、最新实时公告（主标的 + 同系联动）")
        recent_anns = [a for a in anns if a["is_excluded"] == 0][:6] or anns[:6]
        if recent_anns:
            for a in recent_anns:
                ts_s = a["publish_ts"][:16]
                lines.append(f"- `[{ts_s}]` `{a['code']}` {a['tag']}：{a['title']}")
        else:
            lines.append("- 暂未拉取到新增公告。")

        lines.append("")
        lines.append("### 四、7×24 实时舆情快讯（东财 + 新浪）")
        if news:
            for n in news[:5]:
                lines.append(f"- `[{n['ts']}]`（{n['source']}·{n['tag']}）{n['text']}")
        else:
            lines.append(f"- 最新 7×24 滚动快讯池中暂未命中 `{c} {nm}` 相关新增快讯（后台将每 3–5 分钟持续自动扫描，有新消息秒推）。")

    return title, color, "\n".join(lines)


def build_crisis_morning_snippet(
    ops: OpsDB | None = None,
    now: datetime | None = None,
) -> list[str]:
    """Compact 09:26 morning summary lines for all enabled crisis targets (merged into the single morning card)."""
    ops = ops or OpsDB()
    now = now or datetime.now()
    targets = {c: cfg for c, cfg in get_crisis_targets(ops).items() if isinstance(cfg, dict) and cfg.get("enabled", True)}
    if not targets:
        return []
    all_codes: list[str] = []
    all_hk: list[str] = []
    for c, cfg in targets.items():
        all_codes.append(c)
        all_codes.extend(normalize_code(p) for p in (cfg.get("peers") or []) if p)
        all_hk.extend(normalize_hk_code(p) for p in (cfg.get("hk_peers") or []) if normalize_hk_code(p))
    ob_map = fetch_orderbook_l1(all_codes)
    hk_map = fetch_hk_quotes(all_hk) if all_hk else {}
    out: list[str] = ["### 🚨 专项危机标的 09:25 封单速报"]
    for c, cfg in targets.items():
        q = ob_map.get(c)
        nm = (q.get("name") if q else None) or cfg.get("name") or c
        if not q:
            out.append(f"- `{c}` {nm}：暂未拉取到最新五档盘口")
            continue
        seal = analyze_orderbook_seal(q, now)
        if seal["is_sealed_down"]:
            st = f"🔴 跌停封死（卖一封单 **`{seal['seal_yi']:.2f}亿`** / `{seal['seal_lots']:,}`手）"
        else:
            st = f"🟢 未封跌停（现价 `{q['last_px']:.2f}` / `{q['pct']:+.2f}%`）"
        hk_parts = []
        for hp in (cfg.get("hk_peers") or []):
            hp_n = normalize_hk_code(hp)
            hq = hk_map.get(hp_n)
            if hq:
                hk_parts.append(f"`{hp_n}.HK` `{hq['pct']:+.2f}%`")
        hk_s = (" ｜ 港股锚：" + "、".join(hk_parts)) if hk_parts else ""
        out.append(f"- **`{c}` {nm}**：{st}{hk_s}")
    return out


def _load_seen_set(ops: OpsDB, key: str) -> set[str]:
    raw = str(ops.get_setting(key, "") or "").strip()
    if not raw:
        return set()
    try:
        arr = json.loads(raw)
        if isinstance(arr, list):
            return {str(x) for x in arr}
    except Exception:
        pass
    return set()


def _save_seen_set(ops: OpsDB, key: str, items: set[str], max_keep: int = 120) -> None:
    try:
        trimmed = sorted(items)[-max_keep:]
        ops.set_setting(key, json.dumps(trimmed, ensure_ascii=False))
    except Exception:
        pass


def run_crisis_monitor_tick(
    now: datetime | None = None,
    ops: OpsDB | None = None,
    force_poll_news: bool = False,
) -> list[str]:
    """Periodic watchdog tick for active crisis targets (08:00-23:30):
      - Intraday & Auction (09:15-15:02): 30-60s orderbook seal loosening, open-board breakout, re-seal, & scheduled 09:18/09:25/11:30/14:40 briefs
      - Full-day (08:00-23:30): 3-5 min live announcements & 7x24 flash news push on ANY brand-new item!
    """
    global _LAST_NEWS_POLL_TS, _LAST_ANN_POLL_TS
    now = now or datetime.now()
    ops = ops or OpsDB()
    today = now.strftime("%Y-%m-%d")
    hhmm = now.strftime("%H:%M")

    # Active hours: 08:00 - 23:30 (evenings & pre-market included to catch 19:52-style surprise filings!)
    if hhmm < "08:00" or hhmm > "23:30":
        return []

    targets = get_crisis_targets(ops)
    active_targets = {c: cfg for c, cfg in targets.items() if cfg.get("enabled", True)}
    if not active_targets:
        return []

    events: list[str] = []
    now_ts = time.time()
    is_weekday = now.weekday() < 5
    in_market = is_weekday and ("09:15" <= hhmm <= "15:02") and not ("11:33" <= hhmm <= "12:57")
    in_hk_window = is_weekday and ("09:05" <= hhmm <= "16:10") and not ("12:03" <= hhmm <= "12:57")

    def _slot_sent(code: str, tag: str) -> bool:
        return bool(ops.get_setting(f"crisis_sent:{today}:{code}:{tag}", ""))

    def _mark_sent(code: str, tag: str) -> None:
        try:
            ops.set_setting(f"crisis_sent:{today}:{code}:{tag}", now.strftime("%H:%M:%S"))
        except Exception:
            pass

    all_hk_codes: list[str] = []
    for cfg in active_targets.values():
        all_hk_codes.extend(normalize_hk_code(p) for p in (cfg.get("hk_peers") or []) if normalize_hk_code(p))
    hk_map: dict[str, dict[str, Any]] = fetch_hk_quotes(all_hk_codes) if (in_hk_window and all_hk_codes) else {}

    # 1. Intraday & Call Auction Orderbook / Seal-Change Watchdog
    if in_market:
        all_codes: list[str] = []
        for c, cfg in active_targets.items():
            all_codes.append(c)
            all_codes.extend(cfg.get("peers") or [])
        ob_map = fetch_orderbook_l1(all_codes)

        for c, cfg in active_targets.items():
            q = ob_map.get(c)
            if not q:
                continue
            seal = analyze_orderbook_seal(q, now)
            if not seal["is_today_quote"]:
                continue
            peers = [normalize_code(p) for p in (cfg.get("peers") or []) if p]
            hk_peers = [normalize_hk_code(p) for p in (cfg.get("hk_peers") or []) if normalize_hk_code(p)]
            peer_quotes = {p: ob_map[p] for p in peers if p in ob_map}
            peer_seals = {p: analyze_orderbook_seal(pq, now) for p, pq in peer_quotes.items()}
            hk_quotes = {hp: hk_map[hp] for hp in hk_peers if hp in hk_map}
            hk_md_block = ("\n" + "\n".join(format_hk_peer_lines(hk_quotes))) if hk_quotes else ""
            pos, prev_amt_yi = _load_position_and_prev_bar(c, ops, now)
            nm = q["name"] or cfg.get("name") or c

            with _STATE_LOCK:
                # Prune old days
                for k in list(_INTRADAY_STATE.keys()):
                    if k[0] != today:
                        _INTRADAY_STATE.pop(k, None)
                st = _INTRADAY_STATE.setdefault(
                    (today, c),
                    {
                        "was_sealed": None,
                        "peak_seal_yi": 0.0,
                        "last_seal_yi": 0.0,
                    },
                )
                prev_sealed = st["was_sealed"]
                peak_seal = float(st["peak_seal_yi"])

                if seal["is_sealed_down"] and seal["seal_yi"] > peak_seal:
                    peak_seal = seal["seal_yi"]
                    st["peak_seal_yi"] = peak_seal
                st["last_seal_yi"] = seal["seal_yi"]
                st["was_sealed"] = seal["is_sealed_down"]

            # 1a. Pre-match 09:18 auction seal probe ONLY (09:25/11:30/14:40 redundant milestone cards retired in P1;
            # 09:25 seal summary is merged into the single 09:26 morning card by live_guardian._sched_loop!)
            milestone = None
            if "09:18" <= hhmm <= "09:20" and not _slot_sent(c, "AUCTION_0918"):
                milestone = ("AUCTION_0918", f"🔔 09:18 竞价封单初探 · {c} {nm}")

            if milestone:
                m_tag, m_title = milestone
                _, m_color, m_md = build_crisis_status_report(c, ops=ops, now=now, include_news=False)
                if send_feishu_card(m_title, m_md, header_color=m_color):
                    _mark_sent(c, m_tag)
                    events.append(f"{c}:{m_tag}")

            # 1b. Continuous Trading State-Transition Alerts (09:30-15:00)
            if seal["phase"] == "INTRADAY":
                # (i) Limit-Down Opened / Breakout! (Highest Priority!)
                if prev_sealed is True and not seal["is_sealed_down"]:
                    if not _slot_sent(c, "OPENED_LIMIT_DOWN"):
                        guide = "\n".join(build_crisis_action_guidance(q, seal, peer_quotes, peer_seals, pos, prev_amt_yi, hk_quotes=hk_quotes))
                        md = (
                            f"⚡ **跌停板已撬开！流动性窗口已打开！**\n"
                            f"- **现价**：**`{q['last_px']:.2f}`**（`{q['pct']:+.2f}%`｜分时均线 `{q['vwap_px']:.2f}`｜成交 `{q['amount_yi']:.2f}亿`｜换手 `{q['turnover_pct']:.2f}%`）\n"
                            f"- **盘口**：买一 `{seal['bid1_px']:.2f}`（`{seal['bid1_lots']:,}` 手）｜卖一 `{seal['ask1_px']:.2f}`（`{seal['ask1_lots']:,}` 手）{hk_md_block}\n"
                            f"{guide}"
                        )
                        if send_feishu_card(f"🚨 撬板开板预警 · {c} {nm}（流动性已打开）", md, header_color="green"):
                            _mark_sent(c, "OPENED_LIMIT_DOWN")
                            events.append(f"{c}:OPENED_LIMIT_DOWN")

                # (ii) Re-sealed at Limit-Down after opening
                elif prev_sealed is False and seal["is_sealed_down"]:
                    if not _slot_sent(c, "RESEALED_LIMIT_DOWN"):
                        md = (
                            f"🔴 **撬板失败，重新封死跌停 `{q['limit_down_px']:.2f}`！**\n"
                            f"- 当前卖一封单：**`{seal['seal_yi']:.2f} 亿`**（`{seal['seal_lots']:,}` 手）｜累计成交 `{q['amount_yi']:.2f} 亿`（换手 `{q['turnover_pct']:.2f}%`）{hk_md_block}\n"
                            f"- 纪律：流动性再次锁死，严禁挂单抄底补仓，等待下一次放量松动或次日竞价。"
                        )
                        if send_feishu_card(f"🔴 回封跌停警报 · {c} {nm}", md, header_color="red"):
                            _mark_sent(c, "RESEALED_LIMIT_DOWN")
                            events.append(f"{c}:RESEALED_LIMIT_DOWN")

                # (iii) Seal Loosening (>=35% drop from intraday peak and >=0.3亿 drop, OR dropped below 0.5亿)
                elif seal["is_sealed_down"] and peak_seal >= 0.8:
                    drop_ratio = (peak_seal - seal["seal_yi"]) / peak_seal if peak_seal > 0 else 0.0
                    if ((drop_ratio >= 0.35 and (peak_seal - seal["seal_yi"]) >= 0.30) or seal["seal_yi"] <= 0.50) and not _slot_sent(c, "SEAL_LOOSENING"):
                        md = (
                            f"⚡ **跌停封单明显松动/撤单！**\n"
                            f"- 卖一封单由日内峰值 **`{peak_seal:.2f} 亿`** 降至 **`{seal['seal_yi']:.2f} 亿`**（降幅 **`-{drop_ratio*100:.0f}%`**，`{seal['seal_lots']:,}` 手）\n"
                            f"- 当前成交 `{q['amount_yi']:.2f} 亿`｜换手 `{q['turnover_pct']:.2f}%`{hk_md_block}\n"
                            f"- **准备动作**：若继续放量撬开跌停，立刻按“先降敞口、破分时均线清仓、绝不补仓”执行！"
                        )
                        if send_feishu_card(f"⚡ 跌停封单骤减预警 · {c} {nm}", md, header_color="orange"):
                            _mark_sent(c, "SEAL_LOOSENING")
                            events.append(f"{c}:SEAL_LOOSENING")

    # 1c. HK Leading Sentiment Watchdog (09:30-16:10: rebound/plunge breakout + 16:02 HK close preview)
    if in_hk_window and hk_map:
        for c, cfg in active_targets.items():
            hk_peers = [normalize_hk_code(p) for p in (cfg.get("hk_peers") or []) if normalize_hk_code(p)]
            nm = cfg.get("name") or c
            for hp in hk_peers:
                hq = hk_map.get(hp)
                if not hq or not _is_hk_today_quote(hq, now):
                    continue
                hpct = float(hq.get("pct") or 0.0)
                hname = hq.get("name") or f"{hp}.HK"
                h_line = format_hk_peer_lines({hp: hq})[0]

                if "09:30" <= hhmm <= "16:00":
                    if hpct >= 2.0 and not _slot_sent(c, f"HK_REBOUND_{hp}"):
                        md = (
                            f"🟢 **港股同系先行翻红拉升，情绪显著缓和！**\n"
                            f"{h_line}\n"
                            f"- **联动研判（`{c}` {nm}）**：港股无涨跌幅限制，先行止跌反弹往往领先于 A 股封单松动；"
                            f"若 A 股同步出现封单骤减或放量开板，优先借反抽分批减仓降敞口，勿盲目在地板排死卖单。"
                        )
                        if send_feishu_card(f"🟢 港股情绪转暖预警 · {hp}.HK {hname}（联动 {c}）", md, header_color="green"):
                            _mark_sent(c, f"HK_REBOUND_{hp}")
                            events.append(f"{c}:HK_REBOUND_{hp}")
                    elif hpct <= -8.0 and not _slot_sent(c, f"HK_PLUNGE_{hp}"):
                        md = (
                            f"🔴 **港股同系再度深跌恐慌，警惕向 A 股传导！**\n"
                            f"{h_line}\n"
                            f"- **联动研判（`{c}` {nm}）**：港股二次探底说明关联体系整体抛压未尽，A 股即便盘中开板也极易诱多回封，开板优先果断逃生，**严禁补仓**。"
                        )
                        if send_feishu_card(f"🔴 港股再度深跌预警 · {hp}.HK {hname}（联动 {c}）", md, header_color="red"):
                            _mark_sent(c, f"HK_PLUNGE_{hp}")
                            events.append(f"{c}:HK_PLUNGE_{hp}")

                if "16:02" <= hhmm <= "16:10" and not _slot_sent(c, f"HK_CLOSE_1602_{hp}"):
                    badge, level = classify_hk_sentiment(hq)
                    hdr_c = "green" if level == "POS" else ("red" if level == "PANIC" else "wathet")
                    md = (
                        f"**港股已收盘（比 A 股多交易 1 小时），作为次日 `{c}` {nm} 竞价情绪前瞻锚**：\n"
                        f"{h_line}\n"
                        f"- **次日参考**：{badge}；请结合今晚交易所是否新增问询/立案进展公告，制定次日 09:15 挂单与减仓纪律。"
                    )
                    if send_feishu_card(f"🌆 16:02 港股收盘情绪锚 · {hp}.HK {hname}（前瞻 {c}）", md, header_color=hdr_c):
                        _mark_sent(c, f"HK_CLOSE_1602_{hp}")
                        events.append(f"{c}:HK_CLOSE_1602_{hp}")

    # 2. Live Announcements Polling (every 3 min intraday, every 5 min off-hours 08:00-23:30)
    ann_interval = 180.0 if in_market else 300.0
    if force_poll_news or (now_ts - _LAST_ANN_POLL_TS) >= ann_interval:
        _LAST_ANN_POLL_TS = now_ts
        for c, cfg in active_targets.items():
            peers = [normalize_code(p) for p in (cfg.get("peers") or []) if p]
            anns = fetch_crisis_announcements([c] + peers, page_size=12)
            if not anns:
                continue
            seen_key = f"crisis_seen_ann:{c}"
            seen = _load_seen_set(ops, seen_key)
            all_ids = {a["ann_id"] for a in anns if a["ann_id"]}
            if not seen:
                # First run: establish baseline without spamming historical filings
                _save_seen_set(ops, seen_key, all_ids)
                continue
            new_anns = [a for a in anns if a["ann_id"] and a["ann_id"] not in seen]
            if new_anns:
                _save_seen_set(ops, seen_key, seen | all_ids)
                # Filter out pure procedural attachments unless severe
                meaningful = [a for a in new_anns if a["is_excluded"] == 0 or a["severity"] == "HIGH"] or new_anns
                has_high = any(a["severity"] == "HIGH" for a in meaningful)
                has_pos = any(a["severity"] == "POS" for a in meaningful)
                hdr_color = "red" if has_high else ("green" if has_pos else "blue")
                nm = cfg.get("name") or c
                md_lines = [
                    f"**监测到 `{len(meaningful)}` 条实时新公告（{now.strftime('%H:%M:%S')}）**：",
                ]
                for a in meaningful[:6]:
                    md_lines.append(f"- `[{a['publish_ts'][:16]}]` `{a['code']}` {a['tag']}：**{a['title']}**")
                if has_high:
                    md_lines.append("\n🚨 **风控定性**：新增公告含负面/监管关键词，警惕利空发酵与次日继续流动性锁死，**严禁补仓**。")
                elif has_pos:
                    md_lines.append("\n💡 **风控定性**：新增公告含缓和/对冲字眼，需结合次日竞价封单与开板放量验证，不可盲目抢跑加仓。")
                else:
                    md_lines.append("\n📌 **风控定性**：程序性/常规信息披露，暂不改变原止损与逃生纪律。")
                if send_feishu_card(f"📢 专项监控新公告 · {c} {nm}", "\n".join(md_lines), header_color=hdr_color):
                    events.append(f"{c}:NEW_ANN({len(meaningful)})")

    # 3. Live 7x24 Financial Flash News Polling (every 3 min intraday, every 5 min off-hours)
    news_interval = 180.0 if in_market else 300.0
    if force_poll_news or (now_ts - _LAST_NEWS_POLL_TS) >= news_interval:
        _LAST_NEWS_POLL_TS = now_ts
        for c, cfg in active_targets.items():
            kws = list(cfg.get("keywords") or [cfg.get("name") or c, c])
            news = fetch_crisis_flash_news(kws, limit=12)
            if not news:
                continue
            seen_key = f"crisis_seen_news:{c}"
            seen = _load_seen_set(ops, seen_key)
            all_ids = {n["id"] for n in news if n["id"]}
            if not seen:
                _save_seen_set(ops, seen_key, all_ids)
                continue
            new_items = [n for n in news if n["id"] and n["id"] not in seen]
            if new_items:
                _save_seen_set(ops, seen_key, seen | all_ids)
                has_high = any(n["severity"] == "HIGH" for n in new_items)
                hdr_color = "red" if has_high else "wathet"
                nm = cfg.get("name") or c
                md_lines = [f"**监测到 `{len(new_items)}` 条实时 7×24 关联舆情快讯**："]
                for n in new_items[:5]:
                    md_lines.append(f"- `[{n['ts']}]`（{n['source']}·{n['tag']}）{n['text']}")
                md_lines.append(f"\n*回复 `/crisis {c}` 或直接问「{nm}最新情况」，立即拉取五档封单与全景处置研判。*")
                if send_feishu_card(f"📰 专项监控实时舆情 · {c} {nm}", "\n".join(md_lines), header_color=hdr_color):
                    events.append(f"{c}:NEW_NEWS({len(new_items)})")

    return events
