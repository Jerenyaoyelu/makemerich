from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import os
import re
from typing import Any
from urllib.parse import urlparse

from src.bot.crisis_monitor import fetch_crisis_flash_news
from src.infra.http_client import build_session
from src.infra.logger import get_logger

try:
    from dotenv import load_dotenv as _load_dotenv

    _load_dotenv(override=False)
except Exception:
    pass

log = get_logger("ic.web_search")

# Authoritative Chinese & global financial domains prioritized for A-share IC research
AUTHORITATIVE_DOMAINS = (
    "cninfo.com.cn",
    "sse.com.cn",
    "szse.cn",
    "csrc.gov.cn",
    "cls.cn",
    "stcn.com",
    "cnstock.com",
    "yicai.com",
    "cs.com.cn",
    "21jingji.com",
    "jiemian.com",
    "thepaper.cn",
    "caixin.com",
    "eastmoney.com",
    "10jqka.com.cn",
    "sina.com.cn",
    "hexun.com",
    "reuters.com",
    "bloomberg.com",
    "hkexnews.hk",
)

# Noisy retail forum / spam UGC / stale static portal / 2nd-hand AI analysis pages strictly excluded
BLOCKED_DOMAINS_OR_PATHS = (
    "guba.eastmoney.com",
    "caifuhao.eastmoney.com",
    "tieba.baidu.com",
    "xueqiu.com/u/",
    "weibo.com",
    "zhihu.com/question",
    "xiaohongshu.com",
    "douyin.com",
    "toutiao.com/w/",
    "baijiahao.baidu.com",
    "tradingagents-cn.com",
    "user.guancha.cn",
    "vip.stock.finance.sina.com.cn",
    "money.finance.sina.com.cn/corp/",
)

_DATE_RE = re.compile(r"(20\d{2})[-/年.](\d{1,2})[-/月.](\d{1,2})")


def _extract_domain(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").lower().lstrip("www.")
    except Exception:
        return ""


def is_blocked_source(url: str) -> bool:
    low = (url or "").lower()
    return any(b in low for b in BLOCKED_DOMAINS_OR_PATHS)


def is_authoritative_source(url: str) -> bool:
    dom = _extract_domain(url)
    return any(dom == d or dom.endswith("." + d) for d in AUTHORITATIVE_DOMAINS)


def parse_publish_date(raw_date: str, text_fallback: str = "") -> str:
    """Extract normalized YYYY-MM-DD publish date from metadata or snippet text."""
    for src in (raw_date or "", text_fallback or ""):
        m = _DATE_RE.search(src)
        if m:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if 2018 <= y <= 2035 and 1 <= mo <= 12 and 1 <= d <= 31:
                return f"{y:04d}-{mo:02d}-{d:02d}"
    return ""


def classify_freshness_tag(pub_date: str, now: datetime | None = None) -> tuple[str, int]:
    """Tag search item freshness: <=30d latest catalyst, 31-90d recent, >90d historical background."""
    if not pub_date:
        return "[时间未明]", 999
    ref = (now or datetime.now()).date()
    try:
        dt = datetime.strptime(pub_date[:10], "%Y-%m-%d").date()
        age_days = max(0, (ref - dt).days)
    except Exception:
        return "[时间未明]", 999
    if age_days <= 30:
        return "[近30天最新催化]", age_days
    if age_days <= 90:
        return "[近期动态]", age_days
    return "[历史旧闻]", age_days


def _search_bocha(query: str, api_key: str, count: int = 6, freshness: str = "oneYear") -> list[dict[str, Any]]:
    with build_session({"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}) as s:
        r = s.post(
            "https://api.bochaai.com/v1/web-search",
            json={"query": query, "freshness": freshness, "summary": True, "count": count},
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
    pages = ((data.get("data") or {}).get("webPages") or {}).get("value") or []
    out: list[dict[str, Any]] = []
    for p in pages:
        out.append(
            {
                "title": str(p.get("name") or "").strip(),
                "url": str(p.get("url") or "").strip(),
                "snippet": str(p.get("summary") or p.get("snippet") or "").strip(),
                "published_at": str(p.get("datePublished") or p.get("dateLastCrawled") or "").strip(),
                "provider": "bocha",
            }
        )
    return out


def _search_tavily(query: str, api_key: str, count: int = 6, time_range: str = "month") -> list[dict[str, Any]]:
    payload: dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "max_results": count,
        "include_answer": False,
    }
    if time_range in ("day", "week", "month", "year"):
        payload["time_range"] = time_range
    with build_session({"Content-Type": "application/json"}) as s:
        r = s.post(
            "https://api.tavily.com/search",
            json=payload,
            timeout=12,
        )
        r.raise_for_status()
        data = r.json()
    out: list[dict[str, Any]] = []
    for p in data.get("results") or []:
        out.append(
            {
                "title": str(p.get("title") or "").strip(),
                "url": str(p.get("url") or "").strip(),
                "snippet": str(p.get("content") or "").strip(),
                "published_at": str(p.get("published_date") or "").strip(),
                "provider": "tavily",
            }
        )
    return out


def _search_serper(query: str, api_key: str, count: int = 6, time_range: str = "month") -> list[dict[str, Any]]:
    tbs_map = {"day": "qdr:d", "week": "qdr:w", "month": "qdr:m", "year": "qdr:y"}
    body: dict[str, Any] = {"q": query, "gl": "cn", "hl": "zh-cn", "num": count}
    if time_range in tbs_map:
        body["tbs"] = tbs_map[time_range]
    with build_session({"X-API-KEY": api_key, "Content-Type": "application/json"}) as s:
        r = s.post(
            "https://google.serper.dev/search",
            json=body,
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
    out: list[dict[str, Any]] = []
    for p in data.get("organic") or []:
        out.append(
            {
                "title": str(p.get("title") or "").strip(),
                "url": str(p.get("link") or "").strip(),
                "snippet": str(p.get("snippet") or "").strip(),
                "published_at": str(p.get("date") or "").strip(),
                "provider": "serper",
            }
        )
    return out


def _clean_and_rank_results(
    raw_items: list[dict[str, Any]],
    *,
    dimension: str,
    now: datetime | None = None,
    max_keep: int = 4,
) -> list[dict[str, Any]]:
    now = now or datetime.now()
    cleaned: list[dict[str, Any]] = []
    seen: set[str] = set()
    for it in raw_items:
        url = str(it.get("url") or "").strip()
        title = str(it.get("title") or "").strip()
        snippet = re.sub(r"\s+", " ", str(it.get("snippet") or "").strip())
        if not title and not snippet:
            continue
        if url and is_blocked_source(url):
            continue
        if any(spam in title or spam in snippet for spam in ("售楼处", "_标签_网易出品", "官方营销中心电话")):
            continue
        dedup_key = hashlib.md5((title[:50] + _extract_domain(url)).encode("utf-8", errors="ignore")).hexdigest()[:12]
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        pub_date = parse_publish_date(str(it.get("published_at") or ""), f"{title} {snippet}")
        freshness_tag, age_days = classify_freshness_tag(pub_date, now=now)
        auth = is_authoritative_source(url)
        score = (100 if auth else 40) - min(age_days, 365) * 0.25
        cleaned.append(
            {
                "dimension": dimension,
                "title": title[:120],
                "snippet": snippet[:280],
                "url": url,
                "domain": _extract_domain(url) or str(it.get("provider") or "web"),
                "authoritative": auth,
                "pub_date": pub_date,
                "freshness_tag": freshness_tag,
                "age_days": age_days,
                "provider": str(it.get("provider") or ""),
                "_rank": score,
            }
        )
    cleaned.sort(key=lambda x: x["_rank"], reverse=True)
    for x in cleaned:
        x.pop("_rank", None)
    return cleaned[:max_keep]


def fetch_stock_web_intelligence(
    code: str,
    name: str,
    *,
    industry: str = "",
    extra_keywords: list[str] | None = None,
    recent_ann_titles: list[str] | None = None,
    now: datetime | None = None,
    allow_external: bool = True,
) -> dict[str, Any]:
    """Fetch 5-dimension external web intelligence (incl. 7-day breaking & announcement drilldown) + 7x24 flash fallback."""
    now = now or datetime.now()
    if not allow_external:
        return {
            "provider": "disabled",
            "external_ok": False,
            "degraded_reason": "PIT历史盲测模式已强制关闭联网搜索",
            "items": [],
        }

    provider = (os.getenv("IC_SEARCH_PROVIDER") or "bocha").strip().lower()
    api_key = (os.getenv("IC_SEARCH_API_KEY") or "").strip()
    if not api_key:
        for prov_name, env_k in (("bocha", "BOCHA_API_KEY"), ("tavily", "TAVILY_API_KEY"), ("serper", "SERPER_API_KEY")):
            val = (os.getenv(env_k) or "").strip()
            if val:
                provider, api_key = prov_name, val
                break

    nm = (name or code).strip()
    ind_hint = f" {industry}" if industry else ""
    ym_str = f"{now.year}年{now.month}月"
    yr_str = str(now.year)

    # Extract concise keywords from latest non-procedural announcement title to drill down into full details!
    ann_hint = ""
    for t in recent_ann_titles or []:
        clean_t = re.sub(r"^[^:：]+[:：]", "", str(t or "")).strip()
        if clean_t and not any(skip in clean_t for skip in ("董事会", "监事会", "股东大会通知", "月报表", "法律意见书")):
            ann_hint = clean_t[:26]
            break

    # Tuple: (dimension, query, time_range_tavily, freshness_bocha)
    queries: list[tuple[str, str, str, str]] = [
        ("近7日重大突发", f"{nm} {code} {ym_str} 最新重大消息 公告 战略投资 增发 合作" + (f" {ann_hint}" if ann_hint else ""), "week", "oneWeek"),
        ("业绩与研报", f"{nm} {code} {yr_str} 财报 扣非净利润 投资收益 毛利率 现金流", "month", "oneMonth"),
        ("主线催化", f"{nm}{ind_hint} {yr_str} 新订单 业务进展 政策催化 算力 产能", "month", "oneMonth"),
        ("排雷与合规", f"{nm} {code} {yr_str} 立案 问询函 财务资助 资金占用 质押 减持 风险", "year", "oneYear"),
    ]
    if ann_hint:
        queries.append(("最新公告穿透", f"{nm} {ann_hint} 金额 价格 认购方 详情 {ym_str}", "week", "oneWeek"))

    all_items: list[dict[str, Any]] = []
    external_ok = False
    degraded_reason = ""

    def _run_one(dim: str, q: str, tr: str, fr: str) -> list[dict[str, Any]]:
        if provider == "bocha":
            raw = _search_bocha(q, api_key, count=6, freshness=fr)
        elif provider == "tavily":
            raw = _search_tavily(q, api_key, count=6, time_range=tr)
        elif provider == "serper":
            raw = _search_serper(q, api_key, count=6, time_range=tr)
        else:
            return []
        return _clean_and_rank_results(raw, dimension=dim, now=now, max_keep=3)

    if api_key and provider in ("bocha", "tavily", "serper"):
        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = {pool.submit(_run_one, dim, q, tr, fr): dim for dim, q, tr, fr in queries}
            for fut in as_completed(futs):
                dim = futs[fut]
                try:
                    items = fut.result()
                    if items:
                        external_ok = True
                        all_items.extend(items)
                except Exception as exc:
                    errors.append(f"{dim}:{exc}")
                    log.warning("IC web search (%s/%s) failed for %s: %s", provider, dim, code, exc)
        if not external_ok:
            degraded_reason = f"外部搜索({provider})调用失败，已降级内置7x24快讯" + (f"（{errors[0][:60]}）" if errors else "")
    else:
        degraded_reason = "未配置 IC_SEARCH_API_KEY，当前使用内置东财/新浪7x24实时快讯降级补齐"

    # Always supplement with built-in zero-cost 7x24 financial flash news (live, zero-delay!)
    kws = list(dict.fromkeys([nm, code] + [k for k in (extra_keywords or []) if k]))
    try:
        flashes = fetch_crisis_flash_news(kws, limit=8)
        for fl in flashes:
            pub_date = parse_publish_date(str(fl.get("ts") or ""))
            ftag, age = classify_freshness_tag(pub_date, now=now)
            all_items.append(
                {
                    "dimension": "7x24实时快讯",
                    "title": f"[{fl.get('source', '快讯')}·{fl.get('tag', '')}] {str(fl.get('text', ''))[:90]}",
                    "snippet": str(fl.get("text") or "")[:260],
                    "url": "",
                    "domain": str(fl.get("source") or "7x24"),
                    "authoritative": True,
                    "pub_date": pub_date or now.strftime("%Y-%m-%d"),
                    "freshness_tag": ftag if pub_date else "[近30天最新催化]",
                    "age_days": age if pub_date else 0,
                    "provider": "builtin_7x24",
                }
            )
    except Exception as exc:
        log.debug("IC builtin 7x24 flash fallback skipped for %s: %s", code, exc)

    # Sort latest & authoritative first
    all_items.sort(key=lambda x: (0 if x.get("authoritative") else 1, int(x.get("age_days", 999))))
    return {
        "provider": provider if external_ok else "builtin_7x24",
        "external_ok": external_ok,
        "degraded_reason": degraded_reason,
        "items": all_items[:16],
    }
