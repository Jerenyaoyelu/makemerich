from __future__ import annotations

import threading
import time
from typing import Any

from src.infra.calendar import em_secid, normalize_code
from src.infra.http_client import build_session, request_with_retry
from src.infra.logger import get_logger

log = get_logger("collectors.em_fundamentals")

_CACHE_LOCK = threading.Lock()
_FUND_CACHE: dict[str, tuple[float, float, dict[str, Any]]] = {}  # code -> (ts, ttl, data)
_FLOW_CACHE: dict[str, tuple[float, float, dict[str, Any]]] = {}
_FLOW_LAST_GOOD: dict[str, tuple[float, dict[str, Any]]] = {}  # stale-on-error fallback
_LHB_CACHE: dict[str, tuple[float, float, dict[str, Any]]] = {}
_RISK_CACHE: dict[str, tuple[float, float, dict[str, Any]]] = {}
_EM_VAL_COOLDOWN_UNTIL = 0.0
_EM_VAL_FAIL_STREAK = 0
_EM_FLOW_COOLDOWN_UNTIL = 0.0
_EM_FLOW_FAIL_STREAK = 0
_EM_BACKOFF_STEPS = (300.0, 900.0, 1800.0)


def _sina_symbol(code: str) -> str:
    c = normalize_code(code)
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("0", "2", "3")):
        return f"sz{c}"
    return f"bj{c}"


def _fetch_sina_capital_flow(code: str, days: int = 5) -> dict[str, Any]:
    """Reliable Sina Finance historical main/super-large capital flow fallback when Eastmoney push2his disconnects."""
    c = normalize_code(code)
    out: dict[str, Any] = {"code": c, "days": [], "sum_main_yi": 0.0, "sum_super_yi": 0.0, "source": "sina_fallback"}
    try:
        with build_session() as s:
            r = request_with_retry(
                s,
                "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_lscjfb",
                params={
                    "page": 1,
                    "num": max(5, int(days)),
                    "sort": "opendate",
                    "asc": 0,
                    "daima": _sina_symbol(c),
                },
                max_retries=2,
                timeout=6,
            ).json()
        if not isinstance(r, list) or not r:
            return out
        parsed: list[dict[str, Any]] = []
        for row in reversed(r[: int(days)]):
            if not isinstance(row, dict) or not row.get("opendate"):
                continue
            r0_net = float(row.get("r0_net") or 0.0) / 1e8  # 特大单净流入(亿)
            r1_net = float(row.get("r1_net") or 0.0) / 1e8  # 大单净流入(亿)
            net_amt = float(row.get("netamount") or 0.0) / 1e8
            main_yi = net_amt if abs(net_amt) > 1e-6 else (r0_net + r1_net)
            ratio_pct = float(row.get("ratioamount") or 0.0) * 100.0
            close_px = float(row.get("trade") or 0.0)
            chg_pct = float(row.get("changeratio") or 0.0) * 100.0
            parsed.append(
                {
                    "date": str(row.get("opendate"))[:10],
                    "main_yi": main_yi,
                    "super_yi": r0_net,
                    "large_yi": r1_net,
                    "main_ratio_pct": ratio_pct,
                    "close": close_px,
                    "pct": chg_pct,
                }
            )
        out["days"] = parsed
        out["sum_main_yi"] = sum(x["main_yi"] for x in parsed)
        out["sum_super_yi"] = sum(x["super_yi"] for x in parsed)
    except Exception as exc:
        log.warning("Sina capital flow fallback failed for %s: %s", c, exc)
    return out


def _secid(code: str) -> str:
    return em_secid(normalize_code(code))


def _safe_num(val: Any, div: float = 1.0) -> float | None:
    if val is None or val == "-" or val == "":
        return None
    try:
        return float(val) / div
    except Exception:
        return None


def classify_lhb_seat(seat_name: str) -> str:
    """Tag A-share LHB operating department into actionable capital archetypes."""
    s = (seat_name or "").strip()
    if "机构专用" in s:
        return "🏛️机构"
    if "沪股通" in s or "深股通" in s:
        return "🌐北向"
    if "东方财富" in s and "拉萨" in s:
        return "🐑拉萨散户团"
    if any(
        k in s
        for k in (
            "华鑫证券",
            "瑞银证券",
            "摩根大通",
            "高盛",
            "麦格理",
            "中国国际金融上海分公司",
            "量化",
        )
    ):
        return "🤖量化/外资高频"
    if any(
        k in s
        for k in (
            "呼家楼",
            "陈小群",
            "六一中路",
            "溧阳路",
            "桑田路",
            "章盟主",
            "方新侠",
            "消闲派",
            "作手新一",
            "南京太平南路",
            "宁波桑田路",
            "上海溧阳路",
            "北京呼家楼",
            "国泰君安南京太平南路",
            "中信证券上海溧阳路",
            "中信建投北京朝外大街",
            "国盛证券宁波桑田路",
            "银河证券北京中关村",
            "兴业证券厦门湖里大道",
            "招商证券福州六一中路",
        )
    ):
        return "🐉知名游资"
    return "💼游资/营业部"


def _tx_symbol(code: str) -> str:
    c = normalize_code(code)
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("0", "2", "3")):
        return f"sz{c}"
    return f"bj{c}"


def _fetch_tencent_valuation_fallback(code: str, session) -> dict[str, Any]:
    """Fast Tencent qt.gtimg.cn fallback for valuation fields when Eastmoney push2 drops."""
    try:
        resp = request_with_retry(
            session,
            f"https://qt.gtimg.cn/q={_tx_symbol(code)}",
            timeout=5,
            max_retries=1,
            encoding="gbk",
        )
        if '="' not in resp.text:
            return {}
        body = resp.text.split('="', 1)[1].rstrip('";\r\n')
        p = body.split("~")
        if len(p) < 47:
            return {}
        return {
            "name": str(p[1] or "").strip(),
            "price": _safe_num(p[3]),
            "turnover_pct": _safe_num(p[38]),
            "pe_dyn": _safe_num(p[39]),
            "float_mktcap_yi": _safe_num(p[44]),
            "total_mktcap_yi": _safe_num(p[45]),
            "pb": _safe_num(p[46]),
            "roe_pct": None,
            "revenue_yi": None,
            "rev_yoy_pct": None,
            "profit_yoy_pct": None,
            "gross_margin_pct": None,
            "net_margin_pct": None,
            "debt_ratio_pct": None,
        }
    except Exception as exc:
        log.warning("Tencent valuation fallback failed for %s: %s", code, exc)
        return {}


def _build_red_flags(val: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if val.get("pe_dyn") is not None and val["pe_dyn"] < 0:
        flags.append("动态PE为负（业绩亏损）")
    elif val.get("pe_dyn") is not None and val["pe_dyn"] > 100:
        flags.append(f"动态PE偏高({val['pe_dyn']:.1f}x，估值透支风险)")
    if val.get("debt_ratio_pct") is not None and val["debt_ratio_pct"] > 75:
        flags.append(f"资产负债率偏高({val['debt_ratio_pct']:.1f}%)")
    if val.get("profit_yoy_pct") is not None and val["profit_yoy_pct"] < -25:
        flags.append(f"归母净利同比大幅下滑({val['profit_yoy_pct']:+.1f}%)")
    if val.get("rev_yoy_pct") is not None and val["rev_yoy_pct"] < -15:
        flags.append(f"营收同比明显萎缩({val['rev_yoy_pct']:+.1f}%)")
    return flags


def fetch_stock_fundamentals(code: str, ttl_sec: float = 600.0) -> dict[str, Any]:
    """Fetch live valuation + latest 4 quarters financial performance & red flags from Eastmoney (with Tencent fallback)."""
    c = normalize_code(code)
    now = time.time()
    with _CACHE_LOCK:
        hit = _FUND_CACHE.get(c)
        if hit and now - hit[0] < hit[1]:
            return hit[2]

    global _EM_VAL_COOLDOWN_UNTIL, _EM_VAL_FAIL_STREAK
    out: dict[str, Any] = {"code": c, "valuation": {}, "quarters": [], "red_flags": []}
    with _CACHE_LOCK:
        val_in_cooldown = now < _EM_VAL_COOLDOWN_UNTIL
    with build_session() as s:
        if val_in_cooldown:
            tx_val = _fetch_tencent_valuation_fallback(c, s)
            if tx_val:
                out["valuation"] = tx_val
        else:
            try:
                r1 = request_with_retry(
                    s,
                    "https://push2.eastmoney.com/api/qt/stock/get",
                    params={
                        "secid": _secid(c),
                        "fields": "f57,f58,f43,f116,f117,f162,f167,f168,f170,f173,f183,f184,f185,f186,f187,f188",
                    },
                    max_retries=2,
                    timeout=8,
                ).json()
                d = r1.get("data") or {}
                if d:
                    val = {
                        "name": str(d.get("f58") or "").strip(),
                        "price": _safe_num(d.get("f43"), 100.0),
                        "total_mktcap_yi": _safe_num(d.get("f116"), 1e8),
                        "float_mktcap_yi": _safe_num(d.get("f117"), 1e8),
                        "pe_dyn": _safe_num(d.get("f162"), 100.0),
                        "pb": _safe_num(d.get("f167"), 100.0),
                        "turnover_pct": _safe_num(d.get("f168"), 100.0),
                        "roe_pct": _safe_num(d.get("f173"), 1.0),
                        "revenue_yi": _safe_num(d.get("f183"), 1e8),
                        "rev_yoy_pct": _safe_num(d.get("f184"), 1.0),
                        "profit_yoy_pct": _safe_num(d.get("f185"), 1.0),
                        "gross_margin_pct": _safe_num(d.get("f186"), 1.0),
                        "net_margin_pct": _safe_num(d.get("f187"), 1.0),
                        "debt_ratio_pct": _safe_num(d.get("f188"), 1.0),
                    }
                    out["valuation"] = val
                    with _CACHE_LOCK:
                        _EM_VAL_FAIL_STREAK = 0
            except Exception as exc:
                with _CACHE_LOCK:
                    _EM_VAL_FAIL_STREAK += 1
                    cd_sec = _EM_BACKOFF_STEPS[min(_EM_VAL_FAIL_STREAK - 1, len(_EM_BACKOFF_STEPS) - 1)]
                    _EM_VAL_COOLDOWN_UNTIL = time.time() + cd_sec
                log.warning(
                    "Valuation fetch failed for %s: %s; trying Tencent fallback (%ds backoff, streak=%d)",
                    c,
                    exc,
                    int(cd_sec),
                    _EM_VAL_FAIL_STREAK,
                )
                tx_val = _fetch_tencent_valuation_fallback(c, s)
                if tx_val:
                    out["valuation"] = tx_val

        try:
            r2 = request_with_retry(
                s,
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                params={
                    "reportName": "RPT_LICO_FN_CPD",
                    "columns": "SECURITY_CODE,REPORTDATE,BASIC_EPS,TOTAL_OPERATE_INCOME,YSTZ,PARENT_NETPROFIT,SJLTZ,WEIGHTAVG_ROE,XSMLL,BPS",
                    "pageNumber": 1,
                    "pageSize": 4,
                    "sortColumns": "REPORTDATE",
                    "sortTypes": "-1",
                    "filter": f'(SECURITY_CODE="{c}")',
                },
                max_retries=2,
                timeout=8,
            ).json()
            rows = (r2.get("result") or {}).get("data") or []
            for row in rows:
                out["quarters"].append(
                    {
                        "report_date": str(row.get("REPORTDATE") or "")[:10],
                        "eps": _safe_num(row.get("BASIC_EPS")),
                        "rev_yi": _safe_num(row.get("TOTAL_OPERATE_INCOME"), 1e8),
                        "rev_yoy": _safe_num(row.get("YSTZ")),
                        "net_profit_yi": _safe_num(row.get("PARENT_NETPROFIT"), 1e8),
                        "profit_yoy": _safe_num(row.get("SJLTZ")),
                        "roe": _safe_num(row.get("WEIGHTAVG_ROE")),
                        "gross_margin": _safe_num(row.get("XSMLL")),
                        "bps": _safe_num(row.get("BPS")),
                    }
                )
        except Exception as exc:
            log.warning("Financial quarters fetch failed for %s: %s", c, exc)

    # Backfill financial ratios from latest quarter report when Eastmoney push2 stock/get fell back to Tencent
    if out["quarters"]:
        q0 = out["quarters"][0]
        val = out["valuation"]
        if val.get("rev_yoy_pct") is None and q0.get("rev_yoy") is not None:
            val["rev_yoy_pct"] = q0["rev_yoy"]
        if val.get("profit_yoy_pct") is None and q0.get("profit_yoy") is not None:
            val["profit_yoy_pct"] = q0["profit_yoy"]
        if val.get("roe_pct") is None and q0.get("roe") is not None:
            val["roe_pct"] = q0["roe"]
        if val.get("gross_margin_pct") is None and q0.get("gross_margin") is not None:
            val["gross_margin_pct"] = q0["gross_margin"]
        if val.get("revenue_yi") is None and q0.get("rev_yi") is not None:
            val["revenue_yi"] = q0["rev_yi"]
    if out["valuation"]:
        out["red_flags"] = _build_red_flags(out["valuation"])

    effective_ttl = ttl_sec if (out["valuation"] or out["quarters"]) else 15.0
    with _CACHE_LOCK:
        if len(_FUND_CACHE) > 500:
            _FUND_CACHE.clear()
        _FUND_CACHE[c] = (now, effective_ttl, out)
    return out


def fetch_capital_flow(code: str, days: int = 5, ttl_sec: float = 180.0) -> dict[str, Any]:
    """Fetch recent N-day main force / super-large / large order net capital flows (Eastmoney primary + Sina fallback)."""
    global _EM_FLOW_COOLDOWN_UNTIL, _EM_FLOW_FAIL_STREAK
    c = normalize_code(code)
    now = time.time()
    cache_key = f"{c}:{days}"
    with _CACHE_LOCK:
        hit = _FLOW_CACHE.get(cache_key)
        if hit and now - hit[0] < hit[1]:
            return hit[2]
        flow_in_cooldown = now < _EM_FLOW_COOLDOWN_UNTIL

    out: dict[str, Any] = {"code": c, "days": [], "sum_main_yi": 0.0, "sum_super_yi": 0.0}
    if flow_in_cooldown:
        sina_out = _fetch_sina_capital_flow(c, days=days)
        if sina_out.get("days"):
            out = sina_out
        else:
            with _CACHE_LOCK:
                last_good = _FLOW_LAST_GOOD.get(cache_key)
                if last_good and (now - last_good[0]) < 43200.0 and last_good[1].get("days"):
                    fb = dict(last_good[1])
                    fb["stale_fallback"] = True
                    return fb
            return out
    else:
        try:
            with build_session() as s:
                r = request_with_retry(
                    s,
                    "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get",
                    params={
                        "secid": _secid(c),
                        "lmt": max(5, int(days)),
                        "klt": 101,
                        "fields1": "f1,f2,f3",
                        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f62,f63",
                    },
                    max_retries=2,
                    timeout=6,
                ).json()
            klines = (r.get("data") or {}).get("klines") or []
            parsed = []
            for line in klines[-int(days) :]:
                parts = str(line).split(",")
                if len(parts) < 10:
                    continue
                main_yi = float(parts[1]) / 1e8
                super_yi = float(parts[5]) / 1e8
                large_yi = float(parts[4]) / 1e8
                main_pct = float(parts[6])
                close_px = float(parts[8])
                chg_pct = float(parts[9])
                parsed.append(
                    {
                        "date": parts[0],
                        "main_yi": main_yi,
                        "super_yi": super_yi,
                        "large_yi": large_yi,
                        "main_ratio_pct": main_pct,
                        "close": close_px,
                        "pct": chg_pct,
                    }
                )
            out["days"] = parsed
            out["sum_main_yi"] = sum(x["main_yi"] for x in parsed)
            out["sum_super_yi"] = sum(x["super_yi"] for x in parsed)
            if parsed:
                out["source"] = "eastmoney"
                with _CACHE_LOCK:
                    _EM_FLOW_FAIL_STREAK = 0
        except Exception as exc:
            with _CACHE_LOCK:
                _EM_FLOW_FAIL_STREAK += 1
                cd_sec = _EM_BACKOFF_STEPS[min(_EM_FLOW_FAIL_STREAK - 1, len(_EM_BACKOFF_STEPS) - 1)]
                _EM_FLOW_COOLDOWN_UNTIL = time.time() + cd_sec
            log.warning(
                "Capital flow fetch failed for %s: %s (%ds backoff, streak=%d); trying Sina fallback...",
                c,
                exc,
                int(cd_sec),
                _EM_FLOW_FAIL_STREAK,
            )
            sina_out = _fetch_sina_capital_flow(c, days=days)
            if sina_out.get("days"):
                out = sina_out
            else:
                # Graceful stale-on-error fallback (within 12h) so transient disconnect doesn't erase known history!
                with _CACHE_LOCK:
                    last_good = _FLOW_LAST_GOOD.get(cache_key)
                    if last_good and (now - last_good[0]) < 43200.0 and last_good[1].get("days"):
                        fb = dict(last_good[1])
                        fb["stale_fallback"] = True
                        return fb

    effective_ttl = ttl_sec if out["days"] else 15.0
    with _CACHE_LOCK:
        if len(_FLOW_CACHE) > 500:
            _FLOW_CACHE.clear()
        _FLOW_CACHE[cache_key] = (now, effective_ttl, out)
        if out["days"]:
            if len(_FLOW_LAST_GOOD) > 500:
                _FLOW_LAST_GOOD.clear()
            _FLOW_LAST_GOOD[cache_key] = (now, out)
    return out


def fetch_stock_lhb_seats(code: str, ttl_sec: float = 300.0) -> dict[str, Any]:
    """Fetch latest Dragon-Tiger List top-5 buy & sell seats with archetype classification."""
    c = normalize_code(code)
    now = time.time()
    with _CACHE_LOCK:
        hit = _LHB_CACHE.get(c)
        if hit and now - hit[0] < hit[1]:
            return hit[2]

    out: dict[str, Any] = {"code": c, "latest_date": "", "buys": [], "sells": [], "seat_summary": ""}
    had_error = False
    with build_session() as s:
        for side, report_name, sort_col in (
            ("buys", "RPT_BILLBOARD_DAILYDETAILSBUY", "TRADE_DATE,BUY"),
            ("sells", "RPT_BILLBOARD_DAILYDETAILSSELL", "TRADE_DATE,SELL"),
        ):
            try:
                r = request_with_retry(
                    s,
                    "https://datacenter-web.eastmoney.com/api/data/v1/get",
                    params={
                        "reportName": report_name,
                        "columns": "TRADE_DATE,SECURITY_CODE,OPERATEDEPT_NAME,BUY,SELL,NET",
                        "pageNumber": 1,
                        "pageSize": 10,
                        "sortColumns": sort_col,
                        "sortTypes": "-1,-1",
                        "filter": f'(SECURITY_CODE="{c}")',
                    },
                    max_retries=2,
                    timeout=8,
                ).json()
                rows = (r.get("result") or {}).get("data") or []
                if not rows:
                    continue
                latest_d = str(rows[0].get("TRADE_DATE") or "")[:10]
                if not out["latest_date"] or latest_d > out["latest_date"]:
                    out["latest_date"] = latest_d
                seen_dept: set[str] = set()
                for row in rows:
                    if str(row.get("TRADE_DATE") or "")[:10] != latest_d:
                        continue
                    dept = str(row.get("OPERATEDEPT_NAME") or "").strip()
                    if dept != "机构专用" and dept in seen_dept:
                        continue
                    seen_dept.add(dept)
                    out[side].append(
                        {
                            "dept": dept,
                            "tag": classify_lhb_seat(dept),
                            "buy_wan": float(row.get("BUY") or 0.0) / 1e4,
                            "sell_wan": float(row.get("SELL") or 0.0) / 1e4,
                            "net_wan": float(row.get("NET") or 0.0) / 1e4,
                        }
                    )
            except Exception as exc:
                had_error = True
                log.warning("LHB %s fetch failed for %s: %s", side, c, exc)

    # Deduplicate same day buys/sells to top 5
    out["buys"] = out["buys"][:5]
    out["sells"] = out["sells"][:5]
    if out["buys"] or out["sells"]:
        buy_tags = [x["tag"] for x in out["buys"]]
        sell_tags = [x["tag"] for x in out["sells"]]
        notes = []
        if sum(1 for t in buy_tags if "拉萨" in t) >= 2:
            notes.append("⚠️买榜出现多家拉萨散户团（筹码散户化预警）")
        if sum(1 for t in buy_tags if "机构" in t) >= 1:
            notes.append("🏛️买榜有机构席位介入")
        if sum(1 for t in sell_tags if "机构" in t) >= 2:
            notes.append("🚨卖榜出现多家机构集中兑现")
        if sum(1 for t in buy_tags if "量化" in t) >= 2:
            notes.append("🤖买榜量化席位占比较高（次日容易高开砸盘一日游）")
        out["seat_summary"] = "；".join(notes) if notes else "常规游资/营业部博弈格局"

    effective_ttl = 15.0 if (had_error and not out["buys"] and not out["sells"]) else ttl_sec
    with _CACHE_LOCK:
        if len(_LHB_CACHE) > 500:
            _LHB_CACHE.clear()
        _LHB_CACHE[c] = (now, effective_ttl, out)
    return out


def fetch_stock_risk_profile(code: str, ttl_sec: float = 600.0) -> dict[str, Any]:
    """Fetch 4-pillar A-share deep risk screening & chip concentration from Eastmoney datacenter:
    1. Deducted net profit (扣非净利), operating cashflow/EPS (净现比), debt ratio, 4-quarter rev continuity
    2. Goodwill / Total Equity ratio (商誉占净资产比)
    3. Equity pledge ratio (股权质押率)
    4. Upcoming 90-day restricted share unlocks (限售股解禁)
    5. Latest shareholder count change (股东户数环比/筹码集中度)
    """
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timedelta

    c = normalize_code(code)
    now = time.time()
    with _CACHE_LOCK:
        hit = _RISK_CACHE.get(c)
        if hit and now - hit[0] < hit[1]:
            return hit[2]

    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    flt = f'(SECURITY_CODE="{c}")'

    def _q(report_name: str, sort_col: str, page_size: int = 4, sort_types: str = "-1") -> list[dict[str, Any]]:
        try:
            with build_session() as s:
                r = request_with_retry(
                    s,
                    url,
                    params={
                        "reportName": report_name,
                        "columns": "ALL",
                        "filter": flt,
                        "pageNumber": 1,
                        "pageSize": page_size,
                        "sortColumns": sort_col,
                        "sortTypes": sort_types,
                    },
                    max_retries=2,
                    timeout=7,
                ).json()
            return list((r.get("result") or {}).get("data") or [])
        except Exception as exc:
            log.warning("Risk profile query %s failed for %s: %s", report_name, c, exc)
            return []

    with ThreadPoolExecutor(max_workers=6) as ex:
        f_fin = ex.submit(_q, "RPT_F10_FINANCE_MAINFINADATA", "REPORT_DATE", 4)
        f_bal = ex.submit(_q, "RPT_DMSK_FN_BALANCE", "REPORT_DATE", 2)
        f_plg = ex.submit(_q, "RPT_CSDC_LIST", "TRADE_DATE", 1)
        f_unl = ex.submit(_q, "RPT_LIFT_STAGE", "FREE_DATE", 5)
        f_hld = ex.submit(_q, "RPT_F10_EH_HOLDERNUM", "END_DATE", 2)
        f_top = ex.submit(_q, "RPT_F10_EH_HOLDERS", "END_DATE,HOLDER_RANK", 10, "-1,1")
        fin_rows = f_fin.result()
        bal_rows = f_bal.result()
        plg_rows = f_plg.result()
        unl_rows = f_unl.result()
        hld_rows = f_hld.result()
        top_rows = f_top.result()

    out: dict[str, Any] = {
        "code": c,
        "report_date": "",
        "koufei_profit_yi": None,
        "koufei_yoy_pct": None,
        "non_recurring_share_pct": None,
        "ocf_per_share": None,
        "eps": None,
        "cash_to_profit_ratio": None,
        "debt_ratio_pct": None,
        "net_margin_pct": None,
        "rev_4q_all_positive": None,
        "rev_3q_all_negative": None,
        "rev_yoy_recent": [],
        "goodwill_yi": None,
        "goodwill_equity_pct": None,
        "pledge_ratio_pct": None,
        "pledge_date": "",
        "ctrl_hold_pct": None,
        "est_ctrl_pledge_pct": None,
        "upcoming_unlocks": [],
        "holder_end_date": "",
        "holder_num": None,
        "holder_ratio_pct": None,
        "holder_focus": "",
        "data_verified": bool(fin_rows or bal_rows or plg_rows or top_rows),
        "risk_flags": [],
    }
    flags: list[str] = []

    # 1. Main financial indicators (deducted profit, OCF/EPS, debt ratio, 4Q revenue continuity)
    if fin_rows:
        r0 = fin_rows[0]
        out["report_date"] = str(r0.get("REPORT_DATE") or "")[:10]
        kf = _safe_num(r0.get("KCFJCXSYJLR"), 1e8)
        kf_yoy = _safe_num(r0.get("KCFJCXSYJLRTZ"), 1.0)
        parent_np = _safe_num(r0.get("PARENTNETPROFIT"), 1e8)
        ocf_ps = _safe_num(r0.get("MGJYXJJE"), 1.0)
        eps = _safe_num(r0.get("EPSJB"), 1.0)
        debt = _safe_num(r0.get("ZCFZL"), 1.0)
        net_m = _safe_num(r0.get("XSJLL"), 1.0)
        out["koufei_profit_yi"] = round(kf, 2) if kf is not None else None
        out["koufei_yoy_pct"] = round(kf_yoy, 1) if kf_yoy is not None else None
        out["ocf_per_share"] = round(ocf_ps, 3) if ocf_ps is not None else None
        out["eps"] = round(eps, 3) if eps is not None else None
        out["debt_ratio_pct"] = round(debt, 1) if debt is not None else None
        out["net_margin_pct"] = round(net_m, 1) if net_m is not None else None

        if parent_np is not None and parent_np > 0 and kf is not None:
            non_rec = ((parent_np - kf) / parent_np) * 100.0
            out["non_recurring_share_pct"] = round(non_rec, 1)
            if non_rec >= 40.0:
                flags.append(f"🚨非经常性损益占归母净利 {non_rec:.1f}%(主业盈利含金量偏弱)")
        if kf is not None and kf < 0:
            flags.append(f"🚨最新期扣非净利润为负({kf:.2f}亿)")
        if ocf_ps is not None and eps is not None and eps > 0:
            c2p = ocf_ps / eps
            out["cash_to_profit_ratio"] = round(c2p, 2)
            if c2p < 0.0:
                flags.append(f"🚨经营现金流为负(净现比{c2p:.2f}，纸面利润无现金支撑)")
            elif c2p < 0.5:
                flags.append(f"⚠️净现比偏低({c2p:.2f}，经营现金流未充分覆盖利润)")
        if debt is not None:
            if debt >= 80.0:
                flags.append(f"🚨资产负债率极高({debt:.1f}%)")
            elif debt >= 75.0:
                flags.append(f"⚠️资产负债率偏高({debt:.1f}%)")

        rev_yoy_list = [_safe_num(r.get("TOTALOPERATEREVETZ"), 1.0) for r in fin_rows[:4]]
        valid_revs = [round(v, 1) for v in rev_yoy_list if v is not None]
        out["rev_yoy_recent"] = valid_revs
        if len(valid_revs) >= 4:
            out["rev_4q_all_positive"] = all(v > 0 for v in valid_revs)
        if len(valid_revs) >= 3:
            rev3_neg = all(v < 0 for v in valid_revs[:3])
            out["rev_3q_all_negative"] = rev3_neg
            if rev3_neg:
                rev_s = "→".join(f"{v:+.1f}%" for v in reversed(valid_revs[:3]))
                flags.append(f"⚠️营收连续3季负增长({rev_s})")

    # 2. Goodwill / Total Equity
    if bal_rows:
        b0 = bal_rows[0]
        gw = _safe_num(b0.get("GOODWILL"), 1e8)
        eq = _safe_num(b0.get("TOTAL_EQUITY"), 1e8)
        if gw is not None and eq is not None and eq > 0:
            gw_pct = (gw / eq) * 100.0
            out["goodwill_yi"] = round(gw, 2)
            out["goodwill_equity_pct"] = round(gw_pct, 1)
            if gw_pct >= 25.0:
                flags.append(f"🚨商誉占净资产 {gw_pct:.1f}%({gw:.1f}亿，警惕年报减值雷)")
        elif eq is not None and eq > 0:
            out["goodwill_yi"] = 0.0
            out["goodwill_equity_pct"] = 0.0

    # 3. Dual-scope Equity Pledge (total shares + estimated controlling shareholder pledge ratio)
    import re as _re

    _PASSIVE_HOLDER_RE = _re.compile(
        r"香港中央结算|证券投资基金|私募|社保|保险|养老|信托计划|资产管理|资管计划|银行股份|"
        r"ETF|指数|证金|中央汇金|全国社保|QFII|UBS|MORGAN|GOLDMAN|JPMORGAN|CITIGROUP|MERRILL|BARCLAYS",
        _re.I,
    )
    ctrl_hold_pct: float | None = None
    if top_rows:
        latest_ed = str(top_rows[0].get("END_DATE") or "")
        latest_top = [r for r in top_rows if str(r.get("END_DATE") or "") == latest_ed]
        corp_ratios: list[float] = []
        non_passive_all: list[float] = []
        for tr in latest_top:
            hname = str(tr.get("HOLDER_NAME") or "").strip()
            hr = _safe_num(tr.get("HOLD_NUM_RATIO"), 1.0)
            if hr is None or hr <= 0 or _PASSIVE_HOLDER_RE.search(hname):
                continue
            non_passive_all.append(hr)
            if hr >= 3.0:
                corp_ratios.append(hr)
        if corp_ratios:
            ctrl_hold_pct = round(min(100.0, sum(corp_ratios)), 2)
        elif non_passive_all:
            ctrl_hold_pct = round(min(100.0, sum(non_passive_all[:3])), 2)
    out["ctrl_hold_pct"] = ctrl_hold_pct

    if plg_rows:
        p0 = plg_rows[0]
        pr = _safe_num(p0.get("PLEDGE_RATIO"), 1.0)
        pd_s = str(p0.get("TRADE_DATE") or "")[:10]
        out["pledge_ratio_pct"] = round(pr, 2) if pr is not None else None
        out["pledge_date"] = pd_s
        est_ctrl: float | None = None
        if pr is not None and ctrl_hold_pct and ctrl_hold_pct > 0:
            est_ctrl = round(min(100.0, (pr / ctrl_hold_pct) * 100.0), 1)
            out["est_ctrl_pledge_pct"] = est_ctrl
        if pr is not None and pr >= 25.0:
            est_s = f"/推算控股股东约{est_ctrl:.1f}%" if est_ctrl is not None else ""
            flags.append(f"🚨总股本质押率过高({pr:.1f}%{est_s}，截至{pd_s})")
        elif est_ctrl is not None and est_ctrl >= 70.0:
            flags.append(f"🚨推算控股股东极高质押(约{est_ctrl:.1f}%｜总股本{pr:.1f}%，截至{pd_s})")
        elif est_ctrl is not None and est_ctrl >= 50.0:
            flags.append(f"⚠️推算控股股东质押偏高(约{est_ctrl:.1f}%｜总股本{pr:.1f}%，截至{pd_s})")
        elif pr is not None and pr >= 15.0:
            est_s = f"/推算控股股东约{est_ctrl:.1f}%" if est_ctrl is not None else ""
            flags.append(f"⚠️总股本质押偏高({pr:.1f}%{est_s}，截至{pd_s})")

    # 4. Upcoming 90-day restricted share unlocks (LIFT_MARKET_CAP is in 万元 -> /1e4 = 亿元; FREE_RATIO is decimal ratio of tradable shares!)
    today_dt = datetime.now()
    today_s = today_dt.strftime("%Y-%m-%d")
    horizon_s = (today_dt + timedelta(days=90)).strftime("%Y-%m-%d")
    upcoming: list[dict[str, Any]] = []
    for ur in unl_rows:
        fd = str(ur.get("FREE_DATE") or "")[:10]
        if today_s <= fd <= horizon_s:
            # Prefer TOTAL_RATIO (ratio to total shares); otherwise FREE_RATIO (decimal ratio to tradable shares, e.g. 2.5086 = 250.9%!)
            tr = _safe_num(ur.get("TOTAL_RATIO"), 1.0)
            fr = _safe_num(ur.get("FREE_RATIO"), 1.0)
            if tr is not None:
                ratio_pct = tr * 100.0
                ratio_scope = "占总股本"
            elif fr is not None:
                ratio_pct = fr * 100.0
                ratio_scope = "占解禁前流通盘"
            else:
                ratio_pct = 0.0
                ratio_scope = "占比"
            # Eastmoney RPT_LIFT_STAGE LIFT_MARKET_CAP is in 万元 (e.g. 375700 = 37.57亿)
            raw_mc = _safe_num(ur.get("LIFT_MARKET_CAP"), 1.0)
            mc_yi = (raw_mc / 1e4) if (raw_mc is not None and raw_mc > 0) else None
            upcoming.append(
                {
                    "free_date": fd,
                    "free_ratio_pct": round(ratio_pct, 2),
                    "ratio_scope": ratio_scope,
                    "market_cap_yi": round(mc_yi, 2) if mc_yi else None,
                }
            )
            if ratio_pct >= 5.0 or (mc_yi is not None and mc_yi >= 10.0):
                mc_s = f"/{mc_yi:.1f}亿" if mc_yi else ""
                flags.append(f"🚨未来90天大额解禁({fd}解禁{ratio_scope}{ratio_pct:.1f}%{mc_s})")
    out["upcoming_unlocks"] = upcoming

    # 5. Latest shareholder count change
    if hld_rows:
        h0 = hld_rows[0]
        out["holder_end_date"] = str(h0.get("END_DATE") or "")[:10]
        hnum = _safe_num(h0.get("HOLDER_TOTAL_NUM"), 1.0) or _safe_num(h0.get("HOLDER_A_NUM"), 1.0)
        hratio = _safe_num(h0.get("TOTAL_NUM_RATIO"), 1.0) or _safe_num(h0.get("HOLDER_ANUM_RATIO"), 1.0)
        out["holder_num"] = int(hnum) if hnum is not None else None
        out["holder_ratio_pct"] = round(hratio, 2) if hratio is not None else None
        out["holder_focus"] = str(h0.get("HOLD_FOCUS") or "").strip()

    out["risk_flags"] = flags
    with _CACHE_LOCK:
        if len(_RISK_CACHE) > 500:
            _RISK_CACHE.clear()
        _RISK_CACHE[c] = (now, ttl_sec, out)
    return out
