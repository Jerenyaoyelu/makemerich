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
