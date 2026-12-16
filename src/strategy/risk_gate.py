from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import re
import threading
import time
from typing import Any

import pandas as pd

from src.collectors.em_announcements import fetch_stock_announcements
from src.collectors.em_fundamentals import fetch_stock_risk_profile
from src.infra.calendar import normalize_code
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse

log = get_logger("strategy.risk_gate")

_GATE_LOCK = threading.Lock()
_GATE_CACHE: dict[tuple[str, bool, bool], tuple[float, float, dict[str, Any]]] = {}

_SEVERE_GOV_RE = re.compile(
    r"立案调查|立案告知书|行政处罚|违规担保|资金占用|公开谴责|退市风险|终止上市|面值退市"
)
_MODERATE_REG_RE = re.compile(
    r"问询函|关注函|监管工作函|监管函|监管警示|警示函|通报批评|纪律处分|责令改正"
)


def _fetch_announcements_combined(
    code: str,
    include_live_ann: bool = True,
    wh: DuckDBWarehouse | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Combine live Eastmoney announcements (recent 20) with local 1-year warehouse history."""
    c = normalize_code(code)
    rows_by_id: dict[str, dict[str, Any]] = {}
    ann_verified = False

    if include_live_ann:
        try:
            df = fetch_stock_announcements(c, page_size=20)
            if df is not None:
                ann_verified = True
                for _, r in df.iterrows():
                    aid = str(r.get("ann_id") or r.get("title") or "")
                    rows_by_id[aid] = {
                        "ann_id": aid,
                        "publish_ts": str(r.get("publish_ts") or ""),
                        "title": str(r.get("title") or "").strip(),
                        "is_neg_veto": int(r.get("is_neg_veto") or 0),
                    }
        except Exception as exc:
            log.warning("RiskGate live announcement fetch failed for %s: %s", c, exc)

    try:
        db = wh or DuckDBWarehouse()
        if db.has_table("announcements"):
            since_1y = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
            ldf = db.query(
                "SELECT ann_id, publish_ts, title, is_neg_veto FROM announcements "
                "WHERE code = ? AND substr(publish_ts, 1, 10) >= ? ORDER BY publish_ts DESC LIMIT 50",
                [c, since_1y],
            )
            if not ldf.empty:
                ann_verified = True
                for _, r in ldf.iterrows():
                    aid = str(r.get("ann_id") or r.get("title") or "")
                    if aid not in rows_by_id:
                        rows_by_id[aid] = {
                            "ann_id": aid,
                            "publish_ts": str(r.get("publish_ts") or ""),
                            "title": str(r.get("title") or "").strip(),
                            "is_neg_veto": int(r.get("is_neg_veto") or 0),
                        }
    except Exception as exc:
        log.debug("RiskGate local announcement query skipped for %s: %s", c, exc)

    items = sorted(rows_by_id.values(), key=lambda x: x["publish_ts"], reverse=True)
    return items, ann_verified


def evaluate_stock_risk_gate(
    code: str,
    *,
    stock_name: str = "",
    include_live_ann: bool = True,
    include_live_news: bool = False,
    ttl_sec: float = 300.0,
    now: datetime | None = None,
    wh: DuckDBWarehouse | None = None,
) -> dict[str, Any]:
    """Unified RiskGate for ALL short-term & long-term stock screening, radar, X-ray, and Bear Critic.

    Returns status in:
      - 'RED'        : Hard veto (exclude from radar/action card; forbid 🟢)
      - 'YELLOW'     : Elevated risk warning (forbid direct 🟢 without explicit override; strip ✅)
      - 'UNVERIFIED' : Core risk endpoints failed (fail-closed: forbid 🟢!)
      - 'PASS'       : Clean across dual-pledge, financials, 30d negative filings & 1y regulatory history
    """
    c = normalize_code(code)
    now_dt = now or datetime.now()
    ck = (c, bool(include_live_ann), bool(include_live_news))
    now_ts = time.time()
    if ttl_sec > 0:
        with _GATE_LOCK:
            hit = _GATE_CACHE.get(ck)
            if hit and now_ts - hit[0] < hit[1]:
                return hit[2]

    risk = fetch_stock_risk_profile(c) or {}
    anns, ann_verified = _fetch_announcements_combined(c, include_live_ann=include_live_ann, wh=wh)

    red_reasons: list[str] = []
    yellow_reasons: list[str] = []

    pr = risk.get("pledge_ratio_pct")
    est_ctrl = risk.get("est_ctrl_pledge_pct")
    debt = risk.get("debt_ratio_pct")
    gw_pct = risk.get("goodwill_equity_pct")
    kf = risk.get("koufei_profit_yi")
    c2p = risk.get("cash_to_profit_ratio")
    rev3_neg = risk.get("rev_3q_all_negative")
    hnum = risk.get("holder_num")
    hfocus = str(risk.get("holder_focus") or "")
    unlocks = list(risk.get("upcoming_unlocks") or [])

    # 1. Dual-scope equity pledge checks
    if pr is not None and pr >= 25.0:
        est_s = f"/推算控股{est_ctrl:.0f}%" if est_ctrl is not None else ""
        red_reasons.append(f"总股本质押过高({pr:.1f}%{est_s})")
    elif est_ctrl is not None and est_ctrl >= 70.0:
        red_reasons.append(f"推算控股股东极高质押(约{est_ctrl:.1f}%｜总股本{pr:.1f}%)")
    elif est_ctrl is not None and est_ctrl >= 50.0:
        yellow_reasons.append(f"推算控股股东高质押(约{est_ctrl:.1f}%｜总股本{pr:.1f}%)")
    elif pr is not None and pr >= 15.0:
        est_s = f"/推算控股{est_ctrl:.0f}%" if est_ctrl is not None else ""
        yellow_reasons.append(f"总股本质押偏高({pr:.1f}%{est_s})")

    # 2. Financial distress & revenue deterioration checks
    if debt is not None:
        if debt >= 80.0:
            red_reasons.append(f"资产负债率极高({debt:.1f}%)")
        elif debt >= 70.0:
            yellow_reasons.append(f"资产负债率偏高({debt:.1f}%)")
    if gw_pct is not None and gw_pct >= 30.0:
        red_reasons.append(f"商誉占净资产过高({gw_pct:.1f}%)")
    if kf is not None and kf < 0:
        if c2p is not None and c2p < 0:
            red_reasons.append(f"扣非亏损({kf:.2f}亿)+经营现金流为负")
        else:
            yellow_reasons.append(f"最新期扣非亏损({kf:.2f}亿)")
    if rev3_neg is True:
        yellow_reasons.append("营收连续3季负增长")

    # 3. Upcoming 30-day heavy unlock check
    d30_s = (now_dt + timedelta(days=30)).strftime("%Y-%m-%d")
    for u in unlocks:
        if str(u.get("free_date") or "") <= d30_s and float(u.get("free_ratio_pct") or 0.0) >= 10.0:
            red_reasons.append(f"30日内巨额解禁({u['free_date']}:{u['free_ratio_pct']:.1f}%)")
            break

    # 4. Retail extreme dispersion warning (ONLY when institutional ownership is also negligible <3%, so mega-cap blue chips like Moutai aren't false-flagged!)
    if hnum is not None and hnum >= 150000 and "分散" in hfocus:
        inst_pct: float | None = None
        try:
            db_hp = wh or DuckDBWarehouse()
            if db_hp.has_table("holders_pit"):
                hp = db_hp.query(
                    "SELECT inst_ratio_pct FROM holders_pit WHERE code = ? ORDER BY effective_date DESC LIMIT 1",
                    [c],
                )
                if not hp.empty and pd.notna(hp["inst_ratio_pct"].iloc[0]):
                    inst_pct = float(hp["inst_ratio_pct"].iloc[0])
        except Exception:
            inst_pct = None
        if inst_pct is None or inst_pct < 3.0:
            inst_s = f"·机构仅{inst_pct:.1f}%" if inst_pct is not None else ""
            yellow_reasons.append(f"筹码极度散户化({hnum/1e4:.1f}万户{inst_s})")

    # 5. Announcements: 30-day hard negative vetoes + 1-year regulatory/governance history
    cutoff_30d = (now_dt - timedelta(days=30)).strftime("%Y-%m-%d")
    cutoff_180d = (now_dt - timedelta(days=180)).strftime("%Y-%m-%d")
    cutoff_365d = (now_dt - timedelta(days=365)).strftime("%Y-%m-%d")

    neg_30d_titles: list[str] = []
    severe_gov_180d: list[str] = []
    mod_reg_1y: list[str] = []

    for a in anns:
        pdate = str(a.get("publish_ts") or "")[:10]
        title = str(a.get("title") or "")
        is_neg = int(a.get("is_neg_veto") or 0) == 1
        if pdate >= cutoff_30d and (is_neg or _SEVERE_GOV_RE.search(title)):
            neg_30d_titles.append(title)
        if pdate >= cutoff_180d and _SEVERE_GOV_RE.search(title):
            severe_gov_180d.append(title)
        elif pdate >= cutoff_365d and _MODERATE_REG_RE.search(title):
            mod_reg_1y.append(title)

    if neg_30d_titles:
        sample = neg_30d_titles[0].split(":", 1)[-1][:26]
        red_reasons.append(f"近30日负面公告{len(neg_30d_titles)}条({sample})")
    elif severe_gov_180d:
        sample = severe_gov_180d[0].split(":", 1)[-1][:26]
        red_reasons.append(f"近半年重大监管/立案史({sample})")

    if mod_reg_1y:
        yellow_reasons.append(f"近1年监管/问询函{len(mod_reg_1y)}条")

    # 6. Optional live 7x24 flash news black-swan sweep (for X-ray & Bear Critic)
    live_news_hits: list[str] = []
    if include_live_news:
        try:
            from src.bot.crisis_monitor import fetch_crisis_flash_news

            kws = [c]
            if stock_name and len(stock_name.strip()) >= 2:
                kws.append(stock_name.strip())
            flashes = fetch_crisis_flash_news(kws, limit=5)
            for fl in flashes:
                if fl.get("severity") == "HIGH":
                    live_news_hits.append(fl["text"][:40])
            if live_news_hits:
                red_reasons.append(f"7x24突发负面快讯({live_news_hits[0]})")
        except Exception as exc:
            log.debug("RiskGate live flash check skipped for %s: %s", c, exc)

    data_verified = bool(risk.get("data_verified"))
    if red_reasons:
        status = "RED"
    elif not data_verified and not ann_verified:
        status = "UNVERIFIED"
    elif yellow_reasons:
        status = "YELLOW"
    elif not data_verified:
        status = "UNVERIFIED"
    else:
        status = "PASS"

    verified_at = now_dt.strftime("%H:%M")
    plg_disp = (
        f"总质押{pr:.1f}%" + (f"(推算控股约{est_ctrl:.0f}%)" if est_ctrl is not None else "")
        if pr is not None
        else "质押N/A"
    )
    debt_disp = f"负债{debt:.0f}%" if debt is not None else "负债N/A"
    reg_cnt = len(severe_gov_180d) + len(mod_reg_1y)

    if status == "RED":
        badge = "🔴一票否决·禁给🟢"
        reason_s = "；".join((red_reasons + yellow_reasons)[:3])
        one_liner = f"排雷：[{badge}]｜{plg_disp}｜{debt_disp}｜近30日负面{len(neg_30d_titles)}条｜近1年监管{reg_cnt}条｜核验{verified_at}｜硬伤：{reason_s}"
    elif status == "YELLOW":
        badge = "🟡高危警示·禁直接🟢"
        reason_s = "；".join(yellow_reasons[:3])
        one_liner = f"排雷：[{badge}]｜{plg_disp}｜{debt_disp}｜近30日负面0条｜近1年监管{reg_cnt}条｜核验{verified_at}｜警示：{reason_s}"
    elif status == "UNVERIFIED":
        badge = "⚪接口未核验·禁给🟢"
        one_liner = f"排雷：[{badge}]｜排雷接口暂未返回完整数据（核验{verified_at}），按风控保守禁止直接给🟢"
    else:
        badge = "✅通过"
        one_liner = f"排雷：[{badge}]｜{plg_disp}｜{debt_disp}｜近30日负面0条｜近1年监管0条｜核验{verified_at}"

    res = {
        "code": c,
        "status": status,
        "badge": badge,
        "allow_green": status == "PASS",
        "red_reasons": red_reasons,
        "yellow_reasons": yellow_reasons,
        "pledge_ratio_pct": pr,
        "ctrl_hold_pct": risk.get("ctrl_hold_pct"),
        "est_ctrl_pledge_pct": est_ctrl,
        "debt_ratio_pct": debt,
        "rev_3q_all_negative": rev3_neg,
        "neg_ann_30d_cnt": len(neg_30d_titles),
        "reg_hist_1y_cnt": reg_cnt,
        "data_verified": data_verified,
        "ann_verified": ann_verified,
        "verified_at": verified_at,
        "one_liner": one_liner,
    }
    if ttl_sec > 0:
        with _GATE_LOCK:
            if len(_GATE_CACHE) > 600:
                _GATE_CACHE.clear()
            _GATE_CACHE[ck] = (now_ts, ttl_sec, res)
    return res


def batch_evaluate_risk_gate(
    codes: list[str],
    *,
    include_live_ann: bool = True,
    max_workers: int = 6,
) -> dict[str, dict[str, Any]]:
    """Concurrently evaluate Unified RiskGate across a batch of candidate stocks."""
    uniq = list(dict.fromkeys(normalize_code(c) for c in codes if c))
    if not uniq:
        return {}
    out: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(uniq)))) as ex:
        futs = {ex.submit(evaluate_stock_risk_gate, c, include_live_ann=include_live_ann): c for c in uniq}
        for fut, c in futs.items():
            try:
                out[c] = fut.result()
            except Exception as exc:
                log.warning("Batch RiskGate failed for %s: %s", c, exc)
                out[c] = {
                    "code": c,
                    "status": "UNVERIFIED",
                    "badge": "⚪接口未核验·禁给🟢",
                    "allow_green": False,
                    "red_reasons": [],
                    "yellow_reasons": [],
                    "one_liner": "排雷：[⚪接口未核验·禁给🟢]｜并发核验异常",
                }
    return out
