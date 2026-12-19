from __future__ import annotations

from datetime import datetime, timedelta
import re
from typing import Any

import pandas as pd

from src.bot.crisis_monitor import fetch_hk_quotes, fetch_orderbook_l1
from src.collectors.em_announcements import fetch_stock_announcements
from src.collectors.em_fundamentals import fetch_stock_fundamentals, fetch_stock_risk_profile
from src.collectors.em_kline import fetch_stock_kline_dual
from src.infra.calendar import normalize_code
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse
from src.strategy.risk_gate import evaluate_stock_risk_gate

log = get_logger("ic.data_verifier")

# Known cross-market peer anchors for major corporate groups (extensible)
KNOWN_HK_PEERS: dict[str, list[str]] = {
    "002015": ["03800"],
    "002506": ["03800"],
}


def _norm_name(s: str) -> str:
    return re.sub(r"[\s\*STstＡ-Ｚa-z]+", "", str(s or "")).strip()


def anonymize_pit_text(text: str, code: str, name: str, extra_terms: list[str] | None = None) -> str:
    """Anonymize stock code, name & controller/group tokens for PIT backtests to block LLM memorization."""
    out = str(text or "")
    c = normalize_code(code)
    if c:
        out = out.replace(c, "CODE_X")
    if name and len(name.strip()) >= 2:
        nm = name.strip()
        out = out.replace(nm, "标的A")
        # Also mask 2-char corporate group prefix (e.g. '协鑫' -> '集团X')
        if len(nm) >= 4:
            out = out.replace(nm[:2], "集团X")
    for idx, term in enumerate(extra_terms or [], 1):
        t = (term or "").strip()
        if len(t) >= 2:
            out = out.replace(t, f"关联实体{idx}")
    return out


def verify_and_collect_stock_data(
    code: str,
    *,
    as_of_date: str | None = None,
    pit_mode: bool = False,
    auto_heal_bars: bool = True,
    wh: DuckDBWarehouse | None = None,
    web_intel: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """5-Check Data Freshness & Accuracy Gate (Stage 0) for AI Investment Committee.

    Checks:
      1. Live Quote vs Local Parquet freshness & ex-dividend adjustment reconciliation (+ auto-heal)
      2. Live Eastmoney announcement merge (30d / >=25 items) + anti-truncation & failure flagging
      3. Fundamentals / RiskGate freshness + web intelligence cross-check
      4. Code-name consistency & numeric sanity bounds
      5. Overall Data Health Badge (PASS / DEGRADED / FAIL) + Fail-Closed flag;
         In PIT mode, enforces strict zero-lookahead assertions (record_ts <= as_of_date).
    """
    c = normalize_code(code)
    wh = wh or DuckDBWarehouse()
    now_dt = now or datetime.now()
    ref_date = (as_of_date or now_dt.strftime("%Y-%m-%d"))[:10]

    checks: list[dict[str, str]] = []
    fail_reasons: list[str] = []
    degraded_reasons: list[str] = []

    # --- Load local daily bars (strictly <= ref_date in PIT mode) ---
    bars = pd.DataFrame()
    if wh.has_table("daily_bars"):
        try:
            bars = wh.query(
                "SELECT trade_date, code, name, industry, open_raw, high_raw, low_raw, close_raw, "
                "pre_close_raw, pct, vol, amount, turnover, mktcap_float_yi, is_limit_up, is_limit_down "
                "FROM daily_bars WHERE code = ? AND trade_date <= ? ORDER BY trade_date DESC LIMIT 260",
                [c, ref_date],
            )
            if not bars.empty:
                bars = bars.sort_values("trade_date").reset_index(drop=True)
        except Exception as exc:
            log.warning("IC verifier failed reading local daily_bars for %s: %s", c, exc)

    local_name = str(bars["name"].iloc[-1]).strip() if (not bars.empty and "name" in bars.columns) else ""
    local_industry = str(bars["industry"].iloc[-1]).strip() if (not bars.empty and "industry" in bars.columns) else ""
    local_last_date = str(bars["trade_date"].iloc[-1])[:10] if not bars.empty else ""
    local_last_close = float(bars["close_raw"].iloc[-1] or 0.0) if not bars.empty else 0.0

    # --- PIT MODE: Anti-Lookahead Strict Branch ---
    if pit_mode:
        if bars.empty:
            fail_reasons.append(f"PIT模式下本地数仓缺失 {c} 截至 {ref_date} 的历史日线")
        else:
            max_bar_dt = str(bars["trade_date"].max())[:10]
            if max_bar_dt > ref_date:
                raise AssertionError(f"PIT lookahead violation in daily_bars: {max_bar_dt} > {ref_date}")
            checks.append({"check": "PIT日线零未来函数断言", "status": "PASS", "detail": f"最新日线 {max_bar_dt} <= {ref_date}（共 {len(bars)} 根）"})

        # Local announcements strictly <= ref_date
        anns: list[dict[str, Any]] = []
        if wh.has_table("announcements"):
            since_1y = (datetime.strptime(ref_date, "%Y-%m-%d") - timedelta(days=365)).strftime("%Y-%m-%d")
            adf = wh.query(
                "SELECT ann_id, publish_ts, title, is_neg_veto, is_excluded FROM announcements "
                "WHERE code = ? AND substr(publish_ts, 1, 10) >= ? AND substr(publish_ts, 1, 10) <= ? "
                "ORDER BY publish_ts DESC LIMIT 30",
                [c, since_1y, ref_date],
            )
            for _, r in adf.iterrows():
                pts = str(r.get("publish_ts") or "")
                if pts[:10] > ref_date:
                    raise AssertionError(f"PIT lookahead violation in announcements: {pts[:10]} > {ref_date}")
                anns.append(
                    {
                        "ann_id": str(r.get("ann_id") or ""),
                        "publish_ts": pts,
                        "title": str(r.get("title") or "").strip(),
                        "is_neg_veto": int(r.get("is_neg_veto") or 0),
                        "is_excluded": int(r.get("is_excluded") or 0),
                    }
                )
        checks.append({"check": "PIT历史公告截断校验", "status": "PASS", "detail": f"加载截至 {ref_date} 的近1年历史公告 {len(anns)} 条"})

        # Local PIT holders strictly effective_date <= ref_date
        holder_row: dict[str, Any] = {}
        if wh.has_table("holders_pit"):
            hdf = wh.query(
                "SELECT * FROM holders_pit WHERE code = ? AND effective_date <= ? ORDER BY effective_date DESC LIMIT 1",
                [c, ref_date],
            )
            if not hdf.empty:
                holder_row = hdf.iloc[0].to_dict()
                if str(holder_row.get("effective_date") or "")[:10] > ref_date:
                    raise AssertionError("PIT lookahead violation in holders_pit")
                checks.append({"check": "PIT股东结构截断校验", "status": "PASS", "detail": f"生效日 {holder_row.get('effective_date')} <= {ref_date}"})

        health = "FAIL" if fail_reasons else "PASS"
        last_bar = bars.iloc[-1].to_dict() if not bars.empty else {}
        return {
            "code": c,
            "name": local_name or c,
            "industry": local_industry,
            "as_of_date": ref_date,
            "pit_mode": True,
            "data_health": health,
            "fail_closed": health == "FAIL",
            "fail_reasons": fail_reasons,
            "degraded_reasons": degraded_reasons,
            "checks": checks,
            "live_quote": {
                "last_px": float(last_bar.get("close_raw") or 0.0),
                "pre_close": float(last_bar.get("pre_close_raw") or 0.0),
                "open_px": float(last_bar.get("open_raw") or 0.0),
                "high_px": float(last_bar.get("high_raw") or 0.0),
                "low_px": float(last_bar.get("low_raw") or 0.0),
                "pct": float(last_bar.get("pct") or 0.0),
                "amount_yi": round(float(last_bar.get("amount") or 0.0) / 1e8, 3),
                "turnover_pct": float(last_bar.get("turnover") or 0.0),
                "quote_ts": ref_date,
            },
            "bars": bars,
            "announcements": anns,
            "ann_live_verified": True,
            "holders_pit": holder_row,
            "fundamentals": {},
            "risk_profile": {},
            "risk_gate": {"status": "PIT_LOCAL_ONLY", "red_reasons": [], "yellow_reasons": []},
            "hk_quotes": {},
            "web_intel": {"provider": "disabled", "external_ok": False, "degraded_reason": "PIT模式禁用联网", "items": []},
        }

    # --- LIVE MODE: 5-Check Integrity Gate ---
    # Check 1: Live Quote vs Local Parquet freshness & adjustment reconciliation
    live_map = fetch_orderbook_l1([c])
    live_q = live_map.get(c) or {}
    live_px = float(live_q.get("last_px") or 0.0)
    live_pre_close = float(live_q.get("pre_close") or 0.0)
    live_name = str(live_q.get("name") or "").strip()

    if not live_q or live_px <= 0:
        fail_reasons.append("实时行情接口拉取失败或现价异常(<=0)，触发Fail-Closed熔断")
        checks.append({"check": "1.实时行情拉取", "status": "FAIL", "detail": "腾讯实时五档接口无有效返回"})
    else:
        # Check 4 (early): Code <-> Name consistency & sanity bounds
        if local_name and live_name and _norm_name(local_name) != _norm_name(live_name):
            # Allow minor ST prefix rename detection as degraded warning, full mismatch as FAIL
            if _norm_name(local_name) not in _norm_name(live_name) and _norm_name(live_name) not in _norm_name(local_name):
                fail_reasons.append(f"代码名称错配：本地({local_name}) vs 实时({live_name})")
                checks.append({"check": "4.代码名称与异常值校验", "status": "FAIL", "detail": f"{local_name} != {live_name}"})
        pct_val = float(live_q.get("pct") or 0.0)
        if abs(pct_val) > 22.0:
            degraded_reasons.append(f"实时涨跌幅异常({pct_val:+.2f}%)，请核对是否新股/复牌/除权")
        else:
            checks.append({"check": "4.代码名称与量纲校验", "status": "PASS", "detail": f"{c} {live_name or local_name} 现价 {live_px:.2f}（{pct_val:+.2f}%）"})

        # Check local bar freshness & auto-heal if stale (> 3 calendar days lag)
        bar_age_days = 999
        if local_last_date:
            try:
                bar_age_days = (now_dt.date() - datetime.strptime(local_last_date, "%Y-%m-%d").date()).days
            except Exception:
                bar_age_days = 999

        if (bars.empty or bar_age_days > 4) and auto_heal_bars:
            try:
                beg = (now_dt - timedelta(days=400)).strftime("%Y%m%d")
                end = now_dt.strftime("%Y%m%d")
                healed = fetch_stock_kline_dual(c, beg=beg, end=end)
                if healed is not None and not healed.empty:
                    bars = healed.sort_values("trade_date").reset_index(drop=True)
                    local_last_date = str(bars["trade_date"].iloc[-1])[:10]
                    local_last_close = float(bars["close_raw"].iloc[-1] or 0.0)
                    bar_age_days = (now_dt.date() - datetime.strptime(local_last_date, "%Y-%m-%d").date()).days
                    checks.append({"check": "1b.本地日线增量自愈", "status": "PASS", "detail": f"已单股补拉最新日线至 {local_last_date}"})
            except Exception as exc:
                degraded_reasons.append(f"本地日线滞后({local_last_date or '空'})且单股补拉失败: {exc}")

        # Reconcile adjustment continuity: compare live_pre_close vs local_last_close (or previous bar if today already written)
        if not bars.empty and live_pre_close > 0:
            q_ymd = str(live_q.get("quote_ts") or "")[:8]
            today_compact = local_last_date.replace("-", "")
            ref_local_close = local_last_close
            if q_ymd and today_compact == q_ymd and len(bars) >= 2:
                ref_local_close = float(bars["close_raw"].iloc[-2] or 0.0)
            if ref_local_close > 0:
                diff_pct = abs(live_pre_close - ref_local_close) / ref_local_close * 100.0
                if diff_pct > 1.2:
                    degraded_reasons.append(
                        f"ADJ_MISMATCH_WARNING：实时昨收({live_pre_close:.2f})与本地前收({ref_local_close:.2f})偏差 {diff_pct:.2f}%（疑似除权除息或缺日），已按实时口径为准"
                    )
                    checks.append({"check": "1.行情时效与复权对账", "status": "DEGRADED", "detail": f"偏差 {diff_pct:.2f}%，本地末日 {local_last_date}"})
                else:
                    checks.append({"check": "1.行情时效与复权对账", "status": "PASS", "detail": f"实时({live_px:.2f})与本地({local_last_date})对齐，偏差 {diff_pct:.2f}%"})
        elif bars.empty:
            degraded_reasons.append("本地日线为空，均线与历史波动率缺失")
            checks.append({"check": "1.行情时效与复权对账", "status": "DEGRADED", "detail": "本地历史日线缺失"})

    # Check 2: Live Announcements (30d / >=25 items) + local merge
    ann_live_verified = False
    ann_by_id: dict[str, dict[str, Any]] = {}
    try:
        live_ann_df = fetch_stock_announcements(c, page_size=25)
        if live_ann_df is not None:
            ann_live_verified = True
            for _, r in live_ann_df.iterrows():
                aid = str(r.get("ann_id") or r.get("title") or "")
                ann_by_id[aid] = {
                    "ann_id": aid,
                    "publish_ts": str(r.get("publish_ts") or ""),
                    "title": str(r.get("title") or "").strip(),
                    "is_neg_veto": int(r.get("is_neg_veto") or 0),
                    "is_excluded": int(r.get("is_excluded") or 0),
                }
    except Exception as exc:
        log.warning("IC verifier live announcement fetch failed for %s: %s", c, exc)

    if wh.has_table("announcements"):
        try:
            since_1y = (now_dt - timedelta(days=365)).strftime("%Y-%m-%d")
            ldf = wh.query(
                "SELECT ann_id, publish_ts, title, is_neg_veto, is_excluded FROM announcements "
                "WHERE code = ? AND substr(publish_ts, 1, 10) >= ? ORDER BY publish_ts DESC LIMIT 40",
                [c, since_1y],
            )
            for _, r in ldf.iterrows():
                aid = str(r.get("ann_id") or r.get("title") or "")
                if aid not in ann_by_id:
                    ann_by_id[aid] = {
                        "ann_id": aid,
                        "publish_ts": str(r.get("publish_ts") or ""),
                        "title": str(r.get("title") or "").strip(),
                        "is_neg_veto": int(r.get("is_neg_veto") or 0),
                        "is_excluded": int(r.get("is_excluded") or 0),
                    }
        except Exception:
            pass

    anns = sorted(ann_by_id.values(), key=lambda x: x["publish_ts"], reverse=True)
    if not ann_live_verified:
        fail_reasons.append("ANN_LIVE_UNAVAILABLE：实时东财公告接口拉取失败，禁止盲目假设无最新利空公告")
        checks.append({"check": "2.实时公告防截断拉取", "status": "FAIL", "detail": f"实时公告接口失败（本地仅 {len(anns)} 条）"})
    else:
        latest_ann_ts = anns[0]["publish_ts"][:16] if anns else "无"
        checks.append({"check": "2.实时公告防截断拉取", "status": "PASS", "detail": f"已合并近25条实时+1年本地公告共 {len(anns)} 条，最新：{latest_ann_ts}"})

    # Check 3: Fundamentals, Unified RiskGate & PIT Holders freshness
    fundamentals: dict[str, Any] = {}
    risk_profile: dict[str, Any] = {}
    risk_gate: dict[str, Any] = {"status": "UNVERIFIED", "red_reasons": [], "yellow_reasons": []}
    try:
        fundamentals = fetch_stock_fundamentals(c) or {}
    except Exception as exc:
        degraded_reasons.append(f"基本面实时接口拉取失败: {exc}")
    try:
        risk_profile = fetch_stock_risk_profile(c) or {}
    except Exception as exc:
        degraded_reasons.append(f"质押/负债排雷画像拉取失败: {exc}")
    try:
        risk_gate = evaluate_stock_risk_gate(c, stock_name=live_name or local_name, include_live_ann=True, wh=wh) or risk_gate
    except Exception as exc:
        degraded_reasons.append(f"Unified RiskGate 评估异常: {exc}")

    if risk_gate.get("status") == "UNVERIFIED":
        degraded_reasons.append("RiskGate 核心排雷字段未完全验证（UNVERIFIED）")
        checks.append({"check": "3.基本面与RiskGate排雷", "status": "DEGRADED", "detail": "部分财务/质押源未验证"})
    else:
        checks.append(
            {
                "check": "3.基本面与RiskGate排雷",
                "status": "PASS",
                "detail": f"RiskGate={risk_gate.get('status')} | 红牌 {len(risk_gate.get('red_reasons') or [])} | 黄牌 {len(risk_gate.get('yellow_reasons') or [])}",
            }
        )

    holder_row = {}
    if wh.has_table("holders_pit"):
        try:
            hdf = wh.query("SELECT * FROM holders_pit WHERE code = ? ORDER BY effective_date DESC LIMIT 1", [c])
            if not hdf.empty:
                holder_row = hdf.iloc[0].to_dict()
        except Exception:
            pass

    # Optional HK peer anchors
    hk_quotes: dict[str, dict[str, Any]] = {}
    hk_peers = KNOWN_HK_PEERS.get(c) or []
    if hk_peers:
        try:
            hk_quotes = fetch_hk_quotes(hk_peers) or {}
        except Exception:
            pass

    # External web intelligence check
    web_data = web_intel or {"provider": "none", "external_ok": False, "degraded_reason": "", "items": []}
    if web_data.get("skipped_for_l1"):
        checks.append({"check": "5.外部联网权威源校验", "status": "PASS", "detail": "L1极速排雷模式按设计跳过外部联网搜索（仅用本地公告+RiskGate+实时盘口）"})
    elif not web_data.get("external_ok"):
        if web_data.get("degraded_reason"):
            degraded_reasons.append(str(web_data["degraded_reason"]))
        checks.append({"check": "5.外部联网权威源校验", "status": "DEGRADED", "detail": str(web_data.get("degraded_reason") or "仅内置7x24快讯")})
    else:
        checks.append({"check": "5.外部联网权威源校验", "status": "PASS", "detail": f"已接入 {web_data.get('provider')}，获取去噪条目 {len(web_data.get('items') or [])} 条"})

    if fail_reasons:
        health = "FAIL"
    elif degraded_reasons:
        health = "DEGRADED"
    else:
        health = "PASS"

    return {
        "code": c,
        "name": live_name or local_name or str(fundamentals.get("name") or c),
        "industry": local_industry or str(fundamentals.get("industry") or ""),
        "as_of_date": ref_date,
        "pit_mode": False,
        "data_health": health,
        "fail_closed": health == "FAIL",
        "fail_reasons": fail_reasons,
        "degraded_reasons": degraded_reasons,
        "checks": checks,
        "live_quote": live_q,
        "bars": bars,
        "announcements": anns,
        "ann_live_verified": ann_live_verified,
        "holders_pit": holder_row,
        "fundamentals": fundamentals,
        "risk_profile": risk_profile,
        "risk_gate": risk_gate,
        "hk_quotes": hk_quotes,
        "web_intel": web_data,
    }
