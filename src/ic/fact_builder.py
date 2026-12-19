from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from src.bot.crisis_monitor import format_hk_peer_lines
from src.ic.data_verifier import anonymize_pit_text, verify_and_collect_stock_data
from src.ic.web_search import fetch_stock_web_intelligence
from src.infra.calendar import normalize_code
from src.infra.storage import DuckDBWarehouse, OpsDB


def _get_regime_state(ops: OpsDB, as_of_date: str | None = None) -> tuple[str, str]:
    try:
        if as_of_date:
            df = ops.query_df(
                "SELECT trade_date, state, reason FROM regime_history WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT 1",
                (as_of_date[:10],),
            )
        else:
            df = ops.query_df(
                "SELECT trade_date, state, reason FROM regime_history ORDER BY trade_date DESC LIMIT 1"
            )
        if not df.empty:
            r = df.iloc[0]
            return str(r.get("state") or "UNKNOWN"), str(r.get("reason") or "")
    except Exception:
        pass
    return "UNKNOWN", ""


def compute_technical_profile(bars: pd.DataFrame, live_px: float = 0.0) -> dict[str, Any]:
    """Compute moving averages, drawdowns, volume expansion & pattern tags from daily bars."""
    if bars is None or bars.empty:
        return {"has_bars": False, "pattern_tags": []}

    b = bars.sort_values("trade_date").reset_index(drop=True)
    closes = b["close_raw"].astype(float)
    highs = b["high_raw"].astype(float)
    lows = b["low_raw"].astype(float)
    amts = b["amount"].astype(float) / 1e8  # 亿元
    cur_px = live_px if live_px > 0 else float(closes.iloc[-1])

    def _ma(w: int) -> float:
        return round(float(closes.tail(w).mean()), 2) if len(closes) >= min(w, 5) else 0.0

    ma5, ma10, ma20, ma60, ma120, ma250 = _ma(5), _ma(10), _ma(20), _ma(60), _ma(120), _ma(250)
    hi_60 = float(highs.tail(60).max())
    lo_60 = float(lows.tail(60).min())
    hi_250 = float(highs.tail(250).max())
    lo_250 = float(lows.tail(250).min())
    dd_from_250hi = round((cur_px / hi_250 - 1.0) * 100.0, 2) if hi_250 > 0 else 0.0
    up_from_250lo = round((cur_px / lo_250 - 1.0) * 100.0, 2) if lo_250 > 0 else 0.0

    avg_amt_5 = round(float(amts.tail(5).mean()), 2)
    avg_amt_20 = round(float(amts.tail(20).mean()), 2)
    vol_exp = round(avg_amt_5 / avg_amt_20, 2) if avg_amt_20 > 0 else 1.0
    lu_20 = int(b["is_limit_up"].tail(20).sum()) if "is_limit_up" in b.columns else 0
    ld_20 = int(b["is_limit_down"].tail(20).sum()) if "is_limit_down" in b.columns else 0

    tags: list[str] = []
    if dd_from_250hi <= -35.0:
        tags.append("高位深度回撤")
    if up_from_250lo <= 25.0 and vol_exp >= 1.5:
        tags.append("底部放量启动")
    if ma5 > ma20 > ma60 > 0 and cur_px >= ma20:
        tags.append("多头趋势")
    if ma5 < ma20 < ma60 and cur_px < ma20:
        tags.append("空头破位")
    if ld_20 >= 1:
        tags.append("近期跌停")
    if lu_20 >= 2:
        tags.append("近期连板活跃")

    return {
        "has_bars": True,
        "bar_count": len(b),
        "last_bar_date": str(b["trade_date"].iloc[-1])[:10],
        "ma5": ma5,
        "ma10": ma10,
        "ma20": ma20,
        "ma60": ma60,
        "ma120": ma120,
        "ma250": ma250,
        "hi_60": round(hi_60, 2),
        "lo_60": round(lo_60, 2),
        "hi_250": round(hi_250, 2),
        "lo_250": round(lo_250, 2),
        "dd_from_250hi": dd_from_250hi,
        "up_from_250lo": up_from_250lo,
        "avg_amt_5_yi": avg_amt_5,
        "avg_amt_20_yi": avg_amt_20,
        "vol_exp_5v20": vol_exp,
        "lu_20": lu_20,
        "ld_20": ld_20,
        "pattern_tags": tags,
    }


def build_ic_fact_bundle(
    code: str,
    *,
    as_of_date: str | None = None,
    pit_mode: bool = False,
    enable_web_search: bool = True,
    ops: OpsDB | None = None,
    wh: DuckDBWarehouse | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build verified Stage-0 + Stage-1 unified fact digest for the 5-agent IC debate."""
    ops = ops or OpsDB()
    wh = wh or DuckDBWarehouse()
    now_dt = now or datetime.now()
    c = normalize_code(code)
    ref_date = (as_of_date or now_dt.strftime("%Y-%m-%d"))[:10]

    # Pre-resolve name/industry & latest announcement titles so web search drills down into breaking filings!
    pre_name = c
    pre_ind = ""
    recent_ann_titles: list[str] = []
    if not pit_mode and enable_web_search:
        if wh.has_table("daily_bars"):
            try:
                b0 = wh.query("SELECT name, industry FROM daily_bars WHERE code = ? ORDER BY trade_date DESC LIMIT 1", [c])
                if not b0.empty:
                    pre_name = str(b0["name"].iloc[0] or c).strip()
                    pre_ind = str(b0["industry"].iloc[0] or "").strip()
            except Exception:
                pass
        try:
            from src.collectors.em_announcements import fetch_stock_announcements

            adf0 = fetch_stock_announcements(c, page_size=6)
            if adf0 is not None and not adf0.empty:
                recent_ann_titles = [str(x).strip() for x in adf0["title"].head(6).tolist() if str(x).strip()]
        except Exception:
            pass

    if not enable_web_search and not pit_mode:
        # L1 fast pre-screen intentionally skips 5-way Tavily external web search to save quota & stay <5s
        web_intel = {
            "provider": "l1_fast_skip",
            "external_ok": True,
            "skipped_for_l1": True,
            "degraded_reason": "",
            "items": [],
        }
    else:
        web_intel = fetch_stock_web_intelligence(
            c,
            pre_name,
            industry=pre_ind,
            recent_ann_titles=recent_ann_titles,
            now=now_dt,
            allow_external=not pit_mode,
        )

    verified = verify_and_collect_stock_data(
        c,
        as_of_date=ref_date,
        pit_mode=pit_mode,
        auto_heal_bars=not pit_mode,
        wh=wh,
        web_intel=web_intel,
        now=now_dt,
    )

    lq = verified.get("live_quote") or {}
    cur_px = float(lq.get("last_px") or 0.0)
    tech = compute_technical_profile(verified.get("bars"), live_px=cur_px)
    regime_state, regime_reason = _get_regime_state(ops, as_of_date=ref_date if pit_mode else None)

    nm = str(verified.get("name") or c)
    ind = str(verified.get("industry") or "")
    health = str(verified.get("data_health") or "DEGRADED")
    health_badge = {"PASS": "🟢 PASS（全源实时校验通过）", "DEGRADED": "🟡 DEGRADED（部分源降级，注意缺口）", "FAIL": "🔴 FAIL（核心数据异常·触发Fail-Closed熔断）"}.get(health, health)

    lines: list[str] = [
        f"# 统一事实基线 · {c} {nm}（基准日期：{ref_date}{' · PIT脱敏盲测' if pit_mode else ' · 实时模式'}）",
        "",
        f"## 【Stage 0 数据体检单】`{health_badge}`",
        f"- **大盘情绪周期**：`{regime_state}`" + (f"（{regime_reason[:90]}）" if regime_reason else ""),
    ]
    for chk in verified.get("checks") or []:
        icon = "✅" if chk["status"] == "PASS" else ("⚠️" if chk["status"] == "DEGRADED" else "❌")
        lines.append(f"- {icon} **{chk['check']}**：{chk['detail']}")
    if verified.get("fail_reasons"):
        lines.append("- **🚨 熔断原因**：" + "；".join(verified["fail_reasons"]))
    if verified.get("degraded_reasons"):
        lines.append("- **⚠️ 降级提示**：" + "；".join(verified["degraded_reasons"]))

    lines.append("")
    lines.append("## 一、实时/基准行情与技术筹码结构")
    lines.append(
        f"- **基准价位**：现价 **`{cur_px:.2f}`** 元（涨跌幅 `{float(lq.get('pct') or 0.0):+.2f}%`｜开 `{float(lq.get('open_px') or 0.0):.2f}`｜"
        f"高 `{float(lq.get('high_px') or 0.0):.2f}`｜低 `{float(lq.get('low_px') or 0.0):.2f}`｜行情时间 `{lq.get('quote_ts') or ref_date}`）"
    )
    lines.append(
        f"- **量能换手**：成交 `{float(lq.get('amount_yi') or 0.0):.2f} 亿`｜换手率 `{float(lq.get('turnover_pct') or 0.0):.2f}%`｜所属行业：`{ind or '未知'}`"
    )
    if tech.get("has_bars"):
        lines.append(
            f"- **均线系统**：MA5 `{tech['ma5']}` ｜ MA10 `{tech['ma10']}` ｜ MA20 `{tech['ma20']}` ｜ MA60 `{tech['ma60']}` ｜ MA120 `{tech['ma120']}` ｜ MA250 `{tech['ma250']}`"
        )
        lines.append(
            f"- **区间位置**：近60日 `{tech['lo_60']}–{tech['hi_60']}` ｜ 近250日 `{tech['lo_250']}–{tech['hi_250']}`（距250日高点 `{tech['dd_from_250hi']:+.1f}%`，距低点 `{tech['up_from_250lo']:+.1f}%`）"
        )
        lines.append(
            f"- **量能趋势**：近5日均额 `{tech['avg_amt_5_yi']}亿` vs 近20日均额 `{tech['avg_amt_20_yi']}亿`（放量比 `{tech['vol_exp_5v20']}x`）｜近20日涨停 `{tech['lu_20']}` 次 / 跌停 `{tech['ld_20']}` 次"
        )
        if tech.get("pattern_tags"):
            lines.append(f"- **形态标签**：`{', '.join(tech['pattern_tags'])}`")

    if verified.get("hk_quotes"):
        lines.extend(format_hk_peer_lines(verified["hk_quotes"]))

    # Fundamentals & RiskGate
    fund = verified.get("fundamentals") or {}
    val = fund.get("valuation") if isinstance(fund.get("valuation"), dict) else fund
    qtrs = fund.get("quarters") if isinstance(fund.get("quarters"), list) else []
    latest_q = qtrs[0] if qtrs and isinstance(qtrs[0], dict) else {}
    rp = verified.get("risk_profile") or {}
    rg = verified.get("risk_gate") or {}
    holders = verified.get("holders_pit") or {}
    lines.append("")
    lines.append("## 二、财务估值、股权质押与 Unified RiskGate 排雷")
    if val:
        def _fmt2(v: Any) -> str:
            try:
                return f"{float(v):.2f}" if v is not None else "未知"
            except Exception:
                return str(v)

        mktcap = _fmt2(val.get("total_mktcap_yi") or val.get("float_mktcap_yi"))
        pe_v = _fmt2(val.get("pe_dyn") if val.get("pe_dyn") is not None else val.get("pe_ttm"))
        pb_v = _fmt2(val.get("pb"))
        roe_v = _fmt2(val.get("roe_pct"))
        gm_v = _fmt2(val.get("gross_margin_pct"))
        pyoy = _fmt2(val.get("profit_yoy_pct"))
        ryoy = _fmt2(val.get("rev_yoy_pct"))
        lines.append(
            f"- **估值与盈利**：总市值 `{mktcap}亿`｜动态PE `{pe_v}`｜PB `{pb_v}`｜"
            f"ROE `{roe_v}%`｜毛利率 `{gm_v}%`｜净利同比 `{pyoy}%`｜营收同比 `{ryoy}%`"
        )
    if latest_q:
        bps_raw = latest_q.get("bps")
        bps_s = f"{float(bps_raw):.2f}" if bps_raw is not None else "未知"
        lines.append(
            f"- **最新财报期（`{latest_q.get('report_date', '')}`）**：营收 `{float(latest_q.get('rev_yi') or 0.0):.2f}亿`｜"
            f"归母净利 `{float(latest_q.get('net_profit_yi') or 0.0):.2f}亿`｜EPS `{latest_q.get('eps', '未知')}`｜每股净资产(BPS) `{bps_s}`"
        )
    if rp:
        lines.append(
            f"- **信用与质押画像**：总股本质押率 `{rp.get('pledge_ratio_pct', '未知')}%`（推算控股股东质押 `{rp.get('est_ctrl_pledge_pct', '未知')}%`）｜"
            f"资产负债率 `{rp.get('debt_ratio_pct', '未知')}%`｜商誉占比 `{rp.get('goodwill_ratio_pct', '未知')}%`"
        )
    if holders:
        lines.append(
            f"- **最新股东结构（PIT 生效日 `{holders.get('effective_date', '')}`）**：第一大股东 `{holders.get('top1_holder', '未知')}`（`{float(holders.get('top1_pct') or 0.0):.2f}%`）｜"
            f"前十大合计 `{float(holders.get('top10_sum_pct') or 0.0):.2f}%`｜公募/机构持股 `{float(holders.get('inst_ratio_pct') or 0.0):.2f}%`｜私募 `{float(holders.get('private_fund_pct') or 0.0):.2f}%`"
        )
    lines.append(f"- **Unified RiskGate 状态**：`{rg.get('status', 'UNKNOWN')}`")
    if rg.get("red_reasons"):
        lines.append("- **🚨 RiskGate 红牌**：" + "；".join(str(x) for x in rg["red_reasons"]))
    if rg.get("yellow_reasons"):
        lines.append("- **⚠️ RiskGate 黄牌**：" + "；".join(str(x) for x in rg["yellow_reasons"]))

    # Announcements
    anns = verified.get("announcements") or []
    lines.append("")
    lines.append(f"## 三、近期公告（共合并 {len(anns)} 条，实时拉取={'成功' if verified.get('ann_live_verified') else '失败'}）")
    meaningful_anns = [a for a in anns if int(a.get("is_excluded") or 0) == 0 or int(a.get("is_neg_veto") or 0) == 1][:12] or anns[:10]
    if meaningful_anns:
        for a in meaningful_anns:
            veto_s = "🚨[负面否决] " if int(a.get("is_neg_veto") or 0) == 1 else ""
            lines.append(f"- `[{str(a.get('publish_ts') or '')[:16]}]` {veto_s}{a.get('title', '')}")
    else:
        lines.append("- 暂无近一年公告记录。")

    # External Web Intelligence
    web_items = (verified.get("web_intel") or {}).get("items") or []
    lines.append("")
    lines.append(f"## 四、外部权威财经检索与 7×24 舆情（信源：{(verified.get('web_intel') or {}).get('provider', 'none')}）")
    if web_items:
        for it in web_items[:12]:
            auth_s = "权威" if it.get("authoritative") else "一般"
            lines.append(
                f"- `{it.get('freshness_tag', '')}` `[{it.get('pub_date') or '未知'} · {it.get('domain')} · {auth_s} · {it.get('dimension')}]` "
                f"**{it.get('title', '')}** — {it.get('snippet', '')}"
            )
    else:
        lines.append("- " + str((verified.get("web_intel") or {}).get("degraded_reason") or "未获取到外部联网条目。"))

    digest_md = "\n".join(lines)
    if pit_mode:
        extra_terms = [str(holders.get("top1_holder") or "")]
        digest_md = anonymize_pit_text(digest_md, c, nm, extra_terms=extra_terms)

    pattern_tags = list(tech.get("pattern_tags") or [])
    if rg.get("status") == "RED":
        pattern_tags.append("RiskGate红牌")
    elif rg.get("status") == "YELLOW":
        pattern_tags.append("RiskGate黄牌")

    return {
        "code": c,
        "name": nm,
        "industry": ind,
        "as_of_date": ref_date,
        "pit_mode": pit_mode,
        "regime_state": regime_state,
        "base_price": cur_px,
        "data_health": health,
        "fail_closed": bool(verified.get("fail_closed")),
        "data_health_meta": {
            "checks": verified.get("checks") or [],
            "fail_reasons": verified.get("fail_reasons") or [],
            "degraded_reasons": verified.get("degraded_reasons") or [],
        },
        "risk_gate": rg,
        "tech": tech,
        "pattern_tags": pattern_tags,
        "web_snapshot": web_items,
        "fact_digest_md": digest_md,
    }
