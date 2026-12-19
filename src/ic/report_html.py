from __future__ import annotations

from datetime import datetime
import html
import re
from typing import Any


def _inline_md_to_html(text: str) -> str:
    """Convert basic inline Markdown (**bold**, `code`) to safe HTML."""
    s = html.escape(text or "")
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


def md_to_html_fragment(md_text: str) -> str:
    """Lightweight, dependency-free Markdown-to-HTML converter for headings, lists, blockquotes & paragraphs."""
    lines = (md_text or "").splitlines()
    out: list[str] = []
    in_ul = False
    in_ol = False
    in_bq = False

    def _close_lists() -> None:
        nonlocal in_ul, in_ol, in_bq
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False
        if in_bq:
            out.append("</blockquote>")
            in_bq = False

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            _close_lists()
            continue
        if stripped in ("---", "***"):
            _close_lists()
            out.append("<hr/>")
            continue

        m_h = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if m_h:
            _close_lists()
            lvl = min(4, len(m_h.group(1)) + 1)
            out.append(f"<h{lvl}>{_inline_md_to_html(m_h.group(2))}</h{lvl}>")
            continue

        if stripped.startswith("> "):
            if in_ul or in_ol:
                _close_lists()
            if not in_bq:
                out.append("<blockquote>")
                in_bq = True
            out.append(f"<p>{_inline_md_to_html(stripped[2:])}</p>")
            continue

        m_ul = re.match(r"^[-*•]\s+(.+)$", stripped)
        if m_ul:
            if in_ol or in_bq:
                _close_lists()
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_inline_md_to_html(m_ul.group(1))}</li>")
            continue

        m_ol = re.match(r"^\d+\.\s+(.+)$", stripped)
        if m_ol:
            if in_ul or in_bq:
                _close_lists()
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_inline_md_to_html(m_ol.group(1))}</li>")
            continue

        _close_lists()
        out.append(f"<p>{_inline_md_to_html(stripped)}</p>")

    _close_lists()
    return "\n".join(out)


def _badge_class(stance: str) -> str:
    st = str(stance or "WATCH").upper()
    if st in ("STRONG_BUY", "BUY", "PASS"):
        return "badge-green"
    if st in ("WATCH", "DEGRADED", "YELLOW"):
        return "badge-amber"
    return "badge-red"


def _strip_json_blocks(text: str) -> str:
    return re.sub(r"```(?:json)?.*?```", "", text or "", flags=re.DOTALL).strip()


def build_stock_quick_classification(
    bundle: dict[str, Any],
    *,
    horizon: str,
    final_rating: str,
    base_px: float,
    account_total_yuan: float = 28000.0,
) -> tuple[str, str]:
    """Derive a plain-Chinese stock archetype & small-account fit badge from the verified fact baseline."""
    digest = str(bundle.get("fact_digest_md") or "")
    ind = str(bundle.get("industry") or "").strip()
    if not ind:
        m_ind = re.search(r"所属行业：`([^`]+)`", digest)
        if m_ind:
            ind = m_ind.group(1).strip()
    ind = ind or "沪深主板"

    def _grab_num(pat: str) -> float | None:
        m = re.search(pat, digest)
        if not m:
            return None
        try:
            return float(m.group(1))
        except Exception:
            return None

    pe = _grab_num(r"动态PE `(-?\d+(?:\.\d+)?)`")
    pyoy = _grab_num(r"净利同比 `(-?\d+(?:\.\d+)?)%`")
    ryoy = _grab_num(r"营收同比 `(-?\d+(?:\.\d+)?)%`")
    roe = _grab_num(r"ROE `(-?\d+(?:\.\d+)?)%`")
    has_break = "空头破位" in digest
    has_bull = "多头趋势" in digest
    has_deep_dd = "高位深度回撤" in digest

    # Archetype label
    style_parts: list[str] = []
    if pyoy is not None and pyoy >= 80.0:
        style_parts.append("高弹性成长")
    elif pyoy is not None and pyoy >= 20.0 and (pe is not None and 0 < pe <= 22.0):
        style_parts.append("低估值高成长")
    elif pyoy is not None and pyoy < 0:
        style_parts.append("防御低波·业绩未转正")
    elif pe is not None and 0 < pe <= 16.0:
        style_parts.append("低波稳健价值")
    else:
        style_parts.append("中线成长观察" if horizon == "LONG_60D" else "低波趋势波段")

    if has_break:
        style_parts.append("技术破位需右侧确认")
    elif has_bull:
        style_parts.append("均线多头趋势")
    elif has_deep_dd:
        style_parts.append("深调修复区")

    metrics_bits: list[str] = []
    if pe is not None:
        metrics_bits.append(f"PE {pe:.1f}")
    if roe is not None:
        metrics_bits.append(f"ROE {roe:.1f}%")
    if pyoy is not None:
        metrics_bits.append(f"净利 {pyoy:+.1f}%")
    elif ryoy is not None:
        metrics_bits.append(f"营收 {ryoy:+.1f}%")

    one_lot = round(base_px * 100.0, 0) if base_px > 0 else 0.0
    if one_lot <= 0:
        fit_tag = "小资金适配待核"
    elif one_lot > account_total_yuan * 0.25:
        fit_tag = f"🔴单手过重(1手≈{one_lot:.0f}元)"
    elif one_lot >= 2500:
        fit_tag = f"🟡单手偏重(1手≈{one_lot:.0f}元)"
    elif one_lot < 800:
        fit_tag = f"🟢小资金友好(1手≈{one_lot:.0f}元·建议≥3手避佣金死区)"
    else:
        fit_tag = f"🟢小资金友好(1手≈{one_lot:.0f}元)"

    if str(final_rating or "").upper() in ("BUY", "STRONG_BUY"):
        tier_tag = "🥇 优先执行池"
    elif str(final_rating or "").upper() == "WATCH":
        tier_tag = "🥈 条件观察池" if (pyoy is None or pyoy >= 0) else "⚪ 弹性偏弱/后置观察"
    else:
        tier_tag = "🚫 回避剔除池"

    summary = f"{ind} · {' / '.join(style_parts)}" + (f"（{'｜'.join(metrics_bits)}）" if metrics_bits else "")
    return f"{tier_tag} ｜ {summary}", fit_tag


def build_quick_action_advice(
    *,
    final_rating: str,
    entry_zone: str,
    target_px: float,
    stop_px: float,
    pos_cap_pct: float,
    base_px: float,
    auto_alerts: list[dict[str, Any]] | None = None,
    account_total_yuan: float = 28000.0,
) -> list[str]:
    """Return 3 concise, executable plain-Chinese operating advice bullets (empty-hand / holding / invalidation)."""
    r = str(final_rating or "WATCH").upper()
    ez = (entry_zone or "观望").strip()
    stop_s = f"{stop_px:.2f} 元" if stop_px > 0 else "预设硬止损线"
    tgt_s = f"{target_px:.2f} 元" if target_px > 0 else "前高压力位"
    one_lot = round(base_px * 100.0, 0) if base_px > 0 else 0.0

    al_list = auto_alerts or []
    al_brief = " 或 ".join(
        f"{('≤' if a.get('direction') == 'LTE' else '≥')}{float(a.get('trigger_px') or 0):.2f}元({a.get('alert_type')})"
        for a in al_list[:2]
    )

    if r in ("STRONG_BUY", "BUY"):
        if pos_cap_pct > 0 and one_lot > 0:
            lots = max(1, int(round((account_total_yuan * pos_cap_pct) / one_lot)))
            if lots * one_lot < 2000 and (lots + 1) * one_lot <= account_total_yuan * 0.30:
                lots += 1
            size_hint = f"建议轻仓 {lots} 手（≈ {lots * one_lot:.0f} 元，上限 {pos_cap_pct * 100:.0f}%）"
        else:
            size_hint = f"上限 {pos_cap_pct * 100:.0f}%"
        trig_hint = f"（已挂自动提醒：{al_brief}）" if al_brief else ""
        return [
            f"**空仓怎么买**：{size_hint}；在买点区间 `{ez}` 缩量低吸，或等右侧放量突破提醒再进{trig_hint}，严禁高开 >+3% 市价追高。",
            f"**持仓怎么管**：未破 `{stop_s}` 安心持有；涨至目标 `{tgt_s}` 附近分批兑现，成交后立刻登记落锁自动止损，浮亏严禁补仓。",
            f"**放弃红线**：有效跌破 `{stop_s}`、有效期内突发负面公告，或股价直接暴涨远离买点 >+8%，本方案作废。",
        ]
    if r == "WATCH":
        wait_hint = f"等待已挂飞书提醒 {al_brief} 触发且量能配合后再看" if al_brief else f"等待放量站稳关键均线或缩量回踩 `{ez}` 后再看"
        return [
            f"**空仓怎么买**：当前**暂不动手、不左侧接飞刀**；{wait_hint}，条件未触发一律管住手。",
            f"**持仓怎么管**：已有底仓以 `{stop_s}` 为防守红线持有观察，反弹无量不加仓，有效破位果断减仓/离场。",
            f"**放弃红线**：有效跌破 `{stop_s}` 或大盘转入 S0 退潮且板块走弱，直接移出短期观察。",
        ]
    return [
        "**空仓怎么买**：**坚决不买、不抄底、不博反抽**，直接跳过并寻找全绿排雷标的。",
        "**持仓怎么管**：若已持有，优先借反弹/开板流动性窗口分批减仓或清仓降敞口，**严禁下跌补仓摊平**！",
        "**重新评估条件**：仅在核心利空/排雷红牌彻底消除并重跑 L2 转为 BUY 后，方可重新纳入考虑。",
    ]


def _extract_quick_snapshot_lines(bundle: dict[str, Any]) -> list[str]:
    """Pull 3 ultra-concise key-metric lines from fact_digest_md so readers grasp fundamentals & position in 5 seconds."""
    digest = str(bundle.get("fact_digest_md") or "")
    wanted_prefixes = (
        "- **估值与盈利**",
        "- **最新财报期",
        "- **信用与质押画像**",
        "- **区间位置**",
        "- **均线系统**",
    )
    out: list[str] = []
    for ln in digest.splitlines():
        s = ln.strip()
        if any(s.startswith(p) for p in wanted_prefixes):
            out.append(s[2:].strip())
    return out[:4]


def render_joint_report_html(
    *,
    session_id: str,
    bundle: dict[str, Any],
    horizon: str,
    final_rating: str,
    vetoed_by: str,
    entry_zone: str,
    target_px: float,
    stop_px: float,
    pos_cap_pct: float,
    windvanes: list[str],
    guardrail_notes: list[str],
    opinions: list[dict[str, Any]],
    exec_synthesis_md: str,
    auto_alerts: list[dict[str, Any]] | None = None,
    account_total_yuan: float = 28000.0,
    pit_mode: bool = False,
    include_full_debate: bool = True,
    include_fact_digest: bool = True,
) -> str:
    """Render a standalone, responsive institutional-grade HTML5 joint report with a 10-second executive card at top."""
    code = html.escape(str(bundle.get("code") or ""))
    name = html.escape(str(bundle.get("name") or code))
    as_of = html.escape(str(bundle.get("as_of_date") or ""))
    regime = html.escape(str(bundle.get("regime_state") or "UNKNOWN"))
    health = str(bundle.get("data_health") or "DEGRADED")
    base_px = float(bundle.get("base_price") or 0.0)
    horizon_cn = {"SHORT_5D": "短线波段（3–10交易日）", "MID_20D": "中线主升（1–3个月）", "LONG_60D": "长线底仓（3–12个月）"}.get(horizon, horizon)
    validity_cn = {"SHORT_5D": "1–2 个交易日（次日10:30前未触发作废）", "MID_20D": "3–5 个交易日（回踩/右侧确认有效）", "LONG_60D": "1–2 周内伺机分批（破止损/出利空作废）"}.get(horizon, "3–5 个交易日")
    mode_tag = "PIT 脱敏盲测" if pit_mode else "实时投研"
    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 10-second Executive Summary Card (actionable plain-Chinese verdict + lot sizing + vote pills + auto-alerts!)
    rating_up = str(final_rating or "WATCH").upper()
    if rating_up in ("STRONG_BUY", "BUY"):
        action_banner_cls = "quick-green"
        action_headline = "✅ 结论：可伺机轻仓介入（已进可买执行池，按区间低吸/右侧确认动手，不市价追高）"
    elif rating_up == "WATCH":
        action_banner_cls = "quick-amber"
        action_headline = "👀 结论：先观察不动手（暂不主动建仓，等待下方自动盯盘提醒触发后再决定）"
    else:
        action_banner_cls = "quick-red"
        action_headline = f"🚫 结论：坚决放弃（终审 {rating_up}，严禁心存侥幸介入）"

    one_lot_yuan = round(base_px * 100.0, 0) if base_px > 0 else 0.0
    if pos_cap_pct > 0 and one_lot_yuan > 0:
        budget_yuan = account_total_yuan * pos_cap_pct
        lots = max(1, int(round(budget_yuan / one_lot_yuan)))
        if lots * one_lot_yuan < 2000 and (lots + 1) * one_lot_yuan <= account_total_yuan * 0.30:
            lots += 1
        lot_plan_str = f"1手 ≈ {one_lot_yuan:.0f} 元 ｜ 按 {account_total_yuan:.0f} 元测算建议 {lots} 手（≈ {lots*one_lot_yuan:.0f} 元）"
    elif one_lot_yuan > 0:
        lot_plan_str = f"1手 ≈ {one_lot_yuan:.0f} 元 ｜ 当前评级暂不开仓（0%）"
    else:
        lot_plan_str = "暂不开仓（0%）"

    rr_str = "-"
    if base_px > 0 and target_px > base_px and 0 < stop_px < base_px:
        up_pct = (target_px / base_px - 1.0) * 100.0
        dn_pct = (1.0 - stop_px / base_px) * 100.0
        rr_str = f"上涨空间 +{up_pct:.1f}% vs 止损 -{dn_pct:.1f}%（盈亏比 {up_pct/max(0.1, dn_pct):.2f}:1）"

    vote_pills = "".join(
        f"<span class='vote-pill'><span class='vp-name'>{html.escape(str(op.get('agent_name') or ''))}</span>"
        f"<span class='badge {_badge_class(str(op.get('stance') or 'WATCH'))}'>{html.escape(str(op.get('stance') or 'WATCH'))} {float(op.get('confidence') or 50):.0f}%</span></span>"
        for op in opinions
    )

    alerts_html = ""
    if auto_alerts:
        a_items = "".join(
            f"<li><code>#{a.get('alert_id')}</code> <strong>{('≤' if a.get('direction')=='LTE' else '≥')} {float(a.get('trigger_px') or 0):.2f} 元</strong>"
            f"（{html.escape(str(a.get('alert_type') or ''))}）— {html.escape(str(a.get('action_text') or ''))}</li>"
            for a in auto_alerts
        )
        alerts_html = f"<div class='quick-alerts'><strong>🔔 已自动开通飞书盘中盯盘提醒（触价秒推，无需手动盯盘）：</strong><ul>{a_items}</ul></div>"
    elif rating_up in ("BUY", "STRONG_BUY", "WATCH") and not pit_mode:
        alerts_html = "<div class='quick-alerts'><strong>🔔 监控提醒：</strong>可在飞书随时发指令增设自定义价位提醒。</div>"

    snap_lines = _extract_quick_snapshot_lines(bundle)
    snap_html = ""
    if snap_lines:
        s_items = "".join(f"<li>{_inline_md_to_html(ln)}</li>" for ln in snap_lines)
        snap_html = f"<div class='quick-snap'><strong>📌 标的画像速览（基本面与位置一眼看清）：</strong><ul>{s_items}</ul></div>"

    cat_line, fit_line = build_stock_quick_classification(
        bundle,
        horizon=horizon,
        final_rating=final_rating,
        base_px=base_px,
        account_total_yuan=account_total_yuan,
    )
    advice_bullets = build_quick_action_advice(
        final_rating=final_rating,
        entry_zone=entry_zone,
        target_px=target_px,
        stop_px=stop_px,
        pos_cap_pct=pos_cap_pct,
        base_px=base_px,
        auto_alerts=auto_alerts,
        account_total_yuan=account_total_yuan,
    )
    advice_items_html = "".join(f"<li>{_inline_md_to_html(b)}</li>" for b in advice_bullets)
    advice_html = f"<div class='quick-advice'><strong>🎯 明确操作建议（照着做不纠结）：</strong><ul>{advice_items_html}</ul></div>"

    quick_card_html = f"""
  <section class="section quick-card {action_banner_cls}">
    <div class="quick-headline">{html.escape(action_headline)}</div>
    <div class="quick-cat"><strong>🏷️ 标的归类：</strong>{html.escape(cat_line)} ｜ {html.escape(fit_line)}</div>
    <div class="quick-grid">
      <div><span class="q-lbl">💰 仓位与手数参考</span><div class="q-val">{html.escape(lot_plan_str)}</div></div>
      <div><span class="q-lbl">⚖️ 潜在盈亏比</span><div class="q-val">{html.escape(rr_str)}</div></div>
      <div><span class="q-lbl">⏳ 报告有效期</span><div class="q-val">{html.escape(validity_cn)}</div></div>
    </div>
    <div class="vote-strip"><span class="q-lbl" style="margin-right:8px;">🗳️ 五专家票型：</span>{vote_pills}</div>
    {advice_html}
    {snap_html}
    {alerts_html}
  </section>"""

    guardrail_html = ""
    if guardrail_notes:
        items = "".join(f"<li>{_inline_md_to_html(g)}</li>" for g in guardrail_notes)
        guardrail_html = f'<div class="alert-box"><strong>🚨 硬风控执行记录</strong><ul>{items}</ul></div>'

    veto_sub = f'<div class="kpi-sub">否决方：{html.escape(vetoed_by)}</div>' if veto_by_clean(vetoed_by) else f'<div class="kpi-sub">周期：{html.escape(horizon_cn)}</div>'

    # Expert comparison rows
    table_rows: list[str] = []
    for op in opinions:
        st = str(op.get("stance") or "WATCH")
        tags_s = "、".join(str(x) for x in (op.get("key_tags") or [])[:3]) or "-"
        table_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(op.get('agent_name') or ''))}</strong><div class='muted'>{html.escape(str(op.get('role_tag') or ''))}</div></td>"
            f"<td>{float(op.get('weight_used') or 0.2)*100:.0f}%</td>"
            f"<td><span class='badge {_badge_class(st)}'>{html.escape(st)}</span></td>"
            f"<td>{float(op.get('confidence') or 50.0):.0f}%</td>"
            f"<td>{html.escape(str(op.get('entry_zone') or '-'))}</td>"
            f"<td>{float(op.get('target_px') or 0.0):.2f}</td>"
            f"<td>{float(op.get('stop_px') or 0.0):.2f}</td>"
            f"<td>{html.escape(tags_s)}</td>"
            "</tr>"
        )

    windvane_html = ""
    if windvanes:
        w_items = "".join(f"<li>{_inline_md_to_html(w)}</li>" for w in windvanes)
        windvane_html = f'<div class="windvane-box"><h3>🧭 投委会必盯高频风向标</h3><ol>{w_items}</ol></div>'

    debate_html = ""
    if include_full_debate and opinions:
        cards: list[str] = []
        for op in opinions:
            st = str(op.get("stance") or "WATCH")
            r1_html = md_to_html_fragment(_strip_json_blocks(op.get("round1_md") or "")) or "<p>（无）</p>"
            r2_html = md_to_html_fragment(_strip_json_blocks(op.get("round2_md") or "")) or "<p>（无）</p>"
            # Default collapsed so readers scan the 10-second summary first & click to expand full transcripts on demand
            cards.append(
                f"<details class='expert-card'>"
                f"<summary>"
                f"<span class='expert-title'>{html.escape(str(op.get('agent_name') or ''))} · {html.escape(str(op.get('title') or ''))}</span>"
                f"<span class='expert-meta'><span class='badge {_badge_class(st)}'>{html.escape(st)}</span>"
                f" 信心 {float(op.get('confidence') or 50.0):.0f}% ｜ 权重 {float(op.get('weight_used') or 0.2)*100:.0f}%</span>"
                f"</summary>"
                f"<div class='expert-body'>"
                f"<div class='round-col'><h4>Round 1 · 独立亮牌</h4>{r1_html}</div>"
                f"<div class='round-col'><h4>Round 2 · 交叉质询与终极表态</h4>{r2_html}</div>"
                f"</div>"
                f"</details>"
            )
        debate_html = (
            "<section class='section'>"
            "<h2>三、五位专家两轮多空博弈实录</h2>"
            + "\n".join(cards)
            + "</section>"
        )

    fact_html = ""
    if include_fact_digest:
        fact_body = md_to_html_fragment(str(bundle.get("fact_digest_md") or ""))
        fact_html = (
            "<section class='section'>"
            "<details class='fact-details'>"
            "<summary><strong>四、附：Stage 0 五重数据体检单与统一事实基线（点击展开溯源）</strong></summary>"
            f"<div class='fact-body'>{fact_body}</div>"
            "</details>"
            "</section>"
        )

    exec_html = md_to_html_fragment(exec_synthesis_md)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AI投委会五位专家联合综合调研报告 · {code} {name} ({as_of})</title>
<style>
  :root {{
    --bg: #f4f6fa;
    --card: #ffffff;
    --ink: #1a2233;
    --muted: #64748b;
    --border: #e2e8f0;
    --navy: #0f172a;
    --accent: #2563eb;
    --green-bg: #dcfce7; --green-fg: #166534;
    --amber-bg: #fef3c7; --amber-fg: #92400e;
    --red-bg: #fee2e2; --red-fg: #991b1b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px 16px 48px;
    background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
    line-height: 1.7; font-size: 14.5px;
  }}
  .container {{ max-width: 1080px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #1d4ed8 100%);
    color: #f8fafc; border-radius: 16px; padding: 28px 30px;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.16);
    margin-bottom: 20px;
  }}
  .hero-top {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px; }}
  .hero h1 {{ margin: 0 0 6px; font-size: 24px; letter-spacing: 0.3px; }}
  .hero-meta {{ color: #cbd5e1; font-size: 13px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px; margin-top: 20px;
  }}
  .kpi {{
    background: rgba(255,255,255,0.09); border: 1px solid rgba(255,255,255,0.14);
    border-radius: 12px; padding: 12px 14px;
  }}
  .kpi-label {{ font-size: 12px; color: #cbd5e1; margin-bottom: 4px; }}
  .kpi-val {{ font-size: 21px; font-weight: 700; }}
  .kpi-sub {{ font-size: 12px; color: #cbd5e1; margin-top: 3px; }}
  .price-strip {{
    margin-top: 16px; padding: 11px 16px; border-radius: 10px;
    background: rgba(15, 23, 42, 0.42); font-size: 13.5px;
    display: flex; flex-wrap: wrap; gap: 18px;
  }}
  .section {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; padding: 22px 26px; margin-bottom: 18px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  }}
  .section h2 {{
    margin: 0 0 14px; font-size: 18px; color: var(--navy);
    padding-bottom: 8px; border-bottom: 2px solid #eff6ff;
  }}
  .section h3 {{ margin: 16px 0 8px; font-size: 15.5px; color: #1e3a8a; }}
  .section h4 {{ margin: 12px 0 6px; font-size: 14px; color: #334155; }}
  code {{
    background: #f1f5f9; color: #0f172a; padding: 1px 6px;
    border-radius: 5px; font-family: ui-monospace, Consolas, monospace; font-size: 13px;
  }}
  .badge {{
    display: inline-block; padding: 2px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 700; letter-spacing: 0.3px;
  }}
  .badge-green {{ background: var(--green-bg); color: var(--green-fg); }}
  .badge-amber {{ background: var(--amber-bg); color: var(--amber-fg); }}
  .badge-red {{ background: var(--red-bg); color: var(--red-fg); }}
  .alert-box {{
    background: #fef2f2; border: 1px solid #fecaca; border-left: 4px solid #dc2626;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 16px; color: #7f1d1d;
  }}
  .alert-box ul {{ margin: 6px 0 0 18px; padding: 0; }}
  .quick-card {{ border-left: 5px solid var(--accent); }}
  .quick-green {{ border-left-color: #16a34a; background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 65%); }}
  .quick-amber {{ border-left-color: #d97706; background: linear-gradient(180deg, #fffbeb 0%, #ffffff 65%); }}
  .quick-red {{ border-left-color: #dc2626; background: linear-gradient(180deg, #fef2f2 0%, #ffffff 65%); }}
  .quick-headline {{ font-size: 16.5px; font-weight: 700; color: var(--navy); margin-bottom: 8px; }}
  .quick-cat {{
    font-size: 13.5px; color: #1e293b; background: rgba(255,255,255,0.92);
    border: 1px dashed #cbd5e1; border-radius: 8px; padding: 7px 12px; margin-bottom: 12px;
  }}
  .quick-advice {{
    margin-top: 10px; padding: 11px 14px; border-radius: 9px; font-size: 13.5px;
    background: #fefce8; border: 1px solid #fde68a; border-left: 4px solid #ca8a04;
  }}
  .quick-advice ul {{ margin: 5px 0 0 18px; padding: 0; }}
  .quick-advice li {{ margin-bottom: 4px; }}
  .quick-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px 16px; padding: 10px 14px; background: rgba(255,255,255,0.85);
    border: 1px solid var(--border); border-radius: 10px; margin-bottom: 12px;
  }}
  .q-lbl {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
  .q-val {{ font-size: 13.5px; font-weight: 600; color: var(--ink); margin-top: 2px; }}
  .vote-strip {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }}
  .vote-pill {{
    display: inline-flex; align-items: center; gap: 5px;
    background: #f8fafc; border: 1px solid var(--border); border-radius: 999px;
    padding: 3px 8px 3px 10px; font-size: 12.5px;
  }}
  .vp-name {{ font-weight: 600; color: var(--navy); }}
  .quick-snap, .quick-alerts {{
    margin-top: 10px; padding: 10px 14px; border-radius: 9px; font-size: 13.5px;
    background: #f8fafc; border: 1px solid var(--border);
  }}
  .quick-alerts {{ background: #eff6ff; border-color: #bfdbfe; }}
  .quick-snap ul, .quick-alerts ul {{ margin: 5px 0 0 18px; padding: 0; }}
  .quick-snap li, .quick-alerts li {{ margin-bottom: 3px; }}
  .windvane-box {{
    margin-top: 18px; background: #f8fafc; border: 1px solid var(--border);
    border-left: 4px solid var(--accent); border-radius: 10px; padding: 14px 18px;
  }}
  .windvane-box h3 {{ margin-top: 0; }}
  .windvane-box ol {{ margin: 6px 0 0 20px; padding: 0; }}
  .windvane-box li {{ margin-bottom: 5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 8px; }}
  th, td {{ padding: 10px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }}
  th {{ background: #f8fafc; color: #334155; font-weight: 600; }}
  tr:hover td {{ background: #f8fafc; }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  .expert-card {{
    border: 1px solid var(--border); border-radius: 10px; margin-bottom: 12px;
    overflow: hidden; background: #fff;
  }}
  .expert-card summary {{
    cursor: pointer; padding: 12px 16px; background: #f8fafc;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    list-style: none;
  }}
  .expert-card summary::-webkit-details-marker {{ display: none; }}
  .expert-title {{ font-weight: 700; color: var(--navy); }}
  .expert-meta {{ font-size: 13px; color: var(--muted); }}
  .expert-body {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 16px; padding: 16px; border-top: 1px solid var(--border);
  }}
  .round-col {{ background: #fbfdff; border: 1px solid #edf2f7; border-radius: 8px; padding: 12px 14px; }}
  .round-col h4 {{ margin-top: 0; color: #1d4ed8; border-bottom: 1px dashed #cbd5e1; padding-bottom: 5px; }}
  .fact-details summary {{ cursor: pointer; font-size: 16px; color: var(--navy); padding: 4px 0; }}
  .fact-body {{ margin-top: 12px; font-size: 13.5px; }}
  blockquote {{
    margin: 8px 0; padding: 8px 14px; background: #f8fafc;
    border-left: 3px solid #94a3b8; color: #334155; border-radius: 4px;
  }}
  .footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 22px; }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .section, .hero {{ box-shadow: none; break-inside: avoid; }}
    details {{ open: true; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header class="hero">
    <div class="hero-top">
      <div>
        <h1>🏛️ AI 投委会五位专家联合综合调研报告 · {code} {name}</h1>
        <div class="hero-meta">档案编号：{html.escape(session_id)} ｜ 基准日期：{as_of}（{mode_tag}）｜ 大盘情绪：{regime}</div>
      </div>
      <div><span class="badge {_badge_class(final_rating)}" style="font-size:15px;padding:5px 14px;">终审评级：{html.escape(final_rating)}</span></div>
    </div>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">基准现价</div>
        <div class="kpi-val">{base_px:.2f} 元</div>
        <div class="kpi-sub">所属行业：{html.escape(str(bundle.get('industry') or '主板'))}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">终审评级</div>
        <div class="kpi-val">{html.escape(final_rating)}</div>
        {veto_sub}
      </div>
      <div class="kpi">
        <div class="kpi-label">建议仓位上限</div>
        <div class="kpi-val">{pos_cap_pct*100:.0f}%</div>
        <div class="kpi-sub">遵循小资金风控硬约束</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Stage 0 数据体检</div>
        <div class="kpi-val"><span class="badge {_badge_class(health)}">{html.escape(health)}</span></div>
        <div class="kpi-sub">5 重时效与异常值校验</div>
      </div>
    </div>
    <div class="price-strip">
      <span>🎯 <strong>参考买点区间</strong>：{html.escape(entry_zone or '观望')}</span>
      <span>📈 <strong>参考目标价</strong>：{target_px:.2f} 元</span>
      <span>🛑 <strong>止损红线</strong>：{stop_px:.2f} 元</span>
    </div>
  </header>

  {quick_card_html}

  {guardrail_html}

  <section class="section">
    <h2>一、五位专家联合综合研判综述（共识 · 分歧 · 分人群策略）</h2>
    {exec_html}
  </section>

  <section class="section">
    <h2>二、五位固定专家立场全景对比与高频风向标</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>固定专家</th><th>权重</th><th>终局立场</th><th>信心</th><th>买点参考</th><th>目标价</th><th>止损线</th><th>核心标签</th>
          </tr>
        </thead>
        <tbody>
          {''.join(table_rows)}
        </tbody>
      </table>
    </div>
    {windvane_html}
  </section>

  {debate_html}
  {fact_html}

  <div class="footer">
    makemerich AI Investment Committee v2.0 · 报告生成时间：{gen_ts} · 本报告为多智能体量化投研辅助结论，不构成直接投资建议，请严格遵守止损与仓位纪律。
  </div>
</div>
</body>
</html>
"""


def veto_by_clean(v: str) -> str:
    return (v or "").strip()
