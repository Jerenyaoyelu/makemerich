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
    pit_mode: bool = False,
    include_full_debate: bool = True,
    include_fact_digest: bool = True,
) -> str:
    """Render a standalone, responsive institutional-grade HTML5 joint report for all 5 IC experts."""
    code = html.escape(str(bundle.get("code") or ""))
    name = html.escape(str(bundle.get("name") or code))
    as_of = html.escape(str(bundle.get("as_of_date") or ""))
    regime = html.escape(str(bundle.get("regime_state") or "UNKNOWN"))
    health = str(bundle.get("data_health") or "DEGRADED")
    base_px = float(bundle.get("base_price") or 0.0)
    horizon_cn = {"SHORT_5D": "短线波段（3–10交易日）", "MID_20D": "中线主升（1–3个月）", "LONG_60D": "长线底仓（3–12个月）"}.get(horizon, horizon)
    mode_tag = "PIT 脱敏盲测" if pit_mode else "实时投研"
    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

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
            open_attr = " open" if op.get("agent_id") in ("risk_short_hawk", "quant_macro_trader") else ""
            cards.append(
                f"<details class='expert-card'{open_attr}>"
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
