from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
import pandas as pd

from src.infra.config import load_settings
from src.infra.http_client import build_session
from src.infra.logger import get_logger

load_dotenv()
log = get_logger("infra.notifier")


def _get_feishu_config() -> tuple[str, str]:
    cfg_noti = load_settings().get("notifier") or {}
    url = (os.getenv("FEISHU_WEBHOOK_URL") or cfg_noti.get("webhook_url") or "").strip()
    secret = (os.getenv("FEISHU_WEBHOOK_SECRET") or cfg_noti.get("webhook_secret") or "").strip()
    return url, secret


def _gen_feishu_sign(secret: str, timestamp: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def normalize_feishu_markdown(md: str) -> str:
    """Normalize Markdown so Feishu Card JSON 2.0 renders headings, tables, dividers, and code cleanly."""
    text = (md or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    lines = text.split("\n")
    out: list[str] = []
    in_table = False
    for ln in lines:
        s = ln.strip()
        # Ensure space after heading hashes (#Heading -> # Heading)
        if re.match(r"^#{1,6}[^#\s]", s):
            ln = re.sub(r"^(#{1,6})([^#\s])", r"\1 \2", s)
            s = ln
        # Ensure blank lines around horizontal rules (---) so it never turns previous line into setext H2
        if re.match(r"^-{3,}$", s):
            if out and out[-1].strip() != "":
                out.append("")
            out.append("---")
            out.append("")
            in_table = False
            continue
        # Ensure blank line before/after Markdown table blocks
        is_tbl_row = s.startswith("|") and s.endswith("|") and s.count("|") >= 2
        if is_tbl_row and not in_table:
            if out and out[-1].strip() != "":
                out.append("")
            in_table = True
        elif not is_tbl_row and in_table:
            if s != "":
                out.append("")
            in_table = False
        out.append(ln)
    normalized = "\n".join(out)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    return normalized


def build_feishu_card_v2(
    title: str,
    markdown_body: str,
    header_color: str = "blue",
) -> dict[str, Any]:
    """Build Feishu Card JSON 2.0 payload (natively renders headings, tables, code, lists, dividers)."""
    clean_md = normalize_feishu_markdown(markdown_body)
    # Split trailing model/tool footer onto a dedicated HR + markdown block for cleaner card visuals
    elements: list[dict[str, Any]] = []
    m_footer = re.search(r"\n+---\n+(\*🤖[^\n]*\*)\s*$", clean_md)
    if m_footer:
        main_part = clean_md[: m_footer.start()].strip()
        footer_part = m_footer.group(1).strip()
        if main_part:
            elements.append({"tag": "markdown", "content": main_part})
        elements.append({"tag": "hr"})
        elements.append({"tag": "markdown", "content": footer_part})
    else:
        elements.append({"tag": "markdown", "content": clean_md})

    return {
        "schema": "2.0",
        "config": {
            "update_multi": True,
            "width_mode": "fill",
        },
        "header": {
            "title": {"tag": "plain_text", "content": title},
            "template": header_color,  # blue | green | orange | red | wathet | grey
        },
        "body": {
            "elements": elements,
        },
    }


def send_feishu_card(
    title: str,
    markdown_body: str,
    header_color: str = "blue",
    webhook_url: str | None = None,
) -> bool:
    """Send a Feishu Interactive Card JSON 2.0 message (supports optional HMAC sign secret)."""
    env_url, secret = _get_feishu_config()
    url = (webhook_url or env_url).strip()
    if not url:
        log.info("Feishu webhook_url not configured; skipping push (%s)", title)
        return False

    payload: dict[str, Any] = {
        "msg_type": "interactive",
        "card": build_feishu_card_v2(title, markdown_body, header_color=header_color),
    }
    if secret:
        ts = str(int(time.time()))
        payload["timestamp"] = ts
        payload["sign"] = _gen_feishu_sign(secret, ts)

    try:
        s = build_session({"Content-Type": "application/json"})
        resp = s.post(url, json=payload, timeout=8)
        resp.raise_for_status()
        j = resp.json()
        if j.get("code", 0) != 0 and j.get("StatusCode", 0) != 0:
            log.warning("Feishu API returned error: %s", j)
            return False
        log.info("Feishu card sent successfully: %s", title)
        return True
    except Exception as exc:
        log.warning("Feishu card push failed: %s", exc)
        return False


def format_evening_card_markdown(
    trade_date: str,
    regime_row: dict[str, Any],
    signals_df: pd.DataFrame,
    lhb_cnt: int,
    vetoed_cnt: int,
    dashboard_url: str = "",
    open_pos_lines: list[str] | None = None,
    watchlist_veto_lines: list[str] | None = None,
    reversal_df: pd.DataFrame | None = None,
    second_wave_lines: list[str] | None = None,
    rps_trend_lines: list[str] | None = None,
    avail_cash_yuan: float | None = None,
) -> tuple[str, str, str]:
    """Build (title, header_color, markdown) for 18:15 daily post-close Feishu push."""
    state = str(regime_row.get("state", "S1_NORMAL"))
    color_map = {
        "S0_MELTDOWN": "red",
        "S1_ICE_SWITCH": "orange",
        "S2_RELAY_BULL": "green",
        "S2_CLIMAX_OVERHEAT": "orange",
        "S3_CAPACITY_TREND": "blue",
    }
    header_color = color_map.get(state, "wathet")
    title = f"[makemerich 盘后作战卡 {trade_date}] {state}"

    lines = [
        f"**市场情绪状态**：`{state}`（{regime_row.get('reason', '')}）",
        f"**关键温度**：最高 `{regime_row.get('max_board', 0)}板` ｜ 首板 `{regime_row.get('fb_cnt', 0)}家` ｜ 2进3 `{float(regime_row.get('promo_2to3', 0))*100:.1f}%` ｜ 昨涨停溢价 `{float(regime_row.get('zt_prem_close', 0)):+.2f}%` ｜ 核按钮 `{regime_row.get('nuclear_cnt', 0)}`",
        f"**晚间排雷**：龙虎榜入库 `{lhb_cnt}` 只，晚间负面公告一票否决 `{vetoed_cnt}` 只",
        "---",
    ]

    if open_pos_lines:
        lines.append("**🛡️ 现有持仓明日操作纪律（优先处理）：**")
        lines.extend(open_pos_lines)
        lines.append("---")

    if watchlist_veto_lines:
        lines.append("**🚨 自选池晚间负面公告预警：**")
        lines.extend(watchlist_veto_lines)
        lines.append("---")

    if state == "S0_MELTDOWN":
        lines.append("🔴 **S0 退潮熔断锁死**：明日轨一仓位上限 `0%`，空仓管住手！")
    else:
        valid = signals_df[signals_df["neg_flag"] == 0] if not signals_df.empty else pd.DataFrame()
        if valid.empty:
            lines.append("⚪ 今日无通过全部硬门禁的候选标的，明日空仓观望。")
        else:
            lines.append(f"**明日作战候选池（共 {len(valid)} 只，仅作模拟/人工盘口辅助）**：")
            for _, r in valid.iterrows():
                reg_icon = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}.get(str(r.get("reg_status")), "⚪")
                px_val = float(r.get("price_raw") or 0.0)
                one_lot = px_val * 100.0
                cash_tag = ""
                if avail_cash_yuan is not None and one_lot > 0:
                    if one_lot > avail_cash_yuan:
                        cash_tag = f" ｜ ⚠️**1手约`{one_lot:.0f}元`超当前可用现金(`{avail_cash_yuan:.0f}元`)，需先腾仓**"
                    else:
                        cash_tag = f" ｜ 1手约`{one_lot:.0f}元`"
                lines.append(
                    f"- **`{r['code']}` {r['name']}**（{r['track']} · {r['role']} · {r['stage']}）\n"
                    f"  题材：`{r['theme_tier']}` ｜ 潜龙分 `{float(r['capital_score']):.1f}` ｜ {reg_icon} 异动余量 `{float(r['boards_left']):.1f}板` ｜ 催化 `{r['catalyst_tag']}`\n"
                    f"  明日09:25剧本：**`{float(r['open_min_px']):.2f} ~ {float(r['open_max_px']):.2f}元`**（额 `{float(r['auc_amt_min_yi']):.2f}~{float(r['auc_amt_max_yi']):.2f}亿`）｜ 仓位上限 `{float(r['pos_cap'])*100:.0f}%`{cash_tag}"
                )
        vetoed = signals_df[signals_df["neg_flag"] == 1] if not signals_df.empty else pd.DataFrame()
        if not vetoed.empty:
            v_str = "、".join(f"{r['code']}{r['name']}" for _, r in vetoed.iterrows())
            lines.append(f"🚨 **晚间负面公告红牌否决**：{v_str}（明日禁买）")

    if reversal_df is not None and not reversal_df.empty:
        lines.append("---")
        lines.append(f"**📈 底部/回踩反转波段候选（轨三 · 共 {len(reversal_df)} 只，适合回踩低吸收割一波）**：")
        for _, rr in reversal_df.head(5).iterrows():
            n3 = float(rr.get("main_net_3d_yi") or 0.0)
            lines.append(
                f"- **`{rr['code']}` {rr['name']}**（{rr['industry']} · `{rr['pattern_tag']}` · 评分 `{float(rr['score']):.1f}`）\n"
                f"  收盘 `{float(rr['close_raw']):.2f}`（`{float(rr['pct']):+.2f}%`｜60日回撤 `{float(rr['drawdown_60d']):.1f}%`｜量比 `{float(rr['vol_ratio']):.2f}x`｜3日主力 `{n3:+.2f}亿`）\n"
                f"  低吸区 **`{float(rr['entry_min_px']):.2f}~{float(rr['entry_max_px']):.2f}`** ｜ 止损 `{float(rr['stop_loss_px']):.2f}` ｜ 目标 `{float(rr['target_px']):.2f}`（盈亏比 `{float(rr['rr_ratio']):.1f}`）"
            )

    if second_wave_lines:
        lines.append("---")
        lines.extend(second_wave_lines)

    if rps_trend_lines:
        lines.append("---")
        lines.extend(rps_trend_lines)

    lines.append("---")
    lines.append("⚠️ *纪律提醒：当前 0/41 机械开盘买点通过7年准入，严禁09:25盲目挂单，须等明日09:25推送后再结合09:30–10:30分时承接确认。*")
    if dashboard_url:
        lines.append(f"🔗 [打开在线作战工作台]({dashboard_url})")
    return title, header_color, "\n".join(lines)


def format_auction_card_markdown(
    trade_date: str,
    decisions_df: pd.DataFrame,
    elapsed: float,
    dashboard_url: str = "",
    second_wave_lines: list[str] | None = None,
) -> tuple[str, str, str]:
    """Build (title, header_color, markdown) for 09:25:15 Feishu auction alert."""
    go_df = decisions_df[decisions_df["decision"] == "GO"] if not decisions_df.empty else pd.DataFrame()
    pass_df = decisions_df[decisions_df["decision"] != "GO"] if not decisions_df.empty else pd.DataFrame()
    go_cnt, pass_cnt = len(go_df), len(pass_df)

    header_color = "green" if go_cnt > 0 else "grey"
    title = f"[09:25 竞价定盘 {trade_date}] ✅ GO={go_cnt} ｜ ❌ PASS={pass_cnt}"

    lines = [f"耗时 `{elapsed:.2f}s` 完成静态竞价过滤（10:30 后未触发买点强制关闸）："]
    if not go_df.empty:
        lines.append("**✅ 通过静态竞价（进入 09:30–10:30 分时承接观察）：**")
        for _, r in go_df.iterrows():
            lines.append(
                f"- **`{r['code']}` {r['name']}**（{r['track']}）开 `{r['open_px']}`（`{r['open_pct']:+.2f}%`），竞价额 `{r['auc_amt_yi']:.2f}亿` — {r['reason']}"
            )
        lines.append(
            "\n**📌 09:30–10:30 买入确认 4 条铁律（缺一不可）：**\n"
            "1. 开盘前 15 分钟回踩**不破分时均价线**且不翻绿（一字首开严禁水下买）；\n"
            "2. 所属主题材有 ≥2 只跟风主动拉升、题材龙头无跳水；\n"
            "3. 突破早盘高点放量承接，或 10:30 前充分换手回封确认；\n"
            "4. 轨一单票仓位严格 **≤10%–12%**，当日新开仓 ≤1–2 只。"
        )
    else:
        lines.append("⚪ **今日 0 只标的通过 09:25 竞价门槛，管住手空仓休息！**")

    if not pass_df.empty:
        lines.append("\n**❌ 自动否决 PASS（严禁手痒追买）：**")
        for _, r in pass_df.iterrows():
            lines.append(f"- `{r['code']}` {r['name']}：{r['reason']}")

    if second_wave_lines:
        lines.append("\n---")
        lines.extend(second_wave_lines)

    if dashboard_url:
        lines.append(f"\n🔗 [打开在线工作台]({dashboard_url})")
    return title, header_color, "\n".join(lines)
