from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
import math
import os
import re
import threading
from typing import Any

import pandas as pd

from src.infra.http_client import build_session
from src.infra.logger import get_logger
from src.infra.storage import OpsDB

log = get_logger("bot.memory_manager")

MEMORY_ECONOMY_MODEL = "deepseek-v4-1-flash-economy-261017"
VALID_CATEGORIES = ("USER_PREF", "TRADE_LESSON", "STOCK_THESIS")

# Default seed profiles reflecting user's stated small-capital dual-track strategy & Main-Board-only account permission
DEFAULT_SEED_PREF = (
    "交易风格与仓位规划：当前资金体量偏小、目标以小博大，主仓聚焦短线情绪周期与筹码博弈；"
    "同时预留小部分仓位做长线底仓，待后期盈利筹码变多后逐步加大长线仓位比例。"
)
DEFAULT_SEED_PERMISSION = (
    "账户交易权限红线：目前仅开通沪深主板（60/00开头）权限，暂未开通创业板（30开头）、科创板（688开头）与北交所权限；"
    "严禁推荐买入无法交易的 300/688/北交所标的（仅可在分析板块整体热度时顺带提及）。"
)

# Regex detecting pure ephemeral market snapshots that MUST NEVER enter long-term memory
_EPHEMERAL_RE = re.compile(
    r"(今日|今天|昨日|昨天|周五|本周|最新|目前|实时).{0,8}(涨停|跌停|连板|成交额|收报|现价|高开|低开|溢价|晋级率|竞价|涨了|跌了)"
)

_MEM_WRITE_LOCK = threading.Lock()
_MEM_BG_EXECUTOR = ThreadPoolExecutor(max_workers=1)


def get_memory_model() -> str:
    return (os.getenv("LLM_MEMORY_MODEL") or MEMORY_ECONOMY_MODEL).strip()


def _call_economy_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 800,
    disable_thinking: bool = True,
) -> str:
    """Fast, low-cost economy LLM call dedicated to background memory filtering, consolidation, and Red-Team critic."""
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    if not api_key:
        return ""
    base_url = (os.getenv("LLM_BASE_URL") or "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    model = get_memory_model()
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if disable_thinking:
        payload["thinking"] = {"type": "disabled"}
    try:
        with build_session(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        ) as s:
            r = s.post(f"{base_url}/chat/completions", json=payload, timeout=30)
            if r.status_code in (400, 422) and disable_thinking:
                payload.pop("thinking", None)
                r = s.post(f"{base_url}/chat/completions", json=payload, timeout=30)
            r.raise_for_status()
            j = r.json()
        return str(j["choices"][0]["message"].get("content") or "").replace("\ufffd", "").strip()
    except Exception as exc:
        log.warning("Memory economy LLM call failed (%s): %s", model, exc)
        return ""


def _parse_json_block(raw: str) -> Any:
    if not raw:
        return None
    cleaned = raw.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        # Fallback: locate first { or [
        for start_ch, end_ch in (("{", "}"), ("[", "]")):
            i = cleaned.find(start_ch)
            j = cleaned.rfind(end_ch)
            if i != -1 and j > i:
                try:
                    return json.loads(cleaned[i : j + 1])
                except Exception:
                    continue
    return None


def ensure_seed_memories(ops: OpsDB | None = None) -> None:
    """Seed user's core trading style & Main-Board permission profile idempotently."""
    ops = ops or OpsDB()
    existing = ops.query_df("SELECT content FROM bot_memory_items WHERE category = 'USER_PREF'")
    all_texts = " ".join(existing["content"].astype(str).tolist()) if not existing.empty else ""
    if "交易风格与仓位规划" not in all_texts and existing.empty:
        ops.add_memory_item(
            category="USER_PREF",
            content=DEFAULT_SEED_PREF,
            entity_code="",
            salience=0.95,
            valid_until="",
            source="seed",
            chat_id="global",
        )
        log.info("Seeded default USER_PREF core profile into ops.db")
    if "账户交易权限红线" not in all_texts and "暂未开通创业板" not in all_texts:
        ops.add_memory_item(
            category="USER_PREF",
            content=DEFAULT_SEED_PERMISSION,
            entity_code="",
            salience=0.96,
            valid_until="",
            source="seed",
            chat_id="global",
        )
        log.info("Seeded Main-Board-only account permission rule into ops.db")


def compute_effective_score(
    category: str,
    salience: float,
    updated_at: str,
    access_count: int = 0,
    now: datetime | None = None,
) -> float:
    """Ebbinghaus-inspired decay score tailored to financial memory categories."""
    now = now or datetime.now()
    try:
        dt = datetime.strptime(str(updated_at)[:19], "%Y-%m-%d %H:%M:%S")
        age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
    except Exception:
        age_days = 0.0

    if category == "USER_PREF":
        lam = 0.0  # Core user preferences do not decay over time
    elif category == "TRADE_LESSON":
        lam = 0.00385  # ~180-day half-life
    else:
        # STOCK_THESIS decays fast unless refreshed (~15-day half-life)
        lam = 0.0462

    boost = 1.0 + 0.15 * math.log1p(max(0, int(access_count)))
    return float(salience) * math.exp(-lam * age_days) * boost


def is_ephemeral_market_fact(text: str) -> bool:
    """Hard gate blocking short-lived market prices/streaks from polluting long-term memory."""
    s = (text or "").strip()
    if not s or len(s) < 6:
        return True
    if _EPHEMERAL_RE.search(s) and not any(k in s for k in ("记住", "教训", "规律", "原则", "纪律", "风格", "仓位", "偏好", "跟踪", "长线", "短线")):
        return True
    return False


def get_working_memory_context(
    chat_id: str | None,
    keep_recent_msgs: int = 8,
    ops: OpsDB | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """L1 Working Memory: returns (rolling_summary, recent_verbatim_messages)."""
    if not chat_id:
        return "", []
    ops = ops or OpsDB()
    summary, last_sum_id = ops.get_session_summary(chat_id)
    rows = ops.get_recent_chat_history_with_ids(chat_id, limit_msgs=keep_recent_msgs + 4)
    if not rows:
        return summary, []
    # Keep messages strictly after last_sum_id, capped at keep_recent_msgs
    fresh = [r for r in rows if r["id"] > last_sum_id]
    if not fresh:
        fresh = rows[-min(4, len(rows)) :]
    today_ymd = datetime.now().strftime("%Y-%m-%d")
    recent: list[dict[str, str]] = []
    for r in fresh[-keep_recent_msgs:]:
        ts = str(r.get("created_at") or "").strip()
        content = str(r["content"] or "")
        if ts:
            msg_date = ts[:10]
            hhmm = ts[11:16] if len(ts) >= 16 else ""
            if msg_date != today_ymd:
                prefix = f"[往日历史 {msg_date} {hhmm} · 非今日]\n"
                content = prefix + content
            elif r["role"] == "user":
                # Only tag same-day USER turns with [今日 HH:MM]; never prefix assistant turns
                # so the LLM does not mimic `[今日 14:05] ## 标题` and break Markdown headings!
                content = f"[今日 {hhmm}] " + content
        recent.append({"role": r["role"], "content": content})
    return summary, recent


def maybe_compress_session_summary(chat_id: str, ops: OpsDB | None = None) -> bool:
    """Compress older L1 turns into bot_session_summary when unsummarized turns exceed 10 messages."""
    ops = ops or OpsDB()
    summary, last_sum_id = ops.get_session_summary(chat_id)
    rows = ops.get_recent_chat_history_with_ids(chat_id, limit_msgs=30)
    unsummarized = [r for r in rows if r["id"] > last_sum_id]
    if len(unsummarized) <= 10:
        return False

    # Summarize all except the latest 6 messages so recent context stays verbatim
    to_compress = unsummarized[:-6]
    if not to_compress:
        return False

    transcript = "\n".join(
        f"{'用户' if r['role'] == 'user' else '助理'}：{r['content'][:320]}"
        for r in to_compress
    )
    sys_p = (
        "你是会话摘要压缩器。请把【已有摘要】与【新增历史对话】合并压缩为 220 字以内的中文摘要。\n"
        "只保留：用户正在研究哪些股票/主题、用户提出的核心疑问与前提条件、助理给出的关键结论框架。\n"
        "硬红线：①必须严格区分“助理建议操作”与“用户已确认成交”，除非用户明确说出已成交的价格/股数，否则一律写“助理建议清仓/止损（待执行）”，严禁把建议错写成“已清仓/已止损/已买入”；"
        "②严禁在摘要里保留易过期的具体可用现金数字或旧持仓股数（账户资金与持仓股数以数据库实时锚点为准）；\n"
        "严禁照抄过时的盘口价格细节，不要输出多余寒暄，确保句子完整不被截断。"
    )
    user_p = f"【已有摘要】\n{summary or '（无）'}\n\n【新增历史对话】\n{transcript}"
    new_sum = _call_economy_llm(sys_p, user_p, max_tokens=500, disable_thinking=True)
    if new_sum:
        ops.save_session_summary(chat_id, new_sum, to_compress[-1]["id"])
        log.info("Compressed L1 session summary for chat=%s up to msg_id=%d", chat_id, to_compress[-1]["id"])
        return True
    return False


def build_memory_prompt_block(
    user_query: str = "",
    mentioned_codes: list[str] | None = None,
    ops: OpsDB | None = None,
) -> str:
    """Build L2 Core Profile + L3 Ranked Long-Term Memory + Watchlist block for System/User injection."""
    ops = ops or OpsDB()
    ensure_seed_memories(ops)
    df = ops.list_active_memories()
    today = datetime.now().strftime("%Y-%m-%d")
    now = datetime.now()
    codes_set = {c.strip() for c in (mentioned_codes or []) if c}
    q_low = (user_query or "").lower()

    prefs: list[tuple[float, int, str]] = []
    lessons: list[tuple[float, int, str]] = []
    theses: list[tuple[float, int, str, bool]] = []

    # Cross-check live OPEN positions so stale holding-sync memories for CLOSED stocks NEVER leak into prompts!
    open_codes: set[str] = set()
    try:
        op_df = ops.query_df("SELECT code FROM positions WHERE status = 'OPEN'")
        if not op_df.empty:
            open_codes = {str(x).strip() for x in op_df["code"].tolist() if x}
    except Exception:
        pass

    for _, r in df.iterrows():
        valid_until = str(r.get("valid_until") or "").strip()
        if valid_until and valid_until < today:
            continue
        cat = str(r["category"])
        mid = int(r["id"])
        ent = str(r.get("entity_code") or "").strip()
        src = str(r.get("source") or "").strip()
        content = str(r["content"]).strip()
        if cat == "STOCK_THESIS" and ent and ent not in open_codes:
            if src == "position_sync" or content.startswith(("持仓新增", "持仓改轨")):
                continue
        score = compute_effective_score(
            cat,
            float(r.get("salience") or 0.7),
            str(r.get("updated_at") or ""),
            int(r.get("access_count") or 0),
            now=now,
        )
        if cat == "USER_PREF":
            prefs.append((score, mid, content))
        elif cat == "TRADE_LESSON":
            if score >= 0.25:
                lessons.append((score, mid, content))
        elif cat == "STOCK_THESIS":
            # Boost thesis if directly related to current query stock/keyword
            boost = 0.0
            if ent and ent in codes_set:
                boost += 1.0
            if ent and ent in q_low:
                boost += 0.8
            if any(tok in content.lower() for tok in re.findall(r"[\u4e00-\u9fa5]{2,}", q_low)[:6]):
                boost += 0.35
            if score + boost >= 0.30:
                tag = f"[{ent}] " if ent else ""
                exp = f" (有效至{valid_until})" if valid_until else ""
                theses.append((score + boost, mid, f"{tag}{content}{exp}", boost >= 0.35))

    prefs.sort(key=lambda x: x[0], reverse=True)
    lessons.sort(key=lambda x: x[0], reverse=True)
    theses.sort(key=lambda x: x[0], reverse=True)

    sel_prefs = prefs[:8]
    sel_lessons = lessons[:4]
    sel_theses = theses[:4]
    # Only reinforce access_count on strongly matched STOCK_THESIS items so unused items naturally decay!
    touched_ids = [x[1] for x in sel_theses if x[3]]
    if touched_ids:
        try:
            ops.touch_memory_items(touched_ids)
        except Exception:
            pass

    lines: list[str] = []
    if sel_prefs:
        lines.append("【L2 用户核心交易画像（永久常驻偏好，回答必须严格贴合）】")
        for _, mid, txt in sel_prefs:
            lines.append(f"- (#{mid}) {txt}")
    if sel_lessons:
        lines.append("【L3 实战复盘教训（优先避坑）】")
        for _, mid, txt in sel_lessons:
            lines.append(f"- (#{mid}) {txt}")
    if sel_theses:
        lines.append("【L3 近期个股/主线跟踪笔记（仅供参考，现价与最新走势必须以工具实时查询为准）】")
        for _, mid, txt, _ in sel_theses:
            lines.append(f"- (#{mid}) {txt}")

    wl = ops.list_watchlist()
    if not wl.empty:
        short_wl = wl[wl["bucket"] == "SHORT"]
        long_wl = wl[wl["bucket"] == "LONG"]
        wl_parts = []
        if not short_wl.empty:
            wl_parts.append("短线池：" + "、".join(f"{r['code']}{r['name']}" for _, r in short_wl.head(8).iterrows()))
        if not long_wl.empty:
            wl_parts.append(
                "长线底仓池："
                + "、".join(
                    f"{r['code']}{r['name']}(目标低吸{r['target_buy_px']}元)"
                    if pd.notna(r.get("target_buy_px")) and float(r.get("target_buy_px") or 0) > 0
                    else f"{r['code']}{r['name']}"
                    for _, r in long_wl.head(8).iterrows()
                )
            )
        if wl_parts:
            lines.append("【用户自选池】" + " ｜ ".join(wl_parts))

    return "\n".join(lines)


def govern_memory_turn(
    chat_id: str,
    user_text: str,
    assistant_reply: str,
    ops: OpsDB | None = None,
) -> dict[str, int]:
    """Write Gate + Mem0-style ADD/UPDATE/DELETE/NOOP governance using economy LLM."""
    ops = ops or OpsDB()
    ensure_seed_memories(ops)

    # Fast pre-filter: skip pure short greetings or trivial acknowledgements
    if len(user_text.strip()) < 6:
        return {"added": 0, "updated": 0, "deleted": 0}

    with _MEM_WRITE_LOCK:
        active_df = ops.list_active_memories()
        existing_lines = [
            f"- id={int(r['id'])} | {r['category']} | code={r['entity_code'] or '-'} | {r['content']}"
            for _, r in active_df.head(30).iterrows()
        ]
        existing_txt = "\n".join(existing_lines) if existing_lines else "（暂无已有记忆）"

        sys_p = """你是金融投资 AI 助理的【记忆筛选与清洗网关】（参考 Mem0 + Zep 双时效原则）。
你的任务是从本轮对话中判断是否有值得长期保存的“用户级高价值信息”，并输出严格 JSON 数组 `actions`。

【严格准入规则（宁缺毋滥！）】：
1. **绝对禁止写入（必须忽略/NOOP）**：
   - 任何瞬时行情、股价、涨跌幅、今日连板数、昨日成交额、今日竞价价、AI 自己输出的分析结论；
   - 普通一次性查询（如“帮我查下中兴通讯”、“看看大盘”）。
2. **仅允许写入以下 3 类（必须来自用户的明确表达或反馈）**：
   - `USER_PREF`：用户透露的资金量级、单票仓位上限、风险偏好、交易风格（短线/长线比例）、禁碰雷区、回答格式偏好；
   - `TRADE_LESSON`：用户总结的交易教训、用户对机器人分析逻辑的明确纠偏；
   - `STOCK_THESIS`：用户明确表示正在持续跟踪某只股票/某条长线逻辑（附 6 位代码若能确定，默认有效期 21 天）。
3. **冲突处理**：
   - 如果新信息更新/推翻了已有某条记忆（如资金量从10万改为20万），必须用 `UPDATE` 并填 `target_id`；
   - 如果用户明确说不再关注某事，用 `DELETE` 并填 `target_id`；
   - 如果已有记忆已经涵盖，直接返回空数组 `{"actions": []}`！

输出格式（严格 JSON，不要额外解释）：
{"actions": [{"op": "ADD|UPDATE|DELETE", "target_id": null或整数, "category": "USER_PREF|TRADE_LESSON|STOCK_THESIS", "entity_code": "6位代码或空字符串", "content": "精炼的一句话事实(<=80字)", "salience": 0.75, "ttl_days": 0或21}]}"""

        pos_anchor_txt = "（当前空仓）"
        try:
            open_pos_df = ops.query_df(
                "SELECT code, name, shares, entry_price, entry_date, track FROM positions WHERE status = 'OPEN' ORDER BY pos_id ASC"
            )
            if not open_pos_df.empty:
                pos_anchor_txt = "；".join(
                    f"{r['code']}{r['name']}({int(r.get('shares') or 0)}股@{float(r.get('entry_price') or 0):.2f}/建仓{str(r.get('entry_date') or '')[:10]}/{r.get('track')})"
                    for _, r in open_pos_df.iterrows()
                )
        except Exception:
            pass
        user_p = (
            f"【数据库实时持仓权威事实（写STOCK_THESIS股数/成本必须严格以此为准，严禁采信回复中的旧数字或口误）】\n{pos_anchor_txt}\n\n"
            f"【当前活跃长期记忆】\n{existing_txt}\n\n"
            f"【本轮用户原话】\n{user_text[:800]}\n\n"
            f"【本轮助理回复摘要】\n{assistant_reply[:800]}"
        )
        raw = _call_economy_llm(sys_p, user_p, max_tokens=600, disable_thinking=True)
        parsed = _parse_json_block(raw)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("actions"), list):
            return {"added": 0, "updated": 0, "deleted": 0}

        stats = {"added": 0, "updated": 0, "deleted": 0}
        active_ids = set(active_df["id"].astype(int).tolist()) if not active_df.empty else set()
        today = datetime.now()

        for act in parsed["actions"][:4]:
            if not isinstance(act, dict):
                continue
            op = str(act.get("op") or "").upper()
            cat = str(act.get("category") or "").upper()
            content = str(act.get("content") or "").strip()
            ent = re.sub(r"\D", "", str(act.get("entity_code") or ""))[:6]
            target_id = act.get("target_id")
            salience = min(1.0, max(0.3, float(act.get("salience") or 0.75)))

            if op == "DELETE" and target_id and int(target_id) in active_ids:
                ops.set_memory_status(int(target_id), "deleted")
                stats["deleted"] += 1
                continue

            if cat not in VALID_CATEGORIES or not content or is_ephemeral_market_fact(content):
                continue

            ttl_days = int(act.get("ttl_days") or 0)
            if cat == "STOCK_THESIS" and ttl_days <= 0:
                ttl_days = 21
            valid_until = (today + timedelta(days=ttl_days)).strftime("%Y-%m-%d") if ttl_days > 0 else ""

            if op == "UPDATE" and target_id and int(target_id) in active_ids:
                new_id = ops.add_memory_item(
                    category=cat,
                    content=content,
                    entity_code=ent,
                    salience=salience,
                    valid_until=valid_until,
                    source="auto",
                    chat_id=chat_id or "global",
                )
                ops.supersede_memory_item(int(target_id), new_id)
                stats["updated"] += 1
            elif op == "ADD":
                # Simple exact/substring duplicate guard
                if not active_df.empty and any(content in str(x) or str(x) in content for x in active_df["content"].tolist()):
                    continue
                ops.add_memory_item(
                    category=cat,
                    content=content,
                    entity_code=ent,
                    salience=salience,
                    valid_until=valid_until,
                    source="auto",
                    chat_id=chat_id or "global",
                )
                stats["added"] += 1

        if sum(stats.values()) > 0:
            log.info("Memory governance applied: %s", stats)
        return stats


def schedule_background_memory_tasks(
    chat_id: str | None,
    user_text: str,
    assistant_reply: str,
    model: str = "",
    tool_codes: list[str] | None = None,
) -> None:
    """Run L1 summary compression + L3 write-gate + live prediction extraction serially in background."""
    if not chat_id:
        return

    def _worker() -> None:
        try:
            ops = OpsDB()
            maybe_compress_session_summary(chat_id, ops=ops)
            govern_memory_turn(chat_id, user_text, assistant_reply, ops=ops)
            from src.bot.prediction_tracker import record_predictions_from_turn

            record_predictions_from_turn(
                chat_id,
                user_text,
                assistant_reply,
                model=model,
                ops=ops,
                tool_codes=tool_codes,
            )
        except Exception as exc:
            log.warning("Background memory/prediction worker error: %s", exc)

    _MEM_BG_EXECUTOR.submit(_worker)


def run_memory_consolidation(ops: OpsDB | None = None) -> dict[str, int]:
    """Nightly sleep-time consolidation: hard-expire TTL, decay-prune stale items, merge bloated buckets."""
    ops = ops or OpsDB()
    ensure_seed_memories(ops)
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    expired = 0
    decayed = 0
    merged = 0

    with _MEM_WRITE_LOCK:
        df = ops.list_active_memories()
        for _, r in df.iterrows():
            mid = int(r["id"])
            cat = str(r["category"])
            vu = str(r.get("valid_until") or "").strip()
            if vu and vu < today:
                ops.set_memory_status(mid, "archived")
                expired += 1
                continue
            score = compute_effective_score(
                cat,
                float(r.get("salience") or 0.7),
                str(r.get("updated_at") or ""),
                int(r.get("access_count") or 0),
                now=now,
            )
            if cat != "USER_PREF" and score < 0.20:
                ops.set_memory_status(mid, "archived")
                decayed += 1

        # Merge bloated categories (> 6 active items) via economy LLM, preserving entity_code for STOCK_THESIS!
        df2 = ops.list_active_memories()
        for cat in VALID_CATEGORIES:
            sub = df2[df2["category"] == cat]
            if len(sub) <= 6:
                continue
            groups = (
                [(str(ec or ""), grp) for ec, grp in sub.groupby("entity_code", dropna=False) if len(grp) > 3]
                if cat == "STOCK_THESIS"
                else [("", sub)]
            )
            for ent_code, grp in groups:
                items_txt = "\n".join(f"- id={int(r['id'])}: {r['content']}" for _, r in grp.iterrows())
                sys_p = (
                    f"你是记忆整理器。请把下面过于零散的 `{cat}` 记忆合并去重，压缩为 2-4 条高度精炼、无冲突的新记忆。\n"
                    '严格输出 JSON：{"merged": [{"content": "...", "salience": 0.8}]}'
                )
                raw = _call_economy_llm(sys_p, items_txt, max_tokens=500, disable_thinking=True)
                parsed = _parse_json_block(raw)
                if isinstance(parsed, dict) and isinstance(parsed.get("merged"), list) and parsed["merged"]:
                    vu = (now + timedelta(days=21)).strftime("%Y-%m-%d") if cat == "STOCK_THESIS" else ""
                    new_ids = []
                    for item in parsed["merged"][:4]:
                        c = str(item.get("content") or "").strip()
                        if c:
                            nid = ops.add_memory_item(
                                category=cat,
                                content=c,
                                entity_code=ent_code,
                                salience=float(item.get("salience") or 0.8),
                                valid_until=vu,
                                source="consolidated",
                            )
                            new_ids.append(nid)
                    if new_ids:
                        for old_id in grp["id"].astype(int).tolist():
                            ops.supersede_memory_item(old_id, new_ids[0])
                            merged += 1

        # Clean up heavy tool_context blobs from chat history older than 30 days
        pruned_ctx = ops.cleanup_old_chat_tool_context(keep_days=30)

    res = {"expired": expired, "decayed": decayed, "merged": merged, "pruned_ctx": pruned_ctx}
    log.info("Nightly memory consolidation finished: %s", res)
    return res


def manual_add_memory(text: str, ops: OpsDB | None = None) -> tuple[int, str]:
    ops = ops or OpsDB()
    clean = re.sub(r"^(请)?(帮我)?记住[：:\s]*", "", text.strip()).strip()
    if not clean:
        return 0, "请告诉我需要记住的具体内容，例如：`记住：我总资金15万，单票最多2万`。"
    cat = "USER_PREF"
    vu = ""
    if any(k in clean for k in ("教训", "踩坑", "复盘", "下次注意")):
        cat = "TRADE_LESSON"
    elif re.search(r"\b\d{6}\b", clean) or any(k in clean for k in ("跟踪", "逻辑", "基本面")):
        cat = "STOCK_THESIS"
        vu = (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d")
    ent_m = re.search(r"\b(\d{6})\b", clean)
    ent = ent_m.group(1) if ent_m else ""
    mid = ops.add_memory_item(
        category=cat,
        content=clean,
        entity_code=ent,
        salience=0.92,
        valid_until=vu,
        source="manual",
    )
    return mid, f"已写入长期记忆 **`#{mid}`**（分类：`{cat}`{'｜有效至 ' + vu if vu else '｜长期有效'}）：\n> {clean}"


def manual_forget_memory(target: str, ops: OpsDB | None = None) -> str:
    ops = ops or OpsDB()
    t = re.sub(r"^(请)?(帮我)?(忘掉|忘记|删除记忆)[：:\s#]*", "", target.strip()).strip()
    if not t:
        return "请指定要忘掉的记忆编号或关键词，例如：`忘掉 3` 或 `忘掉 中兴`。"
    df = ops.list_active_memories()
    if df.empty:
        return "当前没有活跃的长期记忆。"

    if t.isdigit():
        mid = int(t)
        hit = df[df["id"] == mid]
        if hit.empty:
            return f"未找到活跃记忆 `#{mid}`，可发 `查看记忆` 确认编号。"
        ops.set_memory_status(mid, "deleted")
        return f"已删除记忆 **`#{mid}`**：{hit['content'].iloc[0]}"

    hits = df[df["content"].str.contains(re.escape(t), case=False, na=False) | df["entity_code"].str.contains(re.escape(t), na=False)]
    if hits.empty:
        return f"未找到包含 `{t}` 的活跃记忆。"
    removed = []
    for _, r in hits.iterrows():
        ops.set_memory_status(int(r["id"]), "deleted")
        removed.append(f"- `#{int(r['id'])}` {r['content']}")
    return f"已删除 {len(removed)} 条相关记忆：\n" + "\n".join(removed)


def format_memories_for_user(chat_id: str | None = None, ops: OpsDB | None = None) -> str:
    ops = ops or OpsDB()
    ensure_seed_memories(ops)
    df = ops.list_active_memories()
    today = datetime.now().strftime("%Y-%m-%d")
    now = datetime.now()

    lines = ["**🧠 当前 AI 助理已记住的三层记忆清单**（随时可发 `记住：xxx` 新增、`忘掉 编号` 删除、`整理记忆` 立即清洗）：\n"]
    cat_labels = {
        "USER_PREF": "📌 L2 核心交易画像与偏好（永久常驻）",
        "TRADE_LESSON": "📝 L3 实战复盘教训（180天半衰期）",
        "STOCK_THESIS": "🔎 L3 个股/主线跟踪笔记（带有效期自动过期）",
    }
    for cat in VALID_CATEGORIES:
        sub = df[df["category"] == cat]
        lines.append(f"**{cat_labels[cat]}**")
        if sub.empty:
            lines.append("- *（暂无）*")
        else:
            for _, r in sub.iterrows():
                vu = str(r.get("valid_until") or "").strip()
                if vu and vu < today:
                    continue
                sc = compute_effective_score(cat, float(r["salience"]), str(r["updated_at"]), int(r["access_count"]), now=now)
                code_tag = f"`{r['entity_code']}` " if r["entity_code"] else ""
                exp_tag = f" *(有效至 {vu})*" if vu else ""
                lines.append(f"- **`#{int(r['id'])}`** {code_tag}{r['content']}{exp_tag} `权重 {sc:.2f}`")
        lines.append("")

    wl = ops.list_watchlist()
    if not wl.empty:
        lines.append("**⭐ 我的自选池**")
        for _, r in wl.iterrows():
            b_cn = "🔥短线" if r["bucket"] == "SHORT" else "🏛️长线底仓"
            note = f" — {r['note']}" if r["note"] else ""
            lines.append(f"- [{b_cn}] `{r['code']}` {r['name']}{note}")
        lines.append("")

    if chat_id:
        summary, _ = ops.get_session_summary(chat_id)
        if summary:
            lines.append(f"**💬 L1 当前会话滚动摘要**\n> {summary}")

    return "\n".join(lines).strip()
