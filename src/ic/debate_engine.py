from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid

from src.ic.fact_builder import build_ic_fact_bundle
from src.ic.personas import (
    build_agent_system_prompt,
    format_lessons_json_ids,
    get_agent_by_id,
    get_agent_weights,
    get_fixed_agents,
    get_ic_models,
    get_verified_lessons_for_agent,
    load_ic_config,
)
from src.ic.report_html import render_joint_report_html
from src.infra.http_client import build_session
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB

try:
    from dotenv import load_dotenv as _load_dotenv

    _load_dotenv(override=False)
except Exception:
    pass

log = get_logger("ic.debate_engine")

VALID_STANCES = ("STRONG_BUY", "BUY", "WATCH", "AVOID", "VETO")
VALID_RATINGS = ("STRONG_BUY", "BUY", "WATCH", "AVOID", "VETO", "DATA_BLOCKED")

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _call_ic_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str,
    temperature: float = 0.25,
    max_tokens: int = 4096,
    timeout: int = 90,
    disable_thinking: bool = False,
) -> str:
    """OpenAI-compatible LLM invocation for IC agents (supports reasoning models & fast non-thinking mode for L1)."""
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    if not api_key:
        raise RuntimeError("LLM_API_KEY 未配置，无法调用投委会大模型。")

    # When disable_thinking=True (L1 fast screen), low max_tokens is safe; otherwise enforce >= 2048 for reasoning models
    eff_max_tokens = max(512, int(max_tokens)) if disable_thinking else max(2048, int(max_tokens))
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": eff_max_tokens,
    }
    if disable_thinking:
        payload["thinking"] = {"type": "disabled"}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    with build_session(headers) as s:
        r = s.post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
        if r.status_code in (400, 422) and disable_thinking:
            payload.pop("thinking", None)
            payload["max_tokens"] = max(2048, eff_max_tokens)
            r = s.post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = (choices[0] or {}).get("message") or {}
    content = str(msg.get("content") or "").replace("\ufffd", "").strip()
    if not content:
        log.warning(
            "IC LLM returned empty content (model=%s, finish_reason=%s, reasoning_len=%d)",
            model,
            (choices[0] or {}).get("finish_reason"),
            len(str(msg.get("reasoning_content") or "")),
        )
    return content


def _extract_json_dict(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    m = _JSON_BLOCK_RE.search(s)
    cand = m.group(1) if m else ""
    if not cand:
        # Try last balanced {...}
        i = s.rfind("{")
        j = s.rfind("}")
        if i >= 0 and j > i:
            cand = s[i : j + 1]
    if not cand:
        return {}
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _norm_stance(raw: Any, default: str = "WATCH") -> str:
    s = str(raw or "").strip().upper()
    return s if s in VALID_STANCES else default


def run_l1_quick_screen(
    code: str,
    *,
    horizon: str = "MID_20D",
    as_of_date: str | None = None,
    pit_mode: bool = False,
    ops: OpsDB | None = None,
    wh: DuckDBWarehouse | None = None,
    llm_caller: Any = None,
) -> dict[str, Any]:
    """L1 Fast Risk Pre-Screen (single Econ-model call with Risk Hawk + Stage 0 Data Gate)."""
    ops = ops or OpsDB()
    wh = wh or DuckDBWarehouse()
    caller = llm_caller or _call_ic_llm
    _, econ_model = get_ic_models()

    bundle = build_ic_fact_bundle(
        code,
        as_of_date=as_of_date,
        pit_mode=pit_mode,
        enable_web_search=False,
        ops=ops,
        wh=wh,
    )
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sid = f"IC-L1-{bundle['code']}-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4]}"

    if bundle["fail_closed"]:
        verdict = {
            "decision": "DATA_BLOCKED",
            "final_rating": "DATA_BLOCKED",
            "risk_level": "HIGH",
            "summary": "数据体检闸门触发 Fail-Closed 熔断：" + "；".join(bundle["data_health_meta"]["fail_reasons"]),
            "pass_to_l2": False,
        }
    elif (bundle.get("risk_gate") or {}).get("status") == "RED":
        reds = (bundle.get("risk_gate") or {}).get("red_reasons") or []
        verdict = {
            "decision": "REJECT_VETO",
            "final_rating": "VETO",
            "risk_level": "HIGH",
            "summary": "Unified RiskGate 硬红牌直接拦截：" + "；".join(str(x) for x in reds),
            "pass_to_l2": False,
        }
    else:
        hawk = get_agent_by_id("risk_short_hawk") or {"id": "risk_short_hawk", "name": "周总", "system_prompt": "你是信用排雷官。"}
        lessons = get_verified_lessons_for_agent(
            "risk_short_hawk", ops=ops, regime_state=bundle["regime_state"], pattern_tags=bundle["pattern_tags"]
        )
        sys_p = build_agent_system_prompt(hawk, lessons)
        usr_p = (
            f"请对以下标的执行【L1 快速排雷预审】（耗时控制在极简输出，判断它是否值得消耗算力进入 L2 五人深度投委会）：\n\n"
            f"{bundle['fact_digest_md']}\n\n"
            f"请先用 3 句话一针见血点评核心风险与机会，然后务必在末尾输出 JSON 代码块：\n"
            f'```json\n{{"decision": "PASS_TO_L2|BORDERLINE|REJECT_VETO", "stance": "WATCH|AVOID|VETO", "risk_level": "LOW|MEDIUM|HIGH", "summary": "一句话定性"}}\n```'
        )
        if caller is _call_ic_llm:
            raw = caller(sys_p, usr_p, model=econ_model, temperature=0.15, max_tokens=700, timeout=30, disable_thinking=True)
        else:
            raw = caller(sys_p, usr_p, model=econ_model, temperature=0.15, max_tokens=700)
        parsed = _extract_json_dict(raw)
        dec = str(parsed.get("decision") or "BORDERLINE").upper()
        if dec not in ("PASS_TO_L2", "BORDERLINE", "REJECT_VETO"):
            dec = "BORDERLINE"
        verdict = {
            "decision": dec,
            "final_rating": "VETO" if dec == "REJECT_VETO" else "WATCH",
            "risk_level": str(parsed.get("risk_level") or "MEDIUM").upper(),
            "summary": str(parsed.get("summary") or raw[:180]).strip(),
            "raw_md": raw,
            "pass_to_l2": dec == "PASS_TO_L2",
        }

    ops.execute(
        """
        INSERT INTO ic_sessions
          (session_id, code, name, as_of_date, mode, horizon, data_health, data_health_json,
           regime_state, base_price, fact_digest_md, web_snapshot_json, final_rating, vetoed_by,
           verdict_md, graded_status, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'SKIP_L1', ?)
        """,
        (
            sid,
            bundle["code"],
            bundle["name"],
            bundle["as_of_date"],
            "L1_SCREEN",
            horizon,
            bundle["data_health"],
            json.dumps(bundle["data_health_meta"], ensure_ascii=False),
            bundle["regime_state"],
            bundle["base_price"],
            bundle["fact_digest_md"],
            json.dumps(bundle["web_snapshot"], ensure_ascii=False),
            verdict["final_rating"],
            "周总(L1排雷)" if verdict["final_rating"] == "VETO" else "",
            verdict["summary"],
            now_s,
        ),
    )
    return {
        "session_id": sid,
        "code": bundle["code"],
        "name": bundle["name"],
        "base_price": bundle["base_price"],
        "data_health": bundle["data_health"],
        "regime_state": bundle["regime_state"],
        **verdict,
    }


def _extract_valid_prices(text: str, base_price: float, min_ratio: float = 0.72, max_ratio: float = 1.30) -> list[float]:
    """Extract plausible stock price floats within [base*min_ratio, base*max_ratio], skipping MA20/5日/2.1亿 tokens."""
    if not text or base_price <= 0:
        return []
    cleaned = re.sub(r"\bMA\d+\b", " ", str(text), flags=re.IGNORECASE)
    cleaned = re.sub(r"\d+(?:\.\d+)?\s*(?:亿|万|%|倍|x|天|日|周|月|手|股|元以上)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(\d+\.\d+)\s*[-~～至]\s*(\d+\.\d+)", r"\1 \2", cleaned)
    lo_b, hi_b = base_price * min_ratio, base_price * max_ratio
    vals: list[float] = []
    for m in re.finditer(r"(?<![\d.-])(\d+\.\d{1,3})(?!\d)", cleaned):
        v = float(m.group(1))
        if lo_b <= v <= hi_b:
            vals.append(round(v, 2))
    return vals


def auto_setup_ic_watch_alerts(
    *,
    code: str,
    name: str,
    horizon: str,
    final_rating: str,
    base_price: float,
    entry_zone: str,
    stop_px: float,
    windvanes: list[str],
    ops: OpsDB,
) -> list[dict[str, Any]]:
    """Auto-create/update idempotent Feishu intraday price alerts for BUY / WATCH IC reports."""
    rating = str(final_rating or "").upper()
    if rating not in ("STRONG_BUY", "BUY", "WATCH") or base_price <= 0:
        return []

    created: list[dict[str, Any]] = []
    stop_hint = f"，硬止损 {stop_px:.2f}" if stop_px > 0 else ""

    def _upsert_ic_alert(direction: str, alert_type: str, trigger_px: float, action_text: str) -> dict[str, Any]:
        existing = ops.query_df(
            """
            SELECT alert_id FROM price_alerts
            WHERE code = ? AND status = 'ACTIVE' AND direction = ? AND action_text LIKE '[IC投委会%'
            ORDER BY alert_id DESC LIMIT 1
            """,
            (code, direction),
        )
        if not existing.empty:
            aid = int(existing["alert_id"].iloc[0])
            ops.execute(
                "UPDATE price_alerts SET trigger_px = ?, alert_type = ?, action_text = ?, name = ? WHERE alert_id = ?",
                (float(trigger_px), alert_type, action_text, name, aid),
            )
        else:
            aid = ops.add_price_alert(
                code=code,
                trigger_px=float(trigger_px),
                direction=direction,
                alert_type=alert_type,
                action_text=action_text,
                name=name,
            )
        return {
            "alert_id": aid,
            "code": code,
            "direction": direction,
            "alert_type": alert_type,
            "trigger_px": float(trigger_px),
            "action_text": action_text,
        }

    # 1. Dip-buy / pullback trigger (LTE, BUY_DIP) parsed from first segment of entry_zone
    primary_zone = re.split(r"[；;。]", str(entry_zone or ""))[0]
    zone_pxs = _extract_valid_prices(primary_zone, base_price, min_ratio=0.75, max_ratio=1.05)
    dip_px = 0.0
    if zone_pxs:
        lo_z, hi_z = min(zone_pxs), max(zone_pxs)
        if base_price > hi_z * 1.003:
            dip_px = hi_z
        elif lo_z <= base_price <= hi_z * 1.003:
            if rating in ("STRONG_BUY", "BUY") and (base_price - lo_z) / base_price >= 0.015:
                dip_px = round((lo_z + min(hi_z, base_price)) / 2.0, 2)
            elif lo_z < base_price * 0.995:
                dip_px = lo_z
    if dip_px > 0 and dip_px < base_price:
        lbl = "BUY区间低吸" if rating in ("STRONG_BUY", "BUY") else "WATCH低吸观察"
        act_t = f"[IC投委会-{rating}] 回踩{lbl}（参考区间 {primary_zone.strip()[:22]}{stop_hint}）"
        created.append(_upsert_ic_alert("LTE", "BUY_DIP", dip_px, act_t))

    # 2. Right-side breakout trigger (GTE, BREAKOUT) parsed from windvanes
    breakout_px = 0.0
    breakout_ctx = ""
    for wv in windvanes or []:
        if re.search(r"站上|站稳|突破|放量上穿|升级\s*BUY", str(wv), re.IGNORECASE):
            cand_pxs = _extract_valid_prices(str(wv), base_price, min_ratio=1.004, max_ratio=1.22)
            if cand_pxs:
                breakout_px = min(cand_pxs)
                breakout_ctx = str(wv).strip()[:42]
                break
    if breakout_px > base_price * 1.003:
        act_b = f"[IC投委会-{rating}] 右侧确认突破：{breakout_ctx}{stop_hint}"
        created.append(_upsert_ic_alert("GTE", "BREAKOUT", breakout_px, act_b))

    # 3. Ensure stock is tracked in watchlist without overwriting an existing user note
    try:
        wl_df = ops.list_watchlist()
        has_wl = (not wl_df.empty) and (code in set(wl_df["code"].astype(str).tolist()))
        if not has_wl:
            bucket = "LONG" if horizon == "LONG_60D" else "SHORT"
            ops.upsert_watchlist(
                code,
                name=name,
                bucket=bucket,
                note=f"[IC-{rating}] 买点:{primary_zone.strip()[:24]}{stop_hint}",
                target_buy_px=dip_px if dip_px > 0 else None,
            )
    except Exception as exc:
        log.warning("Auto watchlist sync skipped for %s: %s", code, exc)

    return created


def run_ic_debate(
    code: str,
    *,
    horizon: str = "MID_20D",
    mode: str = "L2_MID",
    as_of_date: str | None = None,
    pit_mode: bool = False,
    ops: OpsDB | None = None,
    wh: DuckDBWarehouse | None = None,
    llm_caller: Any = None,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute full L2 5-Agent Fixed-Persona Two-Round IC Debate with Hard Guardrails, Joint Report & DB Persistence."""
    ops = ops or OpsDB()
    wh = wh or DuckDBWarehouse()
    caller = llm_caller or _call_ic_llm
    pro_model, econ_model = get_ic_models()

    bundle = build_ic_fact_bundle(
        code,
        as_of_date=as_of_date,
        pit_mode=pit_mode,
        enable_web_search=not pit_mode,
        ops=ops,
        wh=wh,
    )
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sid = f"IC-{'PIT' if pit_mode else 'L2'}-{bundle['code']}-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4]}"

    agents = get_fixed_agents()
    weights = get_agent_weights(ops, regime_state=bundle["regime_state"], horizon=horizon)
    lessons_map = {
        a["id"]: get_verified_lessons_for_agent(
            a["id"], ops=ops, regime_state=bundle["regime_state"], pattern_tags=bundle["pattern_tags"]
        )
        for a in agents
    }

    # --- Fail-Closed Short-Circuit on Data Health FAIL ---
    if bundle["fail_closed"]:
        verdict_md = (
            f"### 🔴 Stage 0 数据体检熔断（Fail-Closed）\n"
            f"- 原因：{'；'.join(bundle['data_health_meta']['fail_reasons'])}\n"
            f"- 纪律：核心实时行情或公告未验证，禁止在盲区下给出任何可买入结论，本次自动锁定为 `DATA_BLOCKED`。"
        )
        ops.execute(
            """
            INSERT INTO ic_sessions
              (session_id, code, name, as_of_date, mode, horizon, data_health, data_health_json,
               regime_state, base_price, fact_digest_md, web_snapshot_json, final_rating, vetoed_by,
               pos_cap_pct, verdict_md, graded_status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 'FAIL', ?, ?, ?, ?, ?, 'DATA_BLOCKED', 'DATA_GATE', 0.0, ?, 'SKIP_FAIL', ?)
            """,
            (
                sid,
                bundle["code"],
                bundle["name"],
                bundle["as_of_date"],
                "PIT_BACKTEST" if pit_mode else mode,
                horizon,
                json.dumps(bundle["data_health_meta"], ensure_ascii=False),
                bundle["regime_state"],
                bundle["base_price"],
                bundle["fact_digest_md"],
                json.dumps(bundle["web_snapshot"], ensure_ascii=False),
                verdict_md,
                now_s,
            ),
        )
        return {
            "session_id": sid,
            "code": bundle["code"],
            "name": bundle["name"],
            "as_of_date": bundle["as_of_date"],
            "base_price": bundle["base_price"],
            "data_health": "FAIL",
            "final_rating": "DATA_BLOCKED",
            "vetoed_by": "DATA_GATE",
            "entry_zone": "",
            "target_px": 0.0,
            "stop_px": 0.0,
            "pos_cap_pct": 0.0,
            "windvanes": [],
            "verdict_md": verdict_md,
            "joint_report_md": verdict_md,
            "joint_report_html": "",
            "report_path": "",
            "opinions": [],
            "bundle": bundle,
        }

    # --- Round 1: Concurrent Independent Opening Positions ---
    r1_outputs: dict[str, str] = {}
    horizon_cn = {"SHORT_5D": "短线波段（3–10交易日）", "MID_20D": "中线波段（1–3个月）", "LONG_60D": "长线底仓（3–12个月）"}.get(horizon, horizon)

    def _run_r1(ag: dict[str, Any]) -> tuple[str, str]:
        aid = ag["id"]
        sys_p = build_agent_system_prompt(ag, lessons_map[aid], weight_info=weights[aid])
        pit_note = (
            "\n注意：当前为脱敏历史盲测，无外部联网新闻；如你负责产业成长维度，请明确说明仅基于给定财务/公告推演。"
            if pit_mode and aid == "industry_growth_trader"
            else ""
        )
        usr_p = (
            f"【第一轮：独立亮牌】本次投委会评估周期为：**{horizon_cn}**。{pit_note}\n"
            f"请严格基于以下【统一事实基线】输出你的首轮独立研判（控制在 280–420 字）：\n"
            f"1. 鲜明立场（STRONG_BUY/BUY/WATCH/AVOID/VETO）与核心逻辑；\n"
            f"2. 基于你的专业视角给出关键价位锚（买点/压力/止损或估值底）；\n"
            f"3. 预先向其他对手抛出 1–2 个最尖锐的质疑。\n\n"
            f"{bundle['fact_digest_md']}"
        )
        out = caller(sys_p, usr_p, model=pro_model, temperature=0.25, max_tokens=4096)
        return aid, out

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(_run_r1, ag) for ag in agents]
        for fut in as_completed(futs):
            aid, txt = fut.result()
            r1_outputs[aid] = txt

    # Build Round-1 Battlefield Digest for Round-2 Cross-Examination
    r1_summary_lines = ["【第一轮五方亮牌交锋摘要】"]
    for ag in agents:
        aid = ag["id"]
        r1_summary_lines.append(f"### {ag['name']}（{ag['title']}｜权重 {weights[aid]['weight']*100:.0f}%）\n{r1_outputs.get(aid, '')[:700]}")
    r1_digest = "\n\n".join(r1_summary_lines)

    # --- Round 2: Concurrent Cross-Examination & Structured Final Stance ---
    r2_outputs: dict[str, str] = {}
    r2_json: dict[str, dict[str, Any]] = {}

    def _run_r2(ag: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        aid = ag["id"]
        sys_p = build_agent_system_prompt(ag, lessons_map[aid], weight_info=weights[aid])
        extra_chair = (
            '\n你是投委会主席，JSON 必须额外包含 "final_rating", "pos_cap_pct"(0.0到0.25小数), "windvanes"(3到5条核心风向标字符串数组)。禁止无脑骑墙和稀泥：若多数专家一致看空应果断判 AVOID，若无排雷硬伤且多数看多且赔率清晰应果断判 BUY。'
            if aid == "quant_macro_trader"
            else ""
        )
        usr_p = (
            f"【第二轮：多空交叉质询与终极表态】目标评估周期：**{horizon_cn}**，基准价 `{bundle['base_price']:.2f}` 元。\n"
            f"你已听取其余四位交易员的第一轮观点如下：\n\n{r1_digest}\n\n"
            f"请完成第二轮锋利反击（控制在 260–380 字）：\n"
            f"1. 点名反驳至少 2 位对手的致命漏洞，并回应他人对你的质疑；\n"
            f"2. 修正或重申你的最终立场、关键价格与执行纪律；\n"
            f"3. 文末务必附带严格合法的 JSON 代码块（价格均为数字，无则填 0）：{extra_chair}\n"
            f'```json\n{{"stance": "STRONG_BUY|BUY|WATCH|AVOID|VETO", "confidence": 70, "entry_zone": "例如 9.50-10.20 或 观望", "target_px": 0.0, "stop_px": 0.0, "key_tags": ["标签1", "标签2"]}}\n```'
        )
        out = caller(sys_p, usr_p, model=pro_model, temperature=0.20, max_tokens=4096)
        parsed = _extract_json_dict(out)
        return aid, out, parsed

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(_run_r2, ag) for ag in agents]
        for fut in as_completed(futs):
            aid, txt, parsed = fut.result()
            r2_outputs[aid] = txt
            r2_json[aid] = parsed

    # --- Stage 4: Quant Chair Verdict + Hard Deterministic Risk Guardrails ---
    chair_j = r2_json.get("quant_macro_trader") or {}
    hawk_j = r2_json.get("risk_short_hawk") or {}
    hawk_stance = _norm_stance(hawk_j.get("stance"), default="WATCH")

    final_rating = str(chair_j.get("final_rating") or chair_j.get("stance") or "WATCH").strip().upper()
    if final_rating not in VALID_RATINGS:
        final_rating = "WATCH"
    pos_cap = max(0.0, min(0.25, _safe_float(chair_j.get("pos_cap_pct"), 0.0)))
    vetoed_by = ""
    guardrail_notes: list[str] = []

    # Hard Rule 1: Risk Hawk VETO or Unified RiskGate RED -> strictly forbid BUY / STRONG_BUY!
    if hawk_stance == "VETO":
        vetoed_by = "周总(信用排雷VETO)"
        if final_rating in ("STRONG_BUY", "BUY", "WATCH"):
            final_rating = "VETO"
        pos_cap = 0.0
        guardrail_notes.append("🚨 触发【周总永久一票否决权】：已强制压制评级为 VETO、建议仓位归零。")
    elif (bundle.get("risk_gate") or {}).get("status") == "RED":
        vetoed_by = "Unified RiskGate(RED)"
        if final_rating in ("STRONG_BUY", "BUY"):
            final_rating = "AVOID"
        pos_cap = 0.0
        guardrail_notes.append("🚨 触发【Unified RiskGate 红牌】：禁止给出买入评级，建议仓位归零。")

    # Hard Rule 2: Anti-Fence-Sitting Majority Aggregation (prevents Chair from hedging WATCH against >=3/5 consensus!)
    all_r2_stances = [_norm_stance((r2_json.get(a["id"]) or {}).get("stance"), "WATCH") for a in agents]
    bear_cnt = sum(1 for st in all_r2_stances if st in ("AVOID", "VETO"))
    bull_cnt = sum(1 for st in all_r2_stances if st in ("BUY", "STRONG_BUY"))
    if not vetoed_by:
        if bear_cnt >= 3 and final_rating in ("WATCH", "BUY", "STRONG_BUY"):
            final_rating = "AVOID"
            pos_cap = 0.0
            guardrail_notes.append(
                f"⚖️ 触发【多数派避险裁决】：{bear_cnt}/5 位专家一致看空(AVOID/VETO)，禁止主席和稀泥给 WATCH，强制压制为 AVOID。"
            )
        elif (
            bull_cnt >= 3
            and hawk_stance not in ("VETO", "AVOID")
            and (bundle.get("risk_gate") or {}).get("status") != "RED"
            and bundle["data_health"] != "FAIL"
            and final_rating == "WATCH"
        ):
            final_rating = "BUY"
            cap_limit = 0.12 if bundle["data_health"] == "DEGRADED" else 0.15
            pos_cap = min(cap_limit, max(0.10, pos_cap))
            guardrail_notes.append(
                f"⚖️ 触发【多数派进攻裁决】：{bull_cnt}/5 位专家一致看多且周总无否决/排雷通过，禁止无脑骑墙，升级为轻仓 BUY（上限 {pos_cap*100:.0f}%）。"
            )

    # Hard Rule 3: Data Health DEGRADED -> cap max position size
    if bundle["data_health"] == "DEGRADED" and pos_cap > 0.12:
        pos_cap = 0.12
        guardrail_notes.append("⚠️ 数据体检为 DEGRADED（部分外部源降级），硬风控已将单票仓位上限压至 ≤12%。")

    if final_rating in ("WATCH", "AVOID", "VETO", "DATA_BLOCKED"):
        pos_cap = 0.0

    entry_zone = str(chair_j.get("entry_zone") or "观望").strip()
    target_px = _safe_float(chair_j.get("target_px"), 0.0)
    stop_px = _safe_float(chair_j.get("stop_px"), 0.0)
    windvanes = chair_j.get("windvanes") if isinstance(chair_j.get("windvanes"), list) else []
    windvanes = [str(w).strip() for w in windvanes if str(w).strip()][:6]

    # Compose comprehensive final verdict markdown
    v_lines = [
        f"### 🎯 投委会终审裁决 · `{bundle['code']}` {bundle['name']}（基准价 `{bundle['base_price']:.2f}`｜周期 `{horizon}`）",
        f"- **最终评级**：**`{final_rating}`**"
        + (f"（否决方：`{vetoed_by}`）" if vetoed_by else "")
        + f" ｜ **建议仓位上限**：**`{pos_cap*100:.0f}%`** ｜ **数据体检**：`{bundle['data_health']}`",
        f"- **关键价位**：买点区间 `{entry_zone}` ｜ 目标价 `{target_px:.2f}` ｜ 止损红线 `{stop_px:.2f}`",
    ]
    for gn in guardrail_notes:
        v_lines.append(f"- {gn}")
    if windvanes:
        v_lines.append("- **必盯高频风向标**：")
        for idx, wv in enumerate(windvanes, 1):
            v_lines.append(f"  {idx}. {wv}")
    v_lines.append("")
    v_lines.append("### ⚖️ 五位固定交易员终局立牌")
    for ag in agents:
        aid = ag["id"]
        oj = r2_json.get(aid) or {}
        st = _norm_stance(oj.get("stance"), "WATCH")
        conf = _safe_float(oj.get("confidence"), 50.0)
        w_pct = weights[aid]["weight"] * 100.0
        v_lines.append(
            f"- **{ag['name']}（{ag['role_tag']}｜权重 {w_pct:.0f}%）**：`{st}`（信心 `{conf:.0f}%`｜买点 `{oj.get('entry_zone', '-')}`｜目标 `{_safe_float(oj.get('target_px')):.2f}`｜止损 `{_safe_float(oj.get('stop_px')):.2f}`）"
        )
    verdict_md = "\n".join(v_lines)

    opinions_out: list[dict[str, Any]] = []
    for ag in agents:
        aid = ag["id"]
        oj = r2_json.get(aid) or {}
        st = _norm_stance(oj.get("stance"), "WATCH")
        conf = max(0.0, min(100.0, _safe_float(oj.get("confidence"), 50.0)))
        ez = str(oj.get("entry_zone") or "")
        tpx = _safe_float(oj.get("target_px"), 0.0)
        spx = _safe_float(oj.get("stop_px"), 0.0)
        ktags = oj.get("key_tags") if isinstance(oj.get("key_tags"), list) else []
        opinions_out.append(
            {
                "agent_id": aid,
                "agent_name": ag["name"],
                "title": ag["title"],
                "role_tag": ag["role_tag"],
                "weight_used": weights[aid]["weight"],
                "stance": st,
                "confidence": conf,
                "entry_zone": ez,
                "target_px": tpx,
                "stop_px": spx,
                "key_tags": ktags,
                "round1_md": r1_outputs.get(aid, ""),
                "round2_md": r2_outputs.get(aid, ""),
            }
        )

    # --- Stage 4a: Auto-setup Feishu intraday price alerts for live BUY / WATCH signals ---
    auto_alerts: list[dict[str, Any]] = []
    account_total_yuan = 28000.0
    if not pit_mode:
        try:
            from src.bot.live_guardian import get_account_total_yuan

            account_total_yuan = get_account_total_yuan(ops)
        except Exception:
            account_total_yuan = 28000.0
        if final_rating in ("STRONG_BUY", "BUY", "WATCH"):
            try:
                auto_alerts = auto_setup_ic_watch_alerts(
                    code=bundle["code"],
                    name=bundle["name"],
                    horizon=horizon,
                    final_rating=final_rating,
                    base_price=bundle["base_price"],
                    entry_zone=entry_zone,
                    stop_px=stop_px,
                    windvanes=windvanes,
                    ops=ops,
                )
            except Exception as exc:
                log.warning("Auto IC watch alerts setup skipped for %s: %s", bundle["code"], exc)

    # --- Stage 4b: Mandatory Unified 5-Expert Joint Research Report (HTML + Markdown) ---
    joint_report_md, joint_report_html, report_path = synthesize_joint_committee_report(
        session_id=sid,
        bundle=bundle,
        horizon=horizon,
        final_rating=final_rating,
        vetoed_by=vetoed_by,
        entry_zone=entry_zone,
        target_px=target_px,
        stop_px=stop_px,
        pos_cap_pct=pos_cap,
        windvanes=windvanes,
        guardrail_notes=guardrail_notes,
        opinions=opinions_out,
        caller=caller,
        econ_model=econ_model,
        auto_alerts=auto_alerts,
        account_total_yuan=account_total_yuan,
        pit_mode=pit_mode,
        report_dir=report_dir,
    )

    # Persist session + 5 opinions + joint report to ops.db
    ops.execute(
        """
        INSERT INTO ic_sessions
          (session_id, code, name, as_of_date, mode, horizon, data_health, data_health_json,
           regime_state, base_price, fact_digest_md, web_snapshot_json, final_rating, vetoed_by,
           entry_zone, target_px, stop_px, pos_cap_pct, windvanes_json, verdict_md,
           joint_report_md, report_path, graded_status, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
        """,
        (
            sid,
            bundle["code"],
            bundle["name"],
            bundle["as_of_date"],
            "PIT_BACKTEST" if pit_mode else mode,
            horizon,
            bundle["data_health"],
            json.dumps(bundle["data_health_meta"], ensure_ascii=False),
            bundle["regime_state"],
            bundle["base_price"],
            bundle["fact_digest_md"],
            json.dumps(bundle["web_snapshot"], ensure_ascii=False),
            final_rating,
            vetoed_by,
            entry_zone,
            target_px,
            stop_px,
            pos_cap,
            json.dumps(windvanes, ensure_ascii=False),
            verdict_md,
            joint_report_md,
            report_path,
            now_s,
        ),
    )

    for op in opinions_out:
        aid = op["agent_id"]
        ops.execute(
            """
            INSERT INTO ic_agent_opinions
              (session_id, agent_id, agent_name, round1_md, round2_md, stance, horizon, confidence,
               entry_zone, target_px, stop_px, key_tags_json, lessons_used_json, weight_used, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sid,
                aid,
                op["agent_name"],
                op["round1_md"],
                op["round2_md"],
                op["stance"],
                horizon,
                op["confidence"],
                op["entry_zone"],
                op["target_px"],
                op["stop_px"],
                json.dumps(op["key_tags"], ensure_ascii=False),
                format_lessons_json_ids(lessons_map[aid]),
                op["weight_used"],
                now_s,
            ),
        )

    return {
        "session_id": sid,
        "code": bundle["code"],
        "name": bundle["name"],
        "as_of_date": bundle["as_of_date"],
        "base_price": bundle["base_price"],
        "regime_state": bundle["regime_state"],
        "data_health": bundle["data_health"],
        "final_rating": final_rating,
        "vetoed_by": vetoed_by,
        "entry_zone": entry_zone,
        "target_px": target_px,
        "stop_px": stop_px,
        "pos_cap_pct": pos_cap,
        "windvanes": windvanes,
        "verdict_md": verdict_md,
        "joint_report_md": joint_report_md,
        "joint_report_html": joint_report_html,
        "report_path": report_path,
        "auto_alerts": auto_alerts,
        "opinions": opinions_out,
        "bundle": bundle,
    }


def _strip_json_blocks(text: str) -> str:
    return re.sub(r"```(?:json)?.*?```", "", text or "", flags=re.DOTALL).strip()


def synthesize_joint_committee_report(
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
    caller: Any,
    econ_model: str,
    auto_alerts: list[dict[str, Any]] | None = None,
    account_total_yuan: float = 28000.0,
    pit_mode: bool = False,
    report_dir: Path | None = None,
) -> tuple[str, str, str]:
    """Generate and persist a unified 5-expert joint investment research report (standalone .html + markdown)."""
    cfg = load_ic_config()
    policy = cfg.get("report_policy") or {}
    horizon_cn = {"SHORT_5D": "短线波段（3–10交易日）", "MID_20D": "中线主升（1–3个月）", "LONG_60D": "长线底仓（3–12个月）"}.get(horizon, horizon)

    # 1. Synthesize unified executive synthesis (consensus + divergence + multi-profile playbook)
    expert_briefs: list[str] = []
    for op in opinions:
        clean_r2 = _strip_json_blocks(op.get("round2_md") or "")[:450]
        expert_briefs.append(
            f"- **{op['agent_name']}（{op['title']}｜终局 {op['stance']}｜信心 {op['confidence']:.0f}%｜权重 {op['weight_used']*100:.0f}%）**：{clean_r2}"
        )

    exec_synthesis = ""
    if policy.get("include_consensus_and_divergence", True):
        sys_p = (
            "你是 makemerich AI 投委会的【首席研报总编】。你的职责是把五位资深交易员（老陈/价值、阿K/游资、林博士/产业、周总/排雷、苏总监/量化）"
            "的两轮交锋整合成一份结构清晰、客观犀利、绝不偏听偏信的【联合综合研判综述】。"
            "严格尊重投委会终审评级与硬风控边界，严禁编造事实基线以外的数据。"
        )
        usr_p = (
            f"标的：`{bundle['code']}` {bundle['name']}（基准日 `{bundle['as_of_date']}`｜现价 `{bundle['base_price']:.2f}`｜周期 `{horizon_cn}`）\n"
            f"投委会终审评级：**`{final_rating}`**｜仓位上限：`{pos_cap_pct*100:.0f}%`｜买点：`{entry_zone}`｜目标：`{target_px:.2f}`｜止损：`{stop_px:.2f}`"
            + (f"｜否决方：`{vetoed_by}`" if vetoed_by else "")
            + "\n\n【五位专家终局核心观点】\n"
            + "\n".join(expert_briefs)
            + "\n\n请输出结构化的联合综合综述（控制在 450–650 字），必须包含以下三个小节：\n"
            "1. **五位专家核心共识**（2–3 条）\n"
            "2. **核心多空分歧焦点**（2–3 条，点明谁与谁的分歧及本质赌注）\n"
            "3. **分人群实操应对指南**（分别给出：已持仓者 / 空仓短线客 / 中长线配置者的明确动作与红线）"
        )
        try:
            exec_synthesis = caller(sys_p, usr_p, model=econ_model, temperature=0.20, max_tokens=3072)
        except Exception as exc:
            log.warning("Joint report executive synthesis fallback for %s: %s", session_id, exc)
            exec_synthesis = ""

    if not exec_synthesis.strip():
        stances = [f"{op['agent_name']}:{op['stance']}({op['confidence']:.0f}%)" for op in opinions]
        exec_synthesis = (
            f"- **五方立牌汇总**：{' ｜ '.join(stances)}\n"
            f"- **终审定性**：综合评级 `{final_rating}`，建议仓位上限 `{pos_cap_pct*100:.0f}%`，买点参考 `{entry_zone}`，目标 `{target_px:.2f}`，止损 `{stop_px:.2f}`。"
        )

    # 2. Assemble full Markdown Joint Report
    lines: list[str] = [
        f"# 🏛️ AI 投委会五位专家联合综合调研报告 · {bundle['code']} {bundle['name']}",
        "",
        f"> **档案编号**：`{session_id}` ｜ **基准日期**：`{bundle['as_of_date']}`{'（PIT脱敏盲测）' if pit_mode else '（实时研判）'} ｜ **评估周期**：`{horizon_cn}`  ",
        f"> **基准现价**：**`{bundle['base_price']:.2f}` 元** ｜ **大盘情绪**：`{bundle['regime_state']}` ｜ **数据体检**：`{bundle['data_health']}`  ",
        f"> **终审评级**：**`{final_rating}`**"
        + (f"（否决方：`{vetoed_by}`）" if vetoed_by else "")
        + f" ｜ **建议仓位上限**：**`{pos_cap_pct*100:.0f}%`** ｜ **买点**：`{entry_zone}` ｜ **目标**：`{target_px:.2f}` ｜ **止损**：`{stop_px:.2f}`",
        "",
    ]
    if guardrail_notes:
        lines.append("> **🚨 硬风控执行记录**：" + " ｜ ".join(guardrail_notes))
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 一、五位专家联合综合研判综述（共识 · 分歧 · 分人群策略）",
        "",
        exec_synthesis.strip(),
        "",
        "---",
        "",
        "## 二、五位固定专家立场全景对比与高频风向标",
        "",
        "| 固定专家 | 核心定位 | 权重 | 终局立场 | 信心 | 买点参考 | 目标价 | 止损线 | 核心标签 |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |",
    ])
    for op in opinions:
        tags_s = "、".join(str(x) for x in (op.get("key_tags") or [])[:3]) or "-"
        lines.append(
            f"| **{op['agent_name']}** | {op['role_tag']} | {op['weight_used']*100:.0f}% | **`{op['stance']}`** | {op['confidence']:.0f}% | "
            f"{op.get('entry_zone') or '-'} | {float(op.get('target_px') or 0.0):.2f} | {float(op.get('stop_px') or 0.0):.2f} | {tags_s} |"
        )

    if windvanes:
        lines.extend(["", "### 🧭 投委会必盯高频风向标"])
        for idx, wv in enumerate(windvanes, 1):
            lines.append(f"{idx}. {wv}")

    if policy.get("include_full_debate_transcript", True):
        lines.extend(["", "---", "", "## 三、五位专家两轮多空博弈实录"])
        for op in opinions:
            lines.extend([
                "",
                f"### {op['agent_name']} · {op['title']}（终局 `{op['stance']}` ｜ 信心 `{op['confidence']:.0f}%`）",
                "",
                "#### Round 1 · 独立亮牌",
                _strip_json_blocks(op.get("round1_md") or "") or "（无）",
                "",
                "#### Round 2 · 交叉质询与终极表态",
                _strip_json_blocks(op.get("round2_md") or "") or "（无）",
            ])

    if policy.get("include_fact_digest", True):
        lines.extend([
            "",
            "---",
            "",
            "## 四、附：Stage 0 五重数据体检单与统一事实基线",
            "",
            str(bundle.get("fact_digest_md") or ""),
        ])

    joint_md = "\n".join(lines).strip() + "\n"

    # 3. Render standalone institutional-grade HTML document with 10-second executive summary card
    joint_html = render_joint_report_html(
        session_id=session_id,
        bundle=bundle,
        horizon=horizon,
        final_rating=final_rating,
        vetoed_by=vetoed_by,
        entry_zone=entry_zone,
        target_px=target_px,
        stop_px=stop_px,
        pos_cap_pct=pos_cap_pct,
        windvanes=windvanes,
        guardrail_notes=guardrail_notes,
        opinions=opinions,
        exec_synthesis_md=exec_synthesis.strip(),
        auto_alerts=auto_alerts,
        account_total_yuan=account_total_yuan,
        pit_mode=pit_mode,
        include_full_debate=bool(policy.get("include_full_debate_transcript", True)),
        include_fact_digest=bool(policy.get("include_fact_digest", True)),
    )

    # 4. Persist report file to reports/ic/ (default HTML)
    saved_path = ""
    if policy.get("auto_generate_joint_report", True):
        try:
            repo_root = Path(__file__).resolve().parents[2]
            out_dir = report_dir if report_dir is not None else (repo_root / str(policy.get("output_dir") or "reports/ic"))
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r'[\\/:*?"<>|\s]+', "", str(bundle.get("name") or bundle["code"]))[:16]
            fmt = str(policy.get("format") or "html").strip().lower()
            ext = "md" if fmt == "md" else "html"
            fname = f"{bundle['as_of_date']}_{bundle['code']}_{safe_name}_{session_id}.{ext}"
            fpath = out_dir / fname
            fpath.write_text(joint_md if ext == "md" else joint_html, encoding="utf-8")
            saved_path = str(fpath)
        except Exception as exc:
            log.warning("Failed writing joint IC report for %s: %s", session_id, exc)

    return joint_md, joint_html, saved_path


def format_ic_feishu_card(result: dict[str, Any]) -> tuple[str, str, str]:
    """Format IC debate result into a 10-second scannable Feishu interactive card (title, color, markdown)."""
    rating = str(result.get("final_rating") or "WATCH")
    color = {
        "STRONG_BUY": "green",
        "BUY": "green",
        "WATCH": "orange",
        "AVOID": "red",
        "VETO": "red",
        "DATA_BLOCKED": "red",
    }.get(rating, "blue")
    code = str(result.get("code") or "")
    name = str(result.get("name") or code)
    base_px = float(result.get("base_price") or 0.0)
    pos_cap = float(result.get("pos_cap_pct") or 0.0)
    one_lot = round(base_px * 100.0, 0) if base_px > 0 else 0.0
    action_one_liner = {
        "STRONG_BUY": "✅ **结论**：高确信可买（区间内分批介入，严守止损）",
        "BUY": "✅ **结论**：可伺机轻仓介入（进可买名单，不追高，按区间低吸或右侧确认动手）",
        "WATCH": "👀 **结论**：先观察不动手（等自动提醒触发低吸/右侧突破位再看）",
        "AVOID": "❌ **结论**：回避不买（存在明显硬伤或赔率不佳）",
        "VETO": "🚫 **结论**：信用/排雷一票否决，严禁介入",
        "DATA_BLOCKED": "🔴 **结论**：核心数据未通过体检，禁止盲买",
    }.get(rating, f"结论：`{rating}`")

    from src.ic.report_html import build_quick_action_advice, build_stock_quick_classification

    bundle_f = result.get("bundle") or {"code": code, "name": name, "fact_digest_md": ""}
    cat_line, fit_line = build_stock_quick_classification(
        bundle_f,
        horizon=str(result.get("horizon") or "MID_20D"),
        final_rating=rating,
        base_px=base_px,
    )
    advice_bullets = build_quick_action_advice(
        final_rating=rating,
        entry_zone=str(result.get("entry_zone") or "观望"),
        target_px=float(result.get("target_px") or 0.0),
        stop_px=float(result.get("stop_px") or 0.0),
        pos_cap_pct=pos_cap,
        base_px=base_px,
        auto_alerts=result.get("auto_alerts") or [],
    )
    title = f"🏛️ AI 投委会终审 · {code} {name}（{rating}）"
    lines = [
        "### ⚡ 10 秒速览",
        f"- {action_one_liner}",
        f"- **🏷️ 标的归类**：{cat_line} ｜ {fit_line}",
        f"- **速算**：现价 `{base_px:.2f}`（1手≈`{one_lot:.0f}`元）｜建议上限 **`{pos_cap*100:.0f}%`**｜买点 `{result.get('entry_zone') or '观望'}`｜目标 `{float(result.get('target_px') or 0):.2f}`｜硬止损 **`{float(result.get('stop_px') or 0):.2f}`**",
    ]
    for ab in advice_bullets:
        lines.append(f"- 🎯 {ab}")
    auto_alerts = result.get("auto_alerts") or []
    if auto_alerts:
        al_str = " ｜ ".join(
            f"`#{a['alert_id']}` {('≤' if a['direction']=='LTE' else '≥')}`{float(a['trigger_px']):.2f}`({a['alert_type']})"
            for a in auto_alerts
        )
        lines.append(f"- **🔔 已自动挂飞书盯盘提醒**：{al_str}（触价秒推）")
    lines.append("\n---\n" + str(result.get("verdict_md") or ""))
    chair = next((o for o in (result.get("opinions") or []) if o["agent_id"] == "quant_macro_trader"), None)
    if chair and chair.get("round2_md"):
        snippet = _strip_json_blocks(chair["round2_md"])
        if snippet:
            lines.append("\n### 📊 苏总监终审纪要\n" + snippet[:520])
    rpath = str(result.get("report_path") or "").strip()
    if rpath:
        lines.append(f"\n📄 **五专家联合 HTML 研报（含10秒速览卡）**：`{rpath}`")
    lines.append(f"\n*档案编号：`{result.get('session_id')}`（发送 `查研报 {code}` 可随时回看）*")
    return title, color, "\n".join(lines)
