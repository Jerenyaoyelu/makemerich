from __future__ import annotations

from datetime import datetime
import json
from typing import Any

from src.ic.debate_engine import _call_ic_llm, _extract_json_dict
from src.ic.personas import get_agent_by_id, get_fixed_agents, get_ic_models
from src.infra.logger import get_logger
from src.infra.storage import OpsDB

log = get_logger("ic.distiller")


def approve_lesson(lesson_id: int, ops: OpsDB | None = None) -> bool:
    """Human-in-the-Loop approval: promote a candidate distilled lesson to 'verified'."""
    ops = ops or OpsDB()
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ops.execute(
        "UPDATE ic_agent_lessons SET status = 'verified', updated_at = ? WHERE lesson_id = ?",
        (now_s, int(lesson_id)),
    )
    return True


def retire_lesson(lesson_id: int, ops: OpsDB | None = None) -> bool:
    """Reject a candidate or retire an outdated/underperforming lesson."""
    ops = ops or OpsDB()
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ops.execute(
        "UPDATE ic_agent_lessons SET status = 'retired', updated_at = ? WHERE lesson_id = ?",
        (now_s, int(lesson_id)),
    )
    return True


def distill_lessons_for_agent(
    agent_id: str,
    *,
    ops: OpsDB | None = None,
    min_cases: int = 2,
    max_cases: int = 12,
    llm_caller: Any = None,
) -> list[dict[str, Any]]:
    """Distill role-scoped EDGE/PITFALL candidate lessons from settled IC opinions (requires human approval!)."""
    ops = ops or OpsDB()
    agent = get_agent_by_id(agent_id)
    if not agent:
        return []

    df = ops.query_df(
        """
        SELECT o.session_id, s.code, s.name, s.as_of_date, s.regime_state, s.base_price,
               s.ret_5d, s.ret_20d, s.ret_60d, s.max_dd_20d,
               o.stance, o.horizon, o.confidence, o.round2_md, o.key_tags_json, o.outcome_tag
        FROM ic_agent_opinions o
        JOIN ic_sessions s ON s.session_id = o.session_id
        WHERE o.agent_id = ?
          AND o.outcome_tag IN ('HIT', 'MISS', 'VETO_SAVED', 'VETO_FALSE_ALARM')
        ORDER BY o.id DESC
        LIMIT ?
        """,
        (agent_id, max_cases),
    )
    if len(df) < min_cases:
        return []

    # Avoid duplicating lessons for exact same evidence set
    existing_df = ops.query_df(
        "SELECT content, evidence_sessions_json FROM ic_agent_lessons WHERE agent_id = ? AND status IN ('candidate', 'verified')",
        (agent_id,),
    )
    existing_texts = [str(x) for x in existing_df["content"].tolist()] if not existing_df.empty else []

    case_blocks: list[str] = []
    evidence_ids: list[str] = []
    for _, r in df.iterrows():
        sid = str(r["session_id"])
        evidence_ids.append(sid)
        case_blocks.append(
            f"- 案例 `{sid}`（{r['as_of_date']}｜情绪 `{r['regime_state']}`｜周期 `{r['horizon']}`）："
            f"当时立场 `{r['stance']}`（信心 `{r['confidence']}%`），后续真实表现：T+5 `{r['ret_5d']}%` / T+20 `{r['ret_20d']}%` / 最大回撤 `{r['max_dd_20d']}%` "
            f"→ 结算结果 **`{r['outcome_tag']}`**\n  当时关键论据：{str(r['round2_md'] or '')[:260]}"
        )

    caller = llm_caller or _call_ic_llm
    _, econ_model = get_ic_models()
    sys_p = (
        f"你是 AI 投委会的【经验蒸馏审计官】。现在专门为固定角色「{agent['name']}（{agent['title']}）」做复盘蒸馏。\n"
        f"严格角色边界：你提炼的经验必须完全属于该角色的专业职责范围：【{agent.get('lesson_scope', '')}】，严禁跨角色串味！\n"
        f"每条经验必须简洁、可操作、有明确触发条件（<=70字），且有至少 2 个案例支撑。"
    )
    usr_p = (
        f"以下是「{agent['name']}」近期已结算的 {len(df)} 个真实/盲测案例：\n\n"
        + "\n".join(case_blocks)
        + ("\n\n已有经验（避免重复）：\n" + "\n".join(f"- {t}" for t in existing_texts[:8]) if existing_texts else "")
        + '\n\n请提炼 1–3 条最硬核的经验（EDGE=验证有效的命中法宝；PITFALL=需要规避的踩坑教训），严格以 JSON 输出：\n'
        + '```json\n{"lessons": [{"lesson_type": "EDGE|PITFALL", "regime_tag": "ALL|S0_MELTDOWN|S1_ICE_RECOVERY|S2_RELAY_BULL|S3_TREND_CAPACITY", "pattern_tag": "具体形态或ALL", "content": "具体可执行的一句话经验(<=70字)", "salience": 0.75}]}\n```'
    )

    raw = caller(sys_p, usr_p, model=econ_model, temperature=0.15, max_tokens=3072)
    parsed = _extract_json_dict(raw)
    items = parsed.get("lessons") if isinstance(parsed.get("lessons"), list) else []

    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    inserted: list[dict[str, Any]] = []
    for it in items[:3]:
        if not isinstance(it, dict):
            continue
        content = str(it.get("content") or "").strip()[:120]
        if not content or any(content[:20] in ex for ex in existing_texts):
            continue
        ltype = str(it.get("lesson_type") or "PITFALL").strip().upper()
        if ltype not in ("EDGE", "PITFALL"):
            ltype = "PITFALL"
        rtag = str(it.get("regime_tag") or "ALL").strip().upper()
        ptag = str(it.get("pattern_tag") or "ALL").strip()
        sal = max(0.50, min(0.90, float(it.get("salience") or 0.72)))

        ops.execute(
            """
            INSERT INTO ic_agent_lessons
              (agent_id, lesson_type, regime_tag, pattern_tag, content, evidence_sessions_json,
               hit_count, miss_count, salience, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, 'candidate', ?, ?)
            """,
            (
                agent_id,
                ltype,
                rtag,
                ptag,
                content,
                json.dumps(evidence_ids, ensure_ascii=False),
                sal,
                now_s,
                now_s,
            ),
        )
        inserted.append(
            {
                "agent_id": agent_id,
                "lesson_type": ltype,
                "regime_tag": rtag,
                "pattern_tag": ptag,
                "content": content,
                "status": "candidate",
                "evidence_count": len(evidence_ids),
            }
        )
    return inserted


def distill_all_agents(
    ops: OpsDB | None = None,
    *,
    min_cases: int = 2,
    llm_caller: Any = None,
) -> dict[str, list[dict[str, Any]]]:
    ops = ops or OpsDB()
    out: dict[str, list[dict[str, Any]]] = {}
    for ag in get_fixed_agents():
        aid = str(ag["id"])
        out[aid] = distill_lessons_for_agent(aid, ops=ops, min_cases=min_cases, llm_caller=llm_caller)
    return out
