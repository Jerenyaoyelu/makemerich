from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

from src.infra.storage import OpsDB

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "ic_agents.yaml"
_CACHED_CFG: dict[str, Any] | None = None


def load_ic_config(force_reload: bool = False) -> dict[str, Any]:
    """Load immutable IC agent personas & routing rules from config/ic_agents.yaml."""
    global _CACHED_CFG
    if _CACHED_CFG is not None and not force_reload:
        return _CACHED_CFG
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        _CACHED_CFG = yaml.safe_load(f) or {}
    return _CACHED_CFG


def get_fixed_agents() -> list[dict[str, Any]]:
    cfg = load_ic_config()
    return [dict(a) for a in (cfg.get("agents") or [])]


def get_agent_by_id(agent_id: str) -> dict[str, Any] | None:
    for a in get_fixed_agents():
        if a.get("id") == agent_id:
            return a
    return None


def get_ic_models() -> tuple[str, str]:
    """Return (pro_model, econ_model) following tiered routing configuration."""
    routing = load_ic_config().get("routing") or {}
    fallback_main = (os.getenv("LLM_MODEL") or routing.get("pro_model_default") or "deepseek-v4-1-flash-261017").strip()
    pro_model = (os.getenv(str(routing.get("pro_model_env") or "IC_PRO_MODEL")) or fallback_main).strip()
    econ_default = str(routing.get("econ_model_default") or fallback_main)
    econ_model = (os.getenv(str(routing.get("econ_model_env") or "IC_ECON_MODEL")) or econ_default).strip()
    return pro_model, econ_model


def get_agent_weights(
    ops: OpsDB | None = None,
    *,
    regime_state: str = "ALL",
    horizon: str = "MID_20D",
) -> dict[str, dict[str, Any]]:
    """Resolve current voting weights for all 5 fixed agents with N>=15 anti-overfit guard."""
    ops = ops or OpsDB()
    cfg = load_ic_config()
    routing = cfg.get("routing") or {}
    min_n = int(routing.get("min_samples_for_dynamic_weight", 15))
    w_floor = float(routing.get("weight_floor", 0.10))
    w_ceil = float(routing.get("weight_ceiling", 0.35))

    agents = get_fixed_agents()
    result: dict[str, dict[str, Any]] = {}
    for a in agents:
        aid = str(a["id"])
        base_w = float(a.get("base_weight", 0.20))
        row = None
        for reg in (regime_state or "ALL", "ALL"):
            df = ops.query_df(
                "SELECT sample_n, win_rate, veto_dodge_rate, avg_return, brier_score, weight "
                "FROM ic_agent_weights WHERE agent_id = ? AND regime_state = ? AND horizon = ? LIMIT 1",
                (aid, reg, horizon),
            )
            if not df.empty:
                row = df.iloc[0].to_dict()
                if int(row.get("sample_n") or 0) >= min_n:
                    break
        sample_n = int(row.get("sample_n") or 0) if row else 0
        if row and sample_n >= min_n:
            w = max(w_floor, min(w_ceil, float(row.get("weight") or base_w)))
            is_dynamic = True
        else:
            w = base_w
            is_dynamic = False
        result[aid] = {
            "weight": round(w, 4),
            "base_weight": base_w,
            "sample_n": sample_n,
            "min_samples": min_n,
            "is_dynamic": is_dynamic,
            "win_rate": float(row.get("win_rate") or 0.0) if row else 0.0,
            "veto_dodge_rate": float(row.get("veto_dodge_rate") or 0.0) if row else 0.0,
            "brier_score": float(row.get("brier_score") or 0.25) if row else 0.25,
        }

    # Normalize weights to sum to 1.0 cleanly
    total = sum(v["weight"] for v in result.values())
    if total > 0:
        for v in result.values():
            v["weight"] = round(v["weight"] / total, 4)
    return result


def get_verified_lessons_for_agent(
    agent_id: str,
    *,
    ops: OpsDB | None = None,
    regime_state: str = "",
    pattern_tags: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch only human-approved 'verified' lessons for a specific agent, ranked by relevance & hit rate."""
    ops = ops or OpsDB()
    routing = load_ic_config().get("routing") or {}
    max_k = int(limit if limit is not None else routing.get("max_lessons_per_agent", 6))
    df = ops.query_df(
        "SELECT lesson_id, agent_id, lesson_type, regime_tag, pattern_tag, content, "
        "evidence_sessions_json, hit_count, miss_count, salience, status, updated_at "
        "FROM ic_agent_lessons WHERE agent_id = ? AND status = 'verified' ORDER BY salience DESC, lesson_id DESC",
        (agent_id,),
    )
    if df.empty:
        return []

    tags_low = {str(t).strip().lower() for t in (pattern_tags or []) if t}
    reg_up = (regime_state or "").strip().upper()
    scored: list[tuple[float, dict[str, Any]]] = []
    for _, r in df.iterrows():
        rec = r.to_dict()
        sal = float(rec.get("salience") or 0.7)
        hits = int(rec.get("hit_count") or 0)
        misses = int(rec.get("miss_count") or 0)
        total = hits + misses
        acc_bonus = ((hits + 1.0) / (total + 2.0)) * 0.4
        r_tag = str(rec.get("regime_tag") or "ALL").upper()
        p_tag = str(rec.get("pattern_tag") or "ALL").lower()
        reg_bonus = 0.25 if (reg_up and r_tag == reg_up) else (0.10 if r_tag == "ALL" else 0.0)
        pat_bonus = 0.25 if (p_tag != "all" and any(p_tag in t or t in p_tag for t in tags_low)) else 0.0
        scored.append((sal + acc_bonus + reg_bonus + pat_bonus, rec))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:max_k]]


def build_agent_system_prompt(
    agent: dict[str, Any],
    verified_lessons: list[dict[str, Any]],
    *,
    weight_info: dict[str, Any] | None = None,
) -> str:
    """Combine Immutable Persona Core + Human-Approved Verified Playbook Lessons."""
    base = str(agent.get("system_prompt") or "").strip()
    parts = [base]
    if weight_info:
        w = weight_info.get("weight", 0.20)
        n = weight_info.get("sample_n", 0)
        wr = weight_info.get("win_rate", 0.0) * 100.0
        parts.append(
            f"\n【你在投委会中的当前历史档案】当前话语权权重：{w*100:.1f}%（已结算样本 {n} 笔"
            + (f"，历史胜率 {wr:.1f}%" if n > 0 else "，尚处冷启动基准权重期")
            + "）。"
        )
    if verified_lessons:
        l_lines = ["\n【你的专属已验证实战经验库（经历史回测/实盘蒸馏并由投研总监批准，必须遵守）】"]
        for ls in verified_lessons:
            lt = "✅命中法宝" if ls.get("lesson_type") == "EDGE" else "🚫踩坑戒律"
            l_lines.append(
                f"- [经验#{ls['lesson_id']} · {lt} · 适用:{ls.get('regime_tag','ALL')}/{ls.get('pattern_tag','ALL')}] {ls['content']}"
            )
        parts.append("\n".join(l_lines))
    return "\n".join(parts)


def format_lessons_json_ids(verified_lessons: list[dict[str, Any]]) -> str:
    return json.dumps([int(x["lesson_id"]) for x in verified_lessons if x.get("lesson_id") is not None])
