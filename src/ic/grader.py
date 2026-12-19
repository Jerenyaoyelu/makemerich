from __future__ import annotations

from datetime import datetime
import json
from typing import Any

from src.ic.personas import get_fixed_agents, load_ic_config
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB

log = get_logger("ic.grader")


def _classify_opinion_outcome(
    stance: str,
    horizon: str,
    ret_5d: float | None,
    ret_20d: float | None,
    ret_60d: float | None,
    max_dd_20d: float | None,
    confidence: float,
) -> tuple[str, float | None, float | None]:
    """Return (outcome_tag, primary_score, brier_score) for a single agent opinion."""
    if horizon == "SHORT_5D":
        r = ret_5d
        bull_win, bull_loss = 3.0, -3.0
        veto_save, veto_miss = -3.0, 8.0
    elif horizon == "LONG_60D":
        r = ret_60d if ret_60d is not None else ret_20d
        bull_win, bull_loss = 8.0, -8.0
        veto_save, veto_miss = -6.0, 18.0
    else:
        r = ret_20d if ret_20d is not None else ret_5d
        bull_win, bull_loss = 5.0, -5.0
        veto_save, veto_miss = -5.0, 12.0

    if r is None:
        return "", None, None

    p = max(0.05, min(0.95, float(confidence or 50.0) / 100.0))
    st = str(stance or "WATCH").upper()

    if st in ("STRONG_BUY", "BUY"):
        if r >= bull_win:
            y = 1.0
            tag = "HIT"
        elif r <= bull_loss:
            y = 0.0
            tag = "MISS"
        else:
            y = 0.5
            tag = "NEUTRAL"
        brier = round((p - y) ** 2, 4)
        return tag, round(r, 2), brier

    if st in ("AVOID", "VETO"):
        dodged = (r <= veto_save) or (max_dd_20d is not None and max_dd_20d <= -8.0)
        if dodged:
            y = 1.0
            tag = "VETO_SAVED"
        elif r >= veto_miss:
            y = 0.0
            tag = "VETO_FALSE_ALARM"
        else:
            y = 0.5
            tag = "NEUTRAL"
        brier = round((p - y) ** 2, 4)
        return tag, round(-r, 2), brier

    # WATCH
    return "NEUTRAL", 0.0, None


def _update_lesson_feedback(ops: OpsDB, lessons_used_json: str, outcome_tag: str) -> None:
    """Reinforce or penalize verified lessons used in a settled opinion, auto-retiring failing ones."""
    if outcome_tag not in ("HIT", "MISS", "VETO_SAVED", "VETO_FALSE_ALARM"):
        return
    try:
        ids = json.loads(lessons_used_json or "[]")
    except Exception:
        return
    if not isinstance(ids, list) or not ids:
        return
    is_good = outcome_tag in ("HIT", "VETO_SAVED")
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for lid in ids:
        try:
            lid_int = int(lid)
        except Exception:
            continue
        df = ops.query_df(
            "SELECT hit_count, miss_count, salience, status FROM ic_agent_lessons WHERE lesson_id = ? LIMIT 1",
            (lid_int,),
        )
        if df.empty or str(df.iloc[0]["status"]) != "verified":
            continue
        hits = int(df.iloc[0]["hit_count"] or 0) + (1 if is_good else 0)
        misses = int(df.iloc[0]["miss_count"] or 0) + (0 if is_good else 1)
        sal = float(df.iloc[0]["salience"] or 0.7)
        sal = round(min(0.98, sal + 0.03) if is_good else max(0.25, sal - 0.05), 3)
        total = hits + misses
        new_status = "retired" if (total >= 5 and (hits / total) < 0.40) else "verified"
        ops.execute(
            "UPDATE ic_agent_lessons SET hit_count = ?, miss_count = ?, salience = ?, status = ?, updated_at = ? WHERE lesson_id = ?",
            (hits, misses, sal, new_status, now_s, lid_int),
        )


def recompute_ic_agent_weights(ops: OpsDB | None = None) -> list[dict[str, Any]]:
    """Recompute per-agent empirical stats & dynamic weights (strictly enforcing N>=15 cold-start lock)."""
    ops = ops or OpsDB()
    routing = load_ic_config().get("routing") or {}
    min_n = int(routing.get("min_samples_for_dynamic_weight", 15))
    w_floor = float(routing.get("weight_floor", 0.10))
    w_ceil = float(routing.get("weight_ceiling", 0.35))
    agents = {a["id"]: a for a in get_fixed_agents()}
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    df = ops.query_df(
        """
        SELECT o.agent_id, s.regime_state, o.horizon, o.stance, o.score_5d, o.score_20d, o.score_60d,
               o.brier_score, o.outcome_tag
        FROM ic_agent_opinions o
        JOIN ic_sessions s ON s.session_id = o.session_id
        WHERE o.outcome_tag IN ('HIT', 'MISS', 'VETO_SAVED', 'VETO_FALSE_ALARM', 'NEUTRAL')
        """
    )
    if df.empty:
        return []

    updated: list[dict[str, Any]] = []
    # Aggregate strictly per-horizon (regime_state='ALL') so small-account N>=15 unlocks cleanly
    # without waiting for 4 regimes × 3 horizons = 180 L2 sessions!
    for (aid, hor), grp in df.groupby(["agent_id", "horizon"]):
        if aid not in agents:
            continue
        base_w = float(agents[aid].get("base_weight", 0.20))
        buckets = [("ALL", grp)]
        for reg_key, sub in buckets:
            decisive = sub[sub["outcome_tag"].isin(["HIT", "MISS", "VETO_SAVED", "VETO_FALSE_ALARM"])]
            n = len(decisive)
            wins = int(decisive["outcome_tag"].isin(["HIT", "VETO_SAVED"]).sum())
            win_rate = round(wins / n, 4) if n > 0 else 0.0

            vetos = sub[sub["outcome_tag"].isin(["VETO_SAVED", "VETO_FALSE_ALARM"])]
            vn = len(vetos)
            veto_dodge = round(int((vetos["outcome_tag"] == "VETO_SAVED").sum()) / vn, 4) if vn > 0 else 0.0

            score_col = "score_5d" if hor == "SHORT_5D" else ("score_60d" if hor == "LONG_60D" else "score_20d")
            valid_scores = sub[score_col].dropna()
            avg_ret = round(float(valid_scores.mean()), 2) if not valid_scores.empty else 0.0
            valid_brier = sub["brier_score"].dropna()
            brier = round(float(valid_brier.mean()), 4) if not valid_brier.empty else 0.25

            # Anti-overfit rule: strictly keep base_weight until sample_n >= 15!
            if n >= min_n:
                # Smooth tilt around 0.50 win rate: +/-0.03 per 10% edge, clipped to [w_floor, w_ceil]
                raw_w = base_w + (win_rate - 0.50) * 0.30 + (0.25 - brier) * 0.15
                w = round(max(w_floor, min(w_ceil, raw_w)), 4)
            else:
                w = base_w

            ops.execute(
                """
                INSERT INTO ic_agent_weights
                  (agent_id, regime_state, horizon, sample_n, win_rate, veto_dodge_rate, avg_return, brier_score, weight, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_id, regime_state, horizon) DO UPDATE SET
                  sample_n=excluded.sample_n,
                  win_rate=excluded.win_rate,
                  veto_dodge_rate=excluded.veto_dodge_rate,
                  avg_return=excluded.avg_return,
                  brier_score=excluded.brier_score,
                  weight=excluded.weight,
                  updated_at=excluded.updated_at
                """,
                (aid, reg_key, hor, n, win_rate, veto_dodge, avg_ret, brier, w, now_s),
            )
            updated.append(
                {
                    "agent_id": aid,
                    "regime_state": reg_key,
                    "horizon": hor,
                    "sample_n": n,
                    "win_rate": win_rate,
                    "veto_dodge_rate": veto_dodge,
                    "avg_return": avg_ret,
                    "brier_score": brier,
                    "weight": w,
                }
            )
    return updated


def grade_pending_ic_sessions(
    ops: OpsDB | None = None,
    wh: DuckDBWarehouse | None = None,
) -> dict[str, int]:
    """Auto-grade pending IC sessions against realized T+5 / T+20 / T+60 bars & update agent weights."""
    ops = ops or OpsDB()
    wh = wh or DuckDBWarehouse()
    if not wh.has_table("daily_bars"):
        return {"graded_sessions": 0, "graded_opinions": 0, "weights_updated": 0}

    pending = ops.query_df(
        """
        SELECT session_id, code, as_of_date, mode, horizon, base_price, graded_status
        FROM ic_sessions
        WHERE graded_status IN ('PENDING', 'PARTIAL_5D', 'PARTIAL_20D')
          AND base_price > 0
        ORDER BY as_of_date ASC
        """
    )
    if pending.empty:
        return {"graded_sessions": 0, "graded_opinions": 0, "weights_updated": 0}

    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    graded_sessions = 0
    graded_opinions = 0

    for _, srow in pending.iterrows():
        sid = str(srow["session_id"])
        code = str(srow["code"])
        as_of = str(srow["as_of_date"])[:10]
        mode = str(srow["mode"])
        horizon = str(srow["horizon"] or "MID_20D")
        base_px = float(srow["base_price"] or 0.0)
        if base_px <= 0:
            continue

        fut = wh.query(
            "SELECT trade_date, high_raw, low_raw, close_raw FROM daily_bars "
            "WHERE code = ? AND trade_date > ? ORDER BY trade_date ASC LIMIT 60",
            [code, as_of],
        )
        n_fut = len(fut)
        if n_fut < 5:
            continue

        ret_5d = round((float(fut["close_raw"].iloc[4]) / base_px - 1.0) * 100.0, 2) if n_fut >= 5 else None
        ret_20d = round((float(fut["close_raw"].iloc[19]) / base_px - 1.0) * 100.0, 2) if n_fut >= 20 else None
        ret_60d = round((float(fut["close_raw"].iloc[59]) / base_px - 1.0) * 100.0, 2) if n_fut >= 60 else None

        win20 = fut.head(min(20, n_fut))
        max_gain_20d = round((float(win20["high_raw"].max()) / base_px - 1.0) * 100.0, 2)
        max_dd_20d = round((float(win20["low_raw"].min()) / base_px - 1.0) * 100.0, 2)

        if n_fut >= 60 or (horizon == "SHORT_5D" and n_fut >= 5) or (horizon == "MID_20D" and n_fut >= 20):
            new_status = "GRADED_FINAL"
        elif n_fut >= 20:
            new_status = "PARTIAL_20D"
        else:
            new_status = "PARTIAL_5D"

        ops.execute(
            """
            UPDATE ic_sessions
            SET ret_5d = ?, ret_20d = ?, ret_60d = ?, max_gain_20d = ?, max_dd_20d = ?,
                graded_status = ?, graded_at = ?
            WHERE session_id = ?
            """,
            (ret_5d, ret_20d, ret_60d, max_gain_20d, max_dd_20d, new_status, now_s, sid),
        )
        graded_sessions += 1

        opinions = ops.query_df(
            "SELECT id, agent_id, stance, horizon, confidence, lessons_used_json, outcome_tag "
            "FROM ic_agent_opinions WHERE session_id = ?",
            (sid,),
        )
        for _, orow in opinions.iterrows():
            oid = int(orow["id"])
            aid = str(orow["agent_id"])
            prev_tag = str(orow["outcome_tag"] or "")

            # Red-team fairness rule: do NOT penalize industry_growth_trader in news-free PIT backtests!
            if mode == "PIT_BACKTEST" and aid == "industry_growth_trader":
                ops.execute(
                    "UPDATE ic_agent_opinions SET outcome_tag = 'PIT_EXCLUDED' WHERE id = ?",
                    (oid,),
                )
                continue

            tag, _, brier = _classify_opinion_outcome(
                str(orow["stance"]),
                str(orow["horizon"] or horizon),
                ret_5d,
                ret_20d,
                ret_60d,
                max_dd_20d,
                float(orow["confidence"] or 50.0),
            )
            st = str(orow["stance"]).upper()
            sign = -1.0 if st in ("AVOID", "VETO") else (1.0 if st in ("STRONG_BUY", "BUY") else 0.0)
            s5 = round(ret_5d * sign, 2) if ret_5d is not None else None
            s20 = round(ret_20d * sign, 2) if ret_20d is not None else None
            s60 = round(ret_60d * sign, 2) if ret_60d is not None else None

            ops.execute(
                """
                UPDATE ic_agent_opinions
                SET score_5d = ?, score_20d = ?, score_60d = ?, brier_score = ?, outcome_tag = ?
                WHERE id = ?
                """,
                (s5, s20, s60, brier, tag, oid),
            )
            graded_opinions += 1
            if not prev_tag and tag and new_status == "GRADED_FINAL":
                _update_lesson_feedback(ops, str(orow["lessons_used_json"] or "[]"), tag)

    weights = recompute_ic_agent_weights(ops)
    return {
        "graded_sessions": graded_sessions,
        "graded_opinions": graded_opinions,
        "weights_updated": len(weights),
    }
