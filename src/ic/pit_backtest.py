from __future__ import annotations

from pathlib import Path
from typing import Any

from src.ic.debate_engine import run_ic_debate
from src.ic.grader import grade_pending_ic_sessions
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB

log = get_logger("ic.pit_backtest")


def run_pit_blind_backtest(
    cases: list[tuple[str, str]],
    *,
    horizon: str = "MID_20D",
    ops: OpsDB | None = None,
    wh: DuckDBWarehouse | None = None,
    llm_caller: Any = None,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    """Run anonymized zero-lookahead PIT blind tests across (code, as_of_date) pairs & auto-grade.

    Note:
      - Stock code/name/controller are anonymized inside fact_builder (blocks LLM memorization).
      - External web search is strictly disabled; industry_growth_trader is marked PIT_EXCLUDED in grading.
      - Ideal for cold-starting structural calibration of 周总(排雷) / 老陈(价值) / 阿K(量价筹码) / 苏总监(赔率).
    """
    ops = ops or OpsDB()
    wh = wh or DuckDBWarehouse()
    session_results: list[dict[str, Any]] = []

    for code, as_of_date in cases:
        try:
            res = run_ic_debate(
                code,
                horizon=horizon,
                mode="PIT_BACKTEST",
                as_of_date=as_of_date,
                pit_mode=True,
                ops=ops,
                wh=wh,
                llm_caller=llm_caller,
                report_dir=report_dir,
            )
            session_results.append(
                {
                    "session_id": res["session_id"],
                    "code": res["code"],
                    "as_of_date": as_of_date,
                    "base_price": res["base_price"],
                    "data_health": res["data_health"],
                    "final_rating": res["final_rating"],
                    "vetoed_by": res["vetoed_by"],
                }
            )
        except Exception as exc:
            log.warning("PIT blind test failed for %s @ %s: %s", code, as_of_date, exc)
            session_results.append(
                {
                    "session_id": "",
                    "code": code,
                    "as_of_date": as_of_date,
                    "error": str(exc),
                }
            )

    grade_summary = grade_pending_ic_sessions(ops=ops, wh=wh)
    weights_df = ops.query_df(
        "SELECT agent_id, regime_state, horizon, sample_n, win_rate, veto_dodge_rate, avg_return, brier_score, weight "
        "FROM ic_agent_weights WHERE regime_state = 'ALL' AND horizon = ? ORDER BY agent_id",
        (horizon,),
    )
    return {
        "cases_run": len(cases),
        "sessions": session_results,
        "grade_summary": grade_summary,
        "agent_scorecard": weights_df.to_dict(orient="records") if not weights_df.empty else [],
    }
