from __future__ import annotations

import numpy as np
import pandas as pd


def compute_pure_pit_capital_score(
    df: pd.DataFrame,
    use_pit_holders: bool = True,
) -> pd.DataFrame:
    """Compute strictly Point-in-Time (ZERO look-ahead, ZERO yizi turn_expand illusion)
    Capital Score for monster-stock container ranking.

    Required columns:
      close_raw (fqt=0 raw price!), mktcap_float_yi, gain60_pre, pre5_gain,
      amt5_yi, amt60_yi, fb_cnt, month
    Optional PIT holder columns (strictly aligned via ASOF JOIN effective_date <= trade_date):
      free_float_locked_pct, inst_ratio_pct
    Optional order-book column:
      seal_ratio (for Doubao >= 5% adverse-selection trap warning)
    """
    out = df.copy()
    # Guardrail: clean cap <= 0 dirty rows (prevents +3.0 fake-score bug!)
    cap = pd.to_numeric(out["mktcap_float_yi"], errors="coerce")
    valid_cap = cap > 0.5

    if use_pit_holders and "free_float_locked_pct" in out.columns:
        locked = pd.to_numeric(out["free_float_locked_pct"], errors="coerce").fillna(30.0).clip(0.0, 95.0)
        pit_free = np.where(valid_cap, cap * (1.0 - locked / 100.0), np.nan)
    else:
        # Pure PIT fallback: assume neutral 30% lock -> scaled thresholds
        pit_free = np.where(valid_cap, cap * 0.70, np.nan)

    out["pit_free_yi"] = np.round(pit_free, 2)
    price = pd.to_numeric(out["close_raw"], errors="coerce")
    fb_cnt = pd.to_numeric(out["fb_cnt"], errors="coerce").fillna(30.0)
    gain60 = pd.to_numeric(out["gain60_pre"], errors="coerce").fillna(0.0)
    pre5_gain = pd.to_numeric(out.get("pre5_gain", pd.Series(0.0, index=out.index)), errors="coerce").fillna(0.0)
    amt_surge = pd.to_numeric(out["amt5_yi"], errors="coerce").fillna(0.0) / (
        pd.to_numeric(out["amt60_yi"], errors="coerce").fillna(0.0) + 1e-6
    )
    month = pd.to_numeric(out["month"], errors="coerce").fillna(6).astype(int)

    score = np.zeros(len(out), dtype=float)

    # Pillar 1 (Proven #1, non-yizi OOS AUC=0.659 / 7+ AUC=0.719): Small real free float
    score += np.where(
        np.isnan(pit_free),
        -5.0,  # dirty/missing cap penalized out of top ranks
        np.where(pit_free < 20.0, 2.5, np.where(pit_free < 35.0, 1.3, np.where(pit_free > 65.0, -1.8, 0.0))),
    )

    # Pillar 2 (Proven #2, non-yizi OOS AUC=0.640): Low raw price anchor (fqt=0!)
    score += np.where(
        price < 8.0,
        2.0,
        np.where(price < 12.0, 1.0, np.where(price >= 22.0, -1.8, 0.0)),
    )

    # Pillar 3 (Proven #3, non-yizi OOS AUC=0.600): Market ice-point liquidity focus
    score += np.where(fb_cnt <= 18, 1.2, np.where(fb_cnt >= 50, -0.8, 0.0))

    # Pillar 4 (Verified PIT AUC 0.629-0.646): Low institutional selling drag (ONLY when PIT joined!)
    if use_pit_holders and "inst_ratio_pct" in out.columns:
        inst = pd.to_numeric(out["inst_ratio_pct"], errors="coerce")
        score += np.where(
            inst.isna(),
            0.0,
            np.where(inst < 1.0, 1.0, np.where(inst >= 3.0, -1.0, 0.0)),
        )

    # Auxiliary Pillar 5 (Capped <= 15% weight): Clean prior location + stealth volume (no rat-trading surge > 12%)
    score += np.where(
        (gain60 >= -0.08) & (gain60 <= 0.25),
        0.5,
        np.where((gain60 > 0.45) | (gain60 < -0.25), -0.8, 0.0),
    )
    score += np.where((amt_surge >= 1.5) & (pre5_gain <= 0.12), 0.6, 0.0)

    # Overhead-trap / oversold-rebound first-board guard:
    # Sharp drop in prior 5d (<= -7%) + limit-up close still below 10d high -> heavy fresh trapped supply!
    if "high_10d" in out.columns:
        high_10d = pd.to_numeric(out["high_10d"], errors="coerce")
        is_rebound_trap = (pre5_gain <= -0.07) & high_10d.notna() & (price < high_10d * 0.995)
    else:
        is_rebound_trap = pre5_gain <= -0.10
    out["is_rebound_trap"] = is_rebound_trap.astype(int)
    score += np.where(is_rebound_trap, -1.0, 0.0)

    # Auxiliary Pillar 6: Nov-Feb earnings vacuum slight bonus
    score += np.where(month.isin([11, 12, 1, 2]), 0.4, 0.0)

    # NOTE: Explicitly REMOVED turn_expand < 1.0 (proven yizi illusion, non-yizi OOS AUC=0.4907!)

    out["capital_score"] = np.round(score, 2)

    # Adverse-selection warning flag (Doubao >= 5% seal ratio open-board trap, -6.95% T-close / ~-10% T+1 open!)
    if "seal_ratio" in out.columns:
        out["high_seal_trap"] = (pd.to_numeric(out["seal_ratio"], errors="coerce").fillna(0.0) >= 0.05).astype(int)
    else:
        out["high_seal_trap"] = 0

    return out
