from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_chip_distribution(
    bars: pd.DataFrame,
    current_price: float | None = None,
    bins: int = 80,
) -> dict[str, Any]:
    """Estimate A-share CYQ chip cost distribution using turnover-decayed triangular daily volume distribution.

    Uses local adj_factor-adjusted prices converted back to current raw price scale so splits/dividends never distort cost!
    Expects `bars` sorted ascending by trade_date with columns: high_raw, low_raw, close_raw, adj_factor, turnover.
    """
    if bars is None or bars.empty or len(bars) < 10:
        return {}

    df = bars.tail(120).copy().reset_index(drop=True)
    af = pd.to_numeric(df["adj_factor"], errors="coerce").where(lambda s: s > 0, 1.0).fillna(1.0)
    cur_af = float(af.iloc[-1])
    scale = af / cur_af

    highs = (pd.to_numeric(df["high_raw"], errors="coerce") * scale).to_numpy(dtype=float)
    lows = (pd.to_numeric(df["low_raw"], errors="coerce") * scale).to_numpy(dtype=float)
    closes = (pd.to_numeric(df["close_raw"], errors="coerce") * scale).to_numpy(dtype=float)
    turns = pd.to_numeric(df["turnover"], errors="coerce").fillna(1.0).clip(lower=0.1, upper=60.0).to_numpy(dtype=float) / 100.0

    valid = np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes) & (closes > 0)
    if valid.sum() < 10:
        return {}
    highs, lows, closes, turns = highs[valid], lows[valid], closes[valid], turns[valid]

    p_min = float(np.min(lows)) * 0.98
    p_max = float(np.max(highs)) * 1.02
    if p_max <= p_min or p_min <= 0:
        return {}

    grid = np.linspace(p_min, p_max, bins)
    chips = np.zeros(bins, dtype=float)
    step = (p_max - p_min) / max(1, bins - 1)

    for hi, lo, cl, tr in zip(highs, lows, closes, turns):
        # Decay existing chips by daily turnover rate
        chips *= max(0.0, 1.0 - tr)
        avg_p = (hi + lo + 2.0 * cl) / 4.0
        if hi <= lo + 1e-6:
            idx = int(np.clip(round((avg_p - p_min) / step), 0, bins - 1))
            chips[idx] += tr
        else:
            # Triangular distribution centered at avg_p within [lo, hi]
            w = np.zeros(bins, dtype=float)
            left = (grid >= lo) & (grid <= avg_p)
            right = (grid > avg_p) & (grid <= hi)
            if avg_p > lo:
                w[left] = (grid[left] - lo) / (avg_p - lo)
            if hi > avg_p:
                w[right] = (hi - grid[right]) / (hi - avg_p)
            s = float(w.sum())
            if s > 1e-9:
                chips += (w / s) * tr
            else:
                idx = int(np.clip(round((avg_p - p_min) / step), 0, bins - 1))
                chips[idx] += tr

    total = float(chips.sum())
    if total <= 1e-9:
        return {}
    dist = chips / total

    ref_px = float(current_price) if (current_price and current_price > 0) else float(closes[-1])
    profit_ratio = float(dist[grid <= ref_px].sum()) * 100.0
    avg_cost = float(np.sum(grid * dist))
    cdf = np.cumsum(dist)
    c90_low = float(grid[int(np.searchsorted(cdf, 0.05))])
    c90_high = float(grid[min(bins - 1, int(np.searchsorted(cdf, 0.95)))])
    conc90 = ((c90_high - c90_low) / (c90_high + c90_low) * 100.0) if (c90_high + c90_low) > 0 else 0.0

    # Find dominant overhead trapped supply peak (above ref_px * 1.01)
    overhead_mask = grid > ref_px * 1.01
    overhead_pct = float(dist[overhead_mask].sum()) * 100.0
    overhead_peak_px = None
    if overhead_mask.any() and overhead_pct >= 12.0:
        ov_grid = grid[overhead_mask]
        ov_dist = dist[overhead_mask]
        overhead_peak_px = round(float(ov_grid[int(np.argmax(ov_dist))]), 2)

    # Support peak below ref_px
    support_mask = grid <= ref_px
    support_peak_px = None
    if support_mask.any():
        sp_grid = grid[support_mask]
        sp_dist = dist[support_mask]
        support_peak_px = round(float(sp_grid[int(np.argmax(sp_dist))]), 2)

    return {
        "ref_px": round(ref_px, 2),
        "profit_ratio_pct": round(profit_ratio, 1),
        "trapped_ratio_pct": round(100.0 - profit_ratio, 1),
        "avg_cost": round(avg_cost, 2),
        "cost_90_low": round(c90_low, 2),
        "cost_90_high": round(c90_high, 2),
        "concentration_90_pct": round(conc90, 1),
        "overhead_peak_px": overhead_peak_px,
        "support_peak_px": support_peak_px,
    }
