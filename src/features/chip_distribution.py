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
    # Half-bin tolerance avoids flat-price rounding pushing spike just above ref_px (0% profit bug)
    profit_ratio = float(dist[grid <= ref_px + step * 0.5].sum()) * 100.0
    avg_cost = float(np.sum(grid * dist))
    cdf = np.cumsum(dist)
    c90_low = float(grid[int(np.searchsorted(cdf, 0.05))])
    c90_high = float(grid[min(bins - 1, int(np.searchsorted(cdf, 0.95)))])
    conc90 = ((c90_high - c90_low) / (c90_high + c90_low) * 100.0) if (c90_high + c90_low) > 0 else 0.0

    # Light 3-bin kernel smoothing eliminates 1-day triangular micro-peaks while preserving genuine cost peaks
    n_bins = len(dist)
    smooth = np.copy(dist)
    if n_bins >= 3:
        smooth[1:-1] = 0.25 * dist[:-2] + 0.50 * dist[1:-1] + 0.25 * dist[2:]
        smooth[0] = 0.75 * dist[0] + 0.25 * dist[1]
        smooth[-1] = 0.25 * dist[-2] + 0.75 * dist[-1]
    global_max = float(np.max(smooth)) if n_bins > 0 else 0.0

    def _find_true_peak(mask_indices: list[int], min_rel_height: float = 0.28) -> float | None:
        if not mask_indices or global_max <= 1e-9:
            return None
        peaks: list[tuple[float, float]] = []
        for i in mask_indices:
            left_ok = (i == 0) or (smooth[i] >= smooth[i - 1])
            right_ok = (i == n_bins - 1) or (smooth[i] >= smooth[i + 1])
            strict_side = ((i > 0) and (smooth[i] > smooth[i - 1])) or ((i < n_bins - 1) and (smooth[i] > smooth[i + 1]))
            if not (left_ok and right_ok and strict_side):
                continue
            val = float(smooth[i])
            if val < global_max * min_rel_height:
                continue
            # Local prominence check within +-4 bins prevents shallow shoulder/1-day triangle ripples from firing
            lo_idx = max(0, i - 4)
            hi_idx = min(n_bins, i + 5)
            local_min = float(np.min(smooth[lo_idx:hi_idx]))
            prom = val - local_min
            if prom < max(0.0025, val * 0.12):
                continue
            peaks.append((val, float(grid[i])))
        if not peaks:
            return None
        peaks.sort(key=lambda x: x[0], reverse=True)
        return round(peaks[0][1], 2)

    # Dominant overhead trapped supply peak (true local maximum strictly above ref_px * 1.01)
    overhead_mask = grid > ref_px * 1.01
    overhead_pct = float(dist[overhead_mask].sum()) * 100.0
    overhead_peak_px = None
    if overhead_mask.any() and overhead_pct >= 12.0:
        ov_indices = [i for i in range(n_bins) if grid[i] > ref_px * 1.01]
        overhead_peak_px = _find_true_peak(ov_indices, min_rel_height=0.25)

    # True support peak strictly below ref_px * 0.99 (eliminates truncation boundary & 1-day triangle micro-peaks!)
    support_mask = grid <= ref_px + step * 0.5
    support_pct = float(dist[support_mask].sum()) * 100.0
    support_peak_px = None
    if support_mask.any() and support_pct >= 8.0:
        sp_indices = [i for i in range(n_bins) if grid[i] < ref_px * 0.99]
        support_peak_px = _find_true_peak(sp_indices, min_rel_height=0.30)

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
