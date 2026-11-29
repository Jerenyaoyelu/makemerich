from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.infra.calendar import limit_pct_threshold
from src.infra.config import load_settings


def _index_key_for_board(board: str) -> str:
    if board == "sh_main":
        return "sh_main"
    if board == "gem":
        return "gem"
    if board == "star":
        return "star"
    return "sz_main"


def compute_reg_pressure_series(
    stock_df: pd.DataFrame,
    index_close_map: dict[str, pd.Series],
) -> pd.DataFrame:
    """Compute exact exchange severe-anomaly headroom (10d +100% / 30d +200%) for a single stock.
    Input stock_df must be sorted by trade_date and contain:
      trade_date, board, close_raw, adj_factor, pct, is_st
    index_close_map maps index_key -> Series indexed by trade_date with index close.
    """
    cfg = load_settings()["reg_pressure"]
    dev10_lim = float(cfg["dev_10d_limit"])
    dev30_lim = float(cfg["dev_30d_limit"])
    hard_block = int(cfg["hard_block_boards_left"])
    yellow_lim = int(cfg["yellow_boards_left"])
    max_anom = int(cfg["max_normal_anom_10d"])

    df = stock_df.sort_values("trade_date").reset_index(drop=True).copy()
    board = str(df["board"].iloc[0])
    is_st = bool(df["is_st"].iloc[0]) if "is_st" in df.columns else False
    lim_ratio = limit_pct_threshold(board, is_st)
    normal_3d_lim = 0.30 if board in ("gem", "star") else 0.20

    idx_key = _index_key_for_board(board)
    idx_series = index_close_map.get(idx_key)
    if idx_series is None:
        idx_series = next(iter(index_close_map.values()))

    idx_c = df["trade_date"].map(idx_series).ffill().bfill().to_numpy(dtype=float)
    adj_c = (df["close_raw"] * df["adj_factor"]).to_numpy(dtype=float)
    pct = df["pct"].to_numpy(dtype=float)

    n = len(df)
    dev_10 = np.full(n, np.nan)
    dev_30 = np.full(n, np.nan)
    headroom = np.full(n, np.nan)
    boards_left = np.full(n, np.nan)
    normal_anom_10d = np.zeros(n, dtype=np.int16)
    window_release = np.zeros(n, dtype=np.int8)
    reg_status = np.full(n, "GREEN", dtype=object)

    # Track 3-day cumulative excess return >= 20% (approx normal positive anomaly trigger)
    anom_hit = np.zeros(n, dtype=np.int8)
    for i in range(3, n):
        if adj_c[i - 3] > 0 and idx_c[i - 3] > 0:
            d3 = (adj_c[i] / adj_c[i - 3] - 1.0) - (idx_c[i] / idx_c[i - 3] - 1.0)
            if d3 >= normal_3d_lim:
                anom_hit[i] = 1

    # Non-overlapping anomaly counter within trailing 10 days (approx every 3d window)
    for i in range(n):
        if i >= 10 and adj_c[i - 10] > 0 and idx_c[i - 10] > 0:
            dev_10[i] = (adj_c[i] / adj_c[i - 10] - 1.0) - (idx_c[i] / idx_c[i - 10] - 1.0)
        if i >= 30 and adj_c[i - 30] > 0 and idx_c[i - 30] > 0:
            dev_30[i] = (adj_c[i] / adj_c[i - 30] - 1.0) - (idx_c[i] / idx_c[i - 30] - 1.0)

        # Tomorrow's 10d window compares tomorrow against t-9; assume tomorrow index flat: I[t+1] ≈ I[t]
        hr_candidates = []
        if i >= 9 and adj_c[i - 9] > 0 and idx_c[i - 9] > 0 and adj_c[i] > 0:
            p_red10 = adj_c[i - 9] * (dev10_lim + idx_c[i] / idx_c[i - 9])
            hr_candidates.append(p_red10 / adj_c[i] - 1.0)
            if pct[i - 9] >= (lim_ratio * 100.0 - 0.5):
                window_release[i] = 1
        if i >= 29 and adj_c[i - 29] > 0 and idx_c[i - 29] > 0 and adj_c[i] > 0:
            p_red30 = adj_c[i - 29] * (dev30_lim + idx_c[i] / idx_c[i - 29])
            hr_candidates.append(p_red30 / adj_c[i] - 1.0)

        # Count distinct anomaly triggers in trailing 10d (at most 1 per 3-day block)
        lo = max(0, i - 9)
        cnt = 0
        j = lo
        while j <= i:
            if anom_hit[j] == 1:
                cnt += 1
                j += 3
            else:
                j += 1
        normal_anom_10d[i] = cnt

        if hr_candidates:
            hr = min(hr_candidates)
            headroom[i] = hr
            if hr <= 0:
                bl = 0.0
            else:
                bl = math.log(1.0 + hr) / math.log(1.0 + lim_ratio)
            boards_left[i] = round(bl, 2)
            if bl <= hard_block or cnt >= max_anom:
                reg_status[i] = "RED"
            elif bl <= yellow_lim:
                reg_status[i] = "YELLOW"
            else:
                reg_status[i] = "GREEN"

    df["dev_10d"] = np.round(dev_10, 4)
    df["dev_30d"] = np.round(dev_30, 4)
    df["reg_headroom"] = np.round(headroom, 4)
    df["boards_left"] = boards_left
    df["normal_anom_10d"] = normal_anom_10d
    df["window_release_flag"] = window_release
    df["reg_status"] = reg_status
    return df
