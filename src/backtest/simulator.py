from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.infra.calendar import limit_up_price
from src.infra.config import load_settings


@dataclass
class BacktestConfig:
    entry_mode: str = "T1_OPEN"          # T1_OPEN | T1_LIMIT_BUY
    exit_mode: str = "BREAK_NEXT_OPEN"   # BREAK_NEXT_OPEN | BREAK_CLOSE | MA5_CLOSE | FIXED_5D
    open_pct_min: float | None = None    # e.g. 2.0 (only enter if T+1 open_pct >= 2.0%)
    open_pct_max: float | None = None    # e.g. 7.5 (reject overheated/yizi open)
    hard_stop_pct: float | None = -0.07  # intraday/close hard stop (strictly respects yizi-down!)
    max_hold_days: int = 20
    slippage_one_side: float = 0.004     # 0.4% one-side = 0.8% round-trip realistic ultra-short friction
    commission_one_side: float = 0.00025


def _stamp_duty(exit_date: str, cfg_yaml: dict[str, Any]) -> float:
    if exit_date < "2023-08-28":
        return float(cfg_yaml["stamp_duty_before_20230828"])
    return float(cfg_yaml["stamp_duty_after_20230828"])


def run_path_dependent_backtest(
    signals_df: pd.DataFrame,
    daily_bars: pd.DataFrame,
    bt_cfg: BacktestConfig,
) -> pd.DataFrame:
    """Strictly executable A-share path-dependent backtest engine.

    Enforces ALL 5 red-team A-share physical constraints:
      1. Strict T+1: Signal on day T -> earliest entry on T+1, earliest exit on T+2.
      2. Unbuyable limit-up block: If T+1 is_yizi_up == 1, trade is SKIPPED.
      3. Yizi-down carry-over: If exit triggers on day k but is_yizi_down[k] == 1,
         sell CANNOT execute and carries over to next non-yizi-down day's open_raw!
      4. Conservative same-bar ordering: If intraday stop & profit trigger same bar, stop executes first.
      5. Realistic friction: Dual-side slippage (default 0.8% RT) + historical stamp duty + commission.
         Returns computed on adjusted-price equivalents so ex-rights days never distort PnL.
    """
    if signals_df.empty or daily_bars.empty:
        return pd.DataFrame()

    yaml_bt = load_settings()["backtest"]
    sig_codes = set(signals_df["code"].unique())
    bars = daily_bars[daily_bars["code"].isin(sig_codes)].sort_values(["code", "trade_date"]).copy()

    # Guardrail: ensure strictly positive total-return adj_factor (immune to negative fqt=1 bars)
    if "pct" in bars.columns and ((bars["adj_factor"] <= 0).any() or (bars["adj_factor"] > 50).any()):
        cum_ret = bars.groupby("code")["pct"].transform(lambda s: (1.0 + s.fillna(0.0) / 100.0).clip(lower=0.1).cumprod())
        bars["adj_factor"] = np.where(bars["close_raw"] > 0, cum_ret / bars["close_raw"], 1.0)

    # Pre-compute MA5 on adjusted close per stock
    bars["adj_close"] = bars["close_raw"] * bars["adj_factor"]
    bars["adj_open"] = bars["open_raw"] * bars["adj_factor"]
    bars["adj_high"] = bars["high_raw"] * bars["adj_factor"]
    bars["adj_low"] = bars["low_raw"] * bars["adj_factor"]
    bars["ma5_adj"] = bars.groupby("code")["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())

    # Index per-stock arrays for O(1) fast simulation
    stock_data: dict[str, tuple[dict[str, int], dict[str, np.ndarray]]] = {}
    for code, grp in bars.groupby("code"):
        dates = grp["trade_date"].to_numpy()
        d2i = {str(d): i for i, d in enumerate(dates)}
        arrs = {
            "date": dates,
            "open_raw": grp["open_raw"].to_numpy(dtype=float),
            "high_raw": grp["high_raw"].to_numpy(dtype=float),
            "low_raw": grp["low_raw"].to_numpy(dtype=float),
            "close_raw": grp["close_raw"].to_numpy(dtype=float),
            "pre_close_raw": grp["pre_close_raw"].to_numpy(dtype=float),
            "adj_factor": grp["adj_factor"].to_numpy(dtype=float),
            "adj_open": grp["adj_open"].to_numpy(dtype=float),
            "adj_close": grp["adj_close"].to_numpy(dtype=float),
            "adj_high": grp["adj_high"].to_numpy(dtype=float),
            "adj_low": grp["adj_low"].to_numpy(dtype=float),
            "ma5_adj": grp["ma5_adj"].to_numpy(dtype=float),
            "is_lu": grp["is_limit_up"].to_numpy(dtype=np.int8),
            "is_ld": grp["is_limit_down"].to_numpy(dtype=np.int8),
            "yizi_u": grp["is_yizi_up"].to_numpy(dtype=np.int8),
            "yizi_d": grp["is_yizi_down"].to_numpy(dtype=np.int8),
            "board": str(grp["board"].iloc[0]),
            "is_st": bool(grp["is_st"].iloc[0]),
        }
        stock_data[code] = (d2i, arrs)

    trades: list[dict[str, Any]] = []
    for _, sig in signals_df.iterrows():
        code = str(sig["code"])
        td = str(sig["trade_date"])
        if code not in stock_data:
            continue
        d2i, a = stock_data[code]
        if td not in d2i:
            continue
        t_idx = d2i[td]
        e_idx = t_idx + 1  # T+1 entry
        n = len(a["date"])
        if e_idx >= n - 1:
            continue

        # Constraint 2: unbuyable yizi-up on T+1
        if a["yizi_u"][e_idx] == 1:
            continue

        pre_c = a["pre_close_raw"][e_idx]
        o_raw = a["open_raw"][e_idx]
        h_raw = a["high_raw"][e_idx]
        if pre_c <= 0 or o_raw <= 0:
            continue
        open_pct = (o_raw / pre_c - 1.0) * 100.0

        # Optional 09:25 auction open_pct window filter
        if bt_cfg.open_pct_min is not None and open_pct < bt_cfg.open_pct_min:
            continue
        if bt_cfg.open_pct_max is not None and open_pct > bt_cfg.open_pct_max:
            continue

        if bt_cfg.entry_mode == "T1_OPEN":
            entry_raw = o_raw
            entry_adj = a["adj_open"][e_idx]
        elif bt_cfg.entry_mode == "T1_LIMIT_BUY":
            # Buy at limit-up price only if stock opened below limit-up and touched limit-up intraday
            lu_px = limit_up_price(pre_c, a["board"], a["is_st"])
            if o_raw >= lu_px - 0.011 or h_raw < lu_px - 0.011:
                continue
            entry_raw = lu_px
            entry_adj = lu_px * a["adj_factor"][e_idx]
        else:
            raise ValueError(f"Unknown entry_mode: {bt_cfg.entry_mode}")

        if entry_adj <= 0:
            continue

        # Simulate holding from k = e_idx + 1 (strict T+1: earliest sell is T+2!)
        exit_idx = min(e_idx + bt_cfg.max_hold_days, n - 1)
        exit_adj = a["adj_close"][exit_idx]
        exit_reason = "MAX_HOLD"
        must_sell_next_open = False
        locked_yizi_down_days = 0
        peak_ret = (a["adj_high"][e_idx] / entry_adj) - 1.0

        # Check if T+1 itself broke limit-up for BREAK_NEXT_OPEN mode
        if bt_cfg.exit_mode == "BREAK_NEXT_OPEN" and a["is_lu"][e_idx] == 0:
            must_sell_next_open = True

        for k in range(e_idx + 1, min(e_idx + bt_cfg.max_hold_days + 1, n)):
            peak_ret = max(peak_ret, (a["adj_high"][k] / entry_adj) - 1.0)

            # 1) Pending forced sell at open (from prior break-board, MA5 break, or prior yizi-down carry-over)
            if must_sell_next_open:
                if a["yizi_d"][k] == 1:
                    # Constraint 3: Yizi limit-down CANNOT sell -> carry over!
                    locked_yizi_down_days += 1
                    continue
                exit_idx = k
                exit_adj = a["adj_open"][k]
                if locked_yizi_down_days > 0:
                    exit_reason = f"YIZI_DOWN_CARRY({locked_yizi_down_days}d)"
                break

            # 2) Check intraday/open hard stop (Constraint 4: stop evaluated before upside!)
            if bt_cfg.hard_stop_pct is not None:
                stop_adj = entry_adj * (1.0 + bt_cfg.hard_stop_pct)
                if a["adj_open"][k] <= stop_adj:
                    if a["yizi_d"][k] == 1:
                        must_sell_next_open = True
                        locked_yizi_down_days += 1
                        exit_reason = "STOP_LOCKED"
                        continue
                    exit_idx = k
                    exit_adj = a["adj_open"][k]
                    exit_reason = "HARD_STOP_OPEN"
                    break
                if a["adj_low"][k] <= stop_adj:
                    if a["yizi_d"][k] == 1:
                        must_sell_next_open = True
                        locked_yizi_down_days += 1
                        exit_reason = "STOP_LOCKED"
                        continue
                    exit_idx = k
                    # Conservative fill at min(stop_adj, close) if limit-down late, else stop_adj
                    exit_adj = stop_adj if a["is_ld"][k] == 0 else a["adj_close"][k]
                    exit_reason = "HARD_STOP_INTRADAY"
                    break

            # 3) Exit rules at close of day k
            if bt_cfg.exit_mode == "BREAK_NEXT_OPEN":
                if a["is_lu"][k] == 1:
                    continue  # Limit-up lock! Keep holding!
                must_sell_next_open = True
                exit_reason = "BREAK_NEXT_OPEN"
            elif bt_cfg.exit_mode == "BREAK_CLOSE":
                if a["is_lu"][k] == 1:
                    continue
                if a["is_ld"][k] == 1:
                    # Limit-down at close: cannot guarantee close fill -> carry to next open
                    must_sell_next_open = True
                    locked_yizi_down_days += 1
                    exit_reason = "BREAK_LD_CARRY"
                    continue
                exit_idx = k
                exit_adj = a["adj_close"][k]
                exit_reason = "BREAK_CLOSE"
                break
            elif bt_cfg.exit_mode == "MA5_CLOSE":
                if a["is_lu"][k] == 1:
                    continue
                if not np.isnan(a["ma5_adj"][k]) and a["adj_close"][k] < a["ma5_adj"][k]:
                    must_sell_next_open = True
                    exit_reason = "MA5_NEXT_OPEN"
            elif bt_cfg.exit_mode == "FIXED_5D":
                if k - e_idx >= 5:
                    if a["is_ld"][k] == 1:
                        must_sell_next_open = True
                        locked_yizi_down_days += 1
                        continue
                    exit_idx = k
                    exit_adj = a["adj_close"][k]
                    exit_reason = "FIXED_5D"
                    break
        else:
            # Reached end of max_hold window; if still locked yizi-down, scan forward until first openable day
            if must_sell_next_open and exit_idx < n - 1:
                for k2 in range(exit_idx + 1, n):
                    if a["yizi_d"][k2] == 0:
                        exit_idx = k2
                        exit_adj = a["adj_open"][k2]
                        exit_reason = f"YIZI_DOWN_CARRY({locked_yizi_down_days}d)"
                        break

        exit_date = str(a["date"][exit_idx])
        gross_ret = (exit_adj / entry_adj) - 1.0
        buy_cost = bt_cfg.slippage_one_side + bt_cfg.commission_one_side
        sell_cost = bt_cfg.slippage_one_side + bt_cfg.commission_one_side + _stamp_duty(exit_date, yaml_bt)
        net_ret = (1.0 + gross_ret) * (1.0 - sell_cost) / (1.0 + buy_cost) - 1.0

        trades.append(
            {
                "signal_date": td,
                "entry_date": str(a["date"][e_idx]),
                "exit_date": exit_date,
                "code": code,
                "open_pct": round(open_pct, 2),
                "hold_days": int(exit_idx - e_idx),
                "gross_ret": round(gross_ret, 5),
                "net_ret": round(net_ret, 5),
                "peak_ret": round(peak_ret, 5),
                "yizi_down_locked_days": locked_yizi_down_days,
                "exit_reason": exit_reason,
                "year": int(td[:4]),
                "ym": td[:7],
            }
        )

    return pd.DataFrame(trades)
