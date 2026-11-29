from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.infra.config import load_settings


def evaluate_strategy_admission(
    trades_df: pd.DataFrame,
    strategy_name: str,
    is_end_year: int = 2023,
    n_boot: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strict red-team statistical admission gate on path-dependent net returns:
      1. n >= 100
      2. 2,000x Bootstrap 95% CI lower bound > 0 (p < 0.05)
      3. Mean net return remains > 0 after removing Top-2 trades
      4. Mean net return remains > 0 after removing Best single month
      5. IS (<=2023) and OOS (>=2024) mean returns BOTH > 0
    """
    cfg = load_settings()["backtest"]
    n_boot = n_boot or int(cfg["bootstrap_iters"])
    min_trades = int(cfg["admission_min_trades"])

    if trades_df.empty:
        return {"strategy_name": strategy_name, "n": 0, "passed_admission": False, "fail_reasons": ["0 trades"]}

    rets = trades_df["net_ret"].to_numpy(dtype=float)
    n = len(rets)
    mean_ret = float(np.mean(rets))
    med_ret = float(np.median(rets))
    win_rate = float(np.mean(rets > 0))
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else -1e-6
    pl_ratio = abs(avg_win / avg_loss) if avg_loss < 0 else 0.0
    max_loss = float(np.min(rets))
    max_win = float(np.max(rets))

    # Max consecutive losses (ordered by entry_date)
    ordered = trades_df.sort_values("entry_date")["net_ret"].to_numpy()
    max_consec = 0
    cur = 0
    for r in ordered:
        if r <= 0:
            cur += 1
            max_consec = max(max_consec, cur)
        else:
            cur = 0

    # 2,000x Bootstrap CI & p-value (prob of mean <= 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = rets[idx].mean(axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    p_one_sided = float(np.mean(boot_means <= 0.0))

    # Stress test 1: drop Top-2 trades
    s_rets = np.sort(rets)
    mean_no_top2 = float(np.mean(s_rets[:-2])) if n > 2 else mean_ret

    # Stress test 2: drop Best single month
    ym_means = trades_df.groupby("ym")["net_ret"].agg(["count", "sum", "mean"])
    # Pick month contributing maximum total return sum
    best_ym = str(ym_means["sum"].idxmax())
    no_best_m = trades_df[trades_df["ym"] != best_ym]["net_ret"].to_numpy()
    mean_no_best_month = float(np.mean(no_best_m)) if len(no_best_m) else mean_ret

    # IS vs OOS split
    is_df = trades_df[trades_df["year"] <= is_end_year]
    oos_df = trades_df[trades_df["year"] > is_end_year]
    is_mean = float(is_df["net_ret"].mean()) if len(is_df) else float("nan")
    oos_mean = float(oos_df["net_ret"].mean()) if len(oos_df) else float("nan")
    oos_n = int(len(oos_df))
    oos_ci_low = float("nan")
    if oos_n >= 10:
        o_r = oos_df["net_ret"].to_numpy(dtype=float)
        o_idx = rng.integers(0, oos_n, size=(n_boot, oos_n))
        oos_ci_low = float(np.percentile(o_r[o_idx].mean(axis=1), 2.5))

    # Yearly breakdown
    yearly = {}
    for yr, grp in trades_df.groupby("year"):
        yearly[str(yr)] = {
            "n": int(len(grp)),
            "mean_pct": round(float(grp["net_ret"].mean()) * 100, 2),
            "med_pct": round(float(grp["net_ret"].median()) * 100, 2),
            "win_pct": round(float((grp["net_ret"] > 0).mean()) * 100, 1),
        }

    # Admission gate evaluation
    fails = []
    if n < min_trades:
        fails.append(f"样本量不足({n}<{min_trades})")
    if ci_low <= 0:
        fails.append(f"Bootstrap 95%CI下界<=0 ({ci_low*100:+.2f}%)")
    if mean_no_top2 <= 0:
        fails.append(f"剔除Top2交易后翻负({mean_no_top2*100:+.2f}%)")
    if mean_no_best_month <= 0:
        fails.append(f"剔除最佳单月({best_ym})后翻负({mean_no_best_month*100:+.2f}%)")
    if np.isnan(is_mean) or np.isnan(oos_mean) or is_mean <= 0 or oos_mean <= 0:
        fails.append(f"IS/OOS方向不一致(IS={is_mean*100:+.2f}%, OOS={oos_mean*100:+.2f}%)")

    return {
        "strategy_name": strategy_name,
        "n": n,
        "mean_pct": round(mean_ret * 100, 3),
        "ci_low_pct": round(ci_low * 100, 3),
        "ci_high_pct": round(ci_high * 100, 3),
        "p_value": round(p_one_sided, 4),
        "med_pct": round(med_ret * 100, 3),
        "win_rate_pct": round(win_rate * 100, 2),
        "pl_ratio": round(pl_ratio, 2),
        "max_loss_pct": round(max_loss * 100, 2),
        "max_win_pct": round(max_win * 100, 2),
        "max_consec_losses": int(max_consec),
        "yizi_down_locked_trades": int((trades_df["yizi_down_locked_days"] > 0).sum()),
        "mean_no_top2_pct": round(mean_no_top2 * 100, 3),
        "best_month": best_ym,
        "mean_no_best_month_pct": round(mean_no_best_month * 100, 3),
        "is_n": int(len(is_df)),
        "is_mean_pct": round(is_mean * 100, 3) if not np.isnan(is_mean) else None,
        "oos_n": oos_n,
        "oos_mean_pct": round(oos_mean * 100, 3) if not np.isnan(oos_mean) else None,
        "oos_ci_low_pct": round(oos_ci_low * 100, 3) if not np.isnan(oos_ci_low) else None,
        "yearly": yearly,
        "passed_admission": len(fails) == 0,
        "fail_reasons": fails,
    }
