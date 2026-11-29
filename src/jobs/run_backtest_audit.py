from __future__ import annotations

from datetime import datetime
import json
import time

import numpy as np
import pandas as pd

from src.backtest.simulator import BacktestConfig, run_path_dependent_backtest
from src.backtest.stats import evaluate_strategy_admission
from src.features.capital_score import compute_pure_pit_capital_score
from src.features.market_regime import compute_market_regime_history
from src.features.reg_pressure import compute_reg_pressure_series
from src.infra.logger import get_logger
from src.infra.storage import DuckDBWarehouse, OpsDB

log = get_logger("jobs.backtest_audit")


def build_7year_signal_panel(wh: DuckDBWarehouse) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build strictly Point-in-Time 2019-2026 limit-up event panel joined via DuckDB ASOF JOIN
    to multi-quarter holders_pit (effective_date <= trade_date)."""
    t0 = time.time()
    log.info("Loading daily_bars & index_bars from Parquet via DuckDB...")
    bars = wh.query(
        """
        SELECT trade_date, code, name, board, is_st, industry,
               open_raw, high_raw, low_raw, close_raw, pre_close_raw, adj_factor,
               pct, vol, amount, turnover, mktcap_float_yi,
               is_limit_up, is_limit_down, is_yizi_up, is_yizi_down, streak_days
        FROM daily_bars
        WHERE trade_date >= '2018-10-01'
        ORDER BY code, trade_date
        """
    )
    idx_df = wh.query("SELECT trade_date, index_key, close FROM index_bars ORDER BY index_key, trade_date")
    log.info("Loaded %d daily bars and %d index bars in %.1fs", len(bars), len(idx_df), time.time() - t0)

    # 1. Compute 4-state Market Regime strictly causally
    reg_df = compute_market_regime_history(bars)
    log.info("Market regime breakdown (2019-2026):\n%s", reg_df[reg_df["trade_date"] >= "2019-01-01"]["state"].value_counts().to_string())

    # 2. Pre-compute per-stock rolling features strictly causally on main-board non-ST
    main = bars[(bars["board"].isin(["sh_main", "sz_main"])) & (bars["is_st"] == 0)].sort_values(["code", "trade_date"]).copy()
    main["adj_c"] = main["close_raw"] * main["adj_factor"]
    main["amt_yi"] = main["amount"] / 1e8

    g = main.groupby("code")
    c_prev = g["adj_c"].shift(1)
    main["gain60_pre"] = c_prev / g["adj_c"].shift(61) - 1.0
    main["pre5_gain"] = c_prev / g["adj_c"].shift(6) - 1.0
    main["amt5_yi"] = g["amt_yi"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    main["amt60_yi"] = g["amt_yi"].transform(lambda s: s.shift(1).rolling(60, min_periods=20).mean())
    prior10_lu = g["is_limit_up"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0)
    main["is_first_board"] = ((main["is_limit_up"] == 1) & (prior10_lu == 0)).astype(int)

    # Extract all limit-up events from 2019-01-01 onward
    lu_ev = main[(main["trade_date"] >= "2019-01-01") & (main["is_limit_up"] == 1)].copy()

    # Daily industry limit-up count & daily max streak (strictly same-day close)
    ind_cnt = lu_ev.groupby(["trade_date", "industry"]).size().rename("ind_lu_cnt").reset_index()
    day_max = lu_ev.groupby("trade_date")["streak_days"].max().rename("day_max_streak").reset_index()
    lu_ev = lu_ev.merge(ind_cnt, on=["trade_date", "industry"], how="left")
    lu_ev = lu_ev.merge(day_max, on="trade_date", how="left")
    lu_ev = lu_ev.merge(reg_df[["trade_date", "state", "fb_cnt", "promo_2to3", "zt_prem_close", "nuclear_cnt", "prev3_high_dead"]], on="trade_date", how="left")
    lu_ev["month"] = lu_ev["trade_date"].str[5:7].astype(int)
    lu_ev["year"] = lu_ev["trade_date"].str[:4].astype(int)

    # 3. Exact RegPressureEngine only on stocks that ever hit streak >= 2 (fast) or all limit-up stocks
    idx_maps = {k: grp.set_index("trade_date")["close"] for k, grp in idx_df.groupby("index_key")}
    lu_codes = set(lu_ev["code"].unique())
    reg_frames = []
    for code, grp in main[main["code"].isin(lu_codes)].groupby("code"):
        r = compute_reg_pressure_series(grp[["trade_date", "board", "close_raw", "adj_factor", "pct", "is_st"]], idx_maps)
        r["code"] = code
        reg_frames.append(r[["trade_date", "code", "reg_status", "boards_left", "window_release_flag"]])
    reg_p_df = pd.concat(reg_frames, ignore_index=True)
    lu_ev = lu_ev.merge(reg_p_df, on=["trade_date", "code"], how="left")

    # 4. Strict PIT ASOF JOIN to multi-quarter holders_pit via DuckDB!
    if wh.has_table("holders_pit"):
        import duckdb

        con = duckdb.connect(":memory:")
        con.register("lu_ev", lu_ev)
        h_glob = wh.table_glob("holders_pit")
        con.execute(f"CREATE VIEW hp AS SELECT code, effective_date, free_float_locked_pct, inst_ratio_pct FROM read_parquet('{h_glob}') ORDER BY code, effective_date")
        lu_ev = con.execute(
            """
            SELECT e.*, h.free_float_locked_pct, h.inst_ratio_pct
            FROM lu_ev e
            ASOF LEFT JOIN hp h
              ON e.code = h.code AND e.trade_date >= h.effective_date
            """
        ).df()
        con.close()
        pit_cov = lu_ev["inst_ratio_pct"].notna().mean() * 100
        log.info("DuckDB PIT ASOF JOIN holders_pit coverage: %.1f%% of %d limit-up events", pit_cov, len(lu_ev))

    # 5. Pure PIT Capital Score (with real PIT holders!)
    lu_ev = compute_pure_pit_capital_score(lu_ev, use_pit_holders="inst_ratio_pct" in lu_ev.columns)

    # Strict in-sample (2019-2023) fixed P90/P95 score thresholds (ZERO qcut look-ahead!)
    is_fb = lu_ev[(lu_ev["year"] <= 2023) & (lu_ev["is_first_board"] == 1) & (lu_ev["is_yizi_up"] == 0)]
    p90_thresh = float(is_fb["capital_score"].quantile(0.90))
    p80_thresh = float(is_fb["capital_score"].quantile(0.80))
    lu_ev["is_top10_score"] = (lu_ev["capital_score"] >= p90_thresh).astype(int)
    lu_ev["is_top20_score"] = (lu_ev["capital_score"] >= p80_thresh).astype(int)
    log.info("IS(2019-2023) fixed Capital Score thresholds: P80=%.2f, P90=%.2f", p80_thresh, p90_thresh)

    return lu_ev, bars, reg_df


def run_full_audit() -> list[dict]:
    wh = DuckDBWarehouse()
    ops = OpsDB()
    lu_ev, bars, reg_df = build_7year_signal_panel(wh)

    # Save regime_history into ops.db for UI dashboard
    reg_cols = [
        "trade_date", "state", "max_board", "fb_cnt", "promo_2to3", "zt_prem_close",
        "nuclear_cnt", "dt_cnt", "mkt_amt_tril", "cap_zt_cnt", "track1_cap", "track2_cap",
        "cooldown_active", "reason",
    ]
    ops.upsert_df("regime_history", reg_df[reg_cols])

    non_s0 = lu_ev["state"] != "S0_MELTDOWN"
    reg_ok = lu_ev["reg_status"] != "RED"
    low_inst = lu_ev["inst_ratio_pct"].fillna(2.0) < 1.5

    strategies = [
        (
            "0_对照组_任意首板_T1开盘买_断板次开卖",
            lu_ev[(lu_ev["is_first_board"] == 1) & (lu_ev["is_yizi_up"] == 0)],
            BacktestConfig(entry_mode="T1_OPEN", exit_mode="BREAK_NEXT_OPEN", hard_stop_pct=-0.07),
        ),
        (
            "1_对照组_豆包任意3板_T1开盘买_MA5卖",
            lu_ev[(lu_ev["streak_days"] == 3)],
            BacktestConfig(entry_mode="T1_OPEN", exit_mode="MA5_CLOSE", hard_stop_pct=None),
        ),
        (
            "2_轨一_首板潜龙Top10%+非S0+异动绿灯_T1开盘(2-7.5%)_涨停锁仓断板卖",
            lu_ev[(lu_ev["is_first_board"] == 1) & (lu_ev["is_yizi_up"] == 0) & (lu_ev["is_top10_score"] == 1) & non_s0 & reg_ok],
            BacktestConfig(entry_mode="T1_OPEN", exit_mode="BREAK_NEXT_OPEN", open_pct_min=2.0, open_pct_max=7.5, hard_stop_pct=-0.07),
        ),
        (
            "3_轨一_首板潜龙Top10%+非S0+异动绿灯_T1换手打板(1进2)_涨停锁仓断板卖",
            lu_ev[(lu_ev["is_first_board"] == 1) & (lu_ev["is_yizi_up"] == 0) & (lu_ev["is_top10_score"] == 1) & non_s0 & reg_ok],
            BacktestConfig(entry_mode="T1_LIMIT_BUY", exit_mode="BREAK_NEXT_OPEN", open_pct_min=-2.0, open_pct_max=9.5, hard_stop_pct=-0.07),
        ),
        (
            "4_轨一_2板潜龙Top20%+非S0+异动绿灯_T1换手打板(2进3)_涨停锁仓断板卖",
            lu_ev[(lu_ev["streak_days"] == 2) & (lu_ev["is_top20_score"] == 1) & non_s0 & reg_ok],
            BacktestConfig(entry_mode="T1_LIMIT_BUY", exit_mode="BREAK_NEXT_OPEN", open_pct_min=-2.0, open_pct_max=9.5, hard_stop_pct=-0.07),
        ),
        (
            "5_轨一_2板潜龙Top20%+非S0+异动绿灯_T1开盘(2-7.5%)_涨停锁仓断板卖",
            lu_ev[(lu_ev["streak_days"] == 2) & (lu_ev["is_top20_score"] == 1) & non_s0 & reg_ok],
            BacktestConfig(entry_mode="T1_OPEN", exit_mode="BREAK_NEXT_OPEN", open_pct_min=2.0, open_pct_max=7.5, hard_stop_pct=-0.07),
        ),
        (
            "6_轨一_3板一字首开+异动绿灯_T1换手回封打板_涨停锁仓断板卖",
            lu_ev[(lu_ev["streak_days"] == 3) & (lu_ev["is_yizi_up"] == 1) & non_s0 & reg_ok],
            BacktestConfig(entry_mode="T1_LIMIT_BUY", exit_mode="BREAK_NEXT_OPEN", open_pct_min=3.0, open_pct_max=9.5, hard_stop_pct=-0.07),
        ),
        (
            "7_轨一_高标空间龙(>=3板且当日最高)+非S0+异动绿灯_T1换手打板_断板卖",
            lu_ev[(lu_ev["streak_days"] >= 3) & (lu_ev["streak_days"] == lu_ev["day_max_streak"]) & non_s0 & reg_ok],
            BacktestConfig(entry_mode="T1_LIMIT_BUY", exit_mode="BREAK_NEXT_OPEN", open_pct_min=0.0, open_pct_max=9.5, hard_stop_pct=-0.07),
        ),
        (
            "8_轨二_主线共振容量(2-3板+行业>=3+自由盘>=35亿)+非S0+异动绿灯_T1开盘(-1.5~5.5%)_MA5卖",
            lu_ev[(lu_ev["streak_days"].isin([2, 3])) & (lu_ev["ind_lu_cnt"] >= 3) & (lu_ev["pit_free_yi"] >= 35.0) & non_s0 & reg_ok],
            BacktestConfig(entry_mode="T1_OPEN", exit_mode="MA5_CLOSE", open_pct_min=-1.5, open_pct_max=5.5, hard_stop_pct=-0.07),
        ),
        (
            "9_轨二_主线共振容量(2-3板+行业>=3+自由盘>=35亿)+非S0+异动绿灯_T1打板_涨停锁仓断板卖",
            lu_ev[(lu_ev["streak_days"].isin([2, 3])) & (lu_ev["ind_lu_cnt"] >= 3) & (lu_ev["pit_free_yi"] >= 35.0) & non_s0 & reg_ok],
            BacktestConfig(entry_mode="T1_LIMIT_BUY", exit_mode="BREAK_NEXT_OPEN", open_pct_min=-2.0, open_pct_max=9.5, hard_stop_pct=-0.07),
        ),
        (
            "10_轨一_S1冰点或S2主升+潜龙Top10%+低机构(<1.5%)+异动绿灯_T1换手打板_断板卖",
            lu_ev[(lu_ev["streak_days"].isin([1, 2])) & (lu_ev["is_top10_score"] == 1) & low_inst & lu_ev["state"].isin(["S1_ICE_SWITCH", "S2_RELAY_BULL"]) & reg_ok],
            BacktestConfig(entry_mode="T1_LIMIT_BUY", exit_mode="BREAK_NEXT_OPEN", open_pct_min=-2.0, open_pct_max=9.5, hard_stop_pct=-0.07),
        ),
    ]

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = []
    print("\n" + "=" * 120)
    print("7-YEAR PATH-DEPENDENT EXECUTABLE BACKTEST AUDIT (2019-2026 | T+1 Entry | Yizi-Down Carry-Over | 0.8% RT Slippage + Stamp Duty)")
    print("=" * 120)
    for name, sigs, cfg in strategies:
        trades = run_path_dependent_backtest(sigs[["trade_date", "code"]], bars, cfg)
        metrics = evaluate_strategy_admission(trades, name)
        results.append(metrics)
        ops.save_backtest_report(f"bt_{abs(hash(name)) % 1000000}", now_str, name, metrics["passed_admission"], metrics)
        status = "PASS ✅" if metrics["passed_admission"] else "FAIL ❌"
        print(
            f"[{status}] {name}\n"
            f"   n={metrics['n']:5d} | Mean={metrics.get('mean_pct',0):+6.2f}% [{metrics.get('ci_low_pct',0):+5.2f}%, {metrics.get('ci_high_pct',0):+5.2f}%] (p={metrics.get('p_value',1):.4f}) "
            f"| Med={metrics.get('med_pct',0):+5.2f}% | WR={metrics.get('win_rate_pct',0):4.1f}% | PL={metrics.get('pl_ratio',0):.2f} "
            f"| IS={metrics.get('is_mean_pct',0):+5.2f}% / OOS={metrics.get('oos_mean_pct',0):+5.2f}% | NoTop2={metrics.get('mean_no_top2_pct',0):+5.2f}% | NoBestM={metrics.get('mean_no_best_month_pct',0):+5.2f}% | YiziDownLocked={metrics.get('yizi_down_locked_trades',0)}"
        )
        if not metrics["passed_admission"]:
            print(f"   └─ 否决原因: {'; '.join(metrics['fail_reasons'])}")

    return results


if __name__ == "__main__":
    run_full_audit()
