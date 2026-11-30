from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from typing import Any

import numpy as np
import pandas as pd

from src.collectors.em_corporate_actions import (
    build_actions_index,
    fetch_all_corporate_actions,
    fetch_tencent_hfq_ratio_for_date,
    load_cached_corporate_actions,
    recompute_stock_multiplicative_adjustment,
)
from src.infra.config import get_parquet_dir
from src.infra.http_client import build_session
from src.infra.logger import get_logger
from src.infra.storage import write_parquet_atomic

log = get_logger("jobs.clean_daily_bars_adjustment")


def run_clean_daily_bars(
    refresh_actions: bool = False,
    resolve_special_via_tencent: bool = True,
    tencent_workers: int = 12,
    dry_run: bool = False,
) -> dict[str, Any]:
    """One-time / on-demand institutional-grade cleaning of all historical daily_bars Parquet files.

    Pipeline:
      1. Load (or refresh) official Eastmoney corporate actions (RPT_SHAREBONUS_DET + RPT_IPO_ALLOTMENT).
      2. Load all year=*.parquet partitions from warehouse/parquet/daily_bars.
      3. Drop any invalid zero-volume / non-positive close zombie rows (if present).
      4. Stage 1: Apply exact SSE/SZSE exchange ex-rights math per stock to compute clean
         pre_close_raw, pct, strictly multiplicative adj_factor, and limit/yizi/streak flags.
      5. Stage 2: Scan remaining |pct| > 10.8% outliers (excluding first 5 IPO trading bars) and
         verify via Tencent ifzq hfqday to catch rare non-standard events (e.g. *ST bankruptcy
         debt-restructuring share transfers / reverse splits) while keeping genuine no-limit days intact.
      6. Stage 3: Atomically rewrite every year=YYYY.parquet partition preserving exact schema & order.
    """
    t0 = time.time()
    if refresh_actions:
        actions_df = fetch_all_corporate_actions(beg_date="2018-01-01", end_date="2026-12-31", save_cache=True)
    else:
        actions_df = load_cached_corporate_actions(refresh_if_missing=True)
    actions_idx = build_actions_index(actions_df)
    log.info("Loaded %d corporate actions across %d stocks", len(actions_df), len(actions_idx))

    # Load any previously verified Stage-2 special corporate actions (e.g. *ST bankruptcy share transfers)
    cached_special_by_code: dict[str, dict[str, float]] = {}
    sp_path = get_parquet_dir("corporate_actions") / "special_actions.parquet"
    if sp_path.exists():
        sp_df = pd.read_parquet(sp_path)
        for _, sr in sp_df.iterrows():
            cached_special_by_code.setdefault(str(sr["code"]), {})[str(sr["ex_date"])[:10]] = float(sr["ex_ratio"])
        log.info("Loaded %d cached special corporate actions across %d stocks", len(sp_df), len(cached_special_by_code))

    bars_dir = get_parquet_dir("daily_bars")
    part_files = sorted(bars_dir.glob("year=*.parquet"))
    if not part_files:
        raise RuntimeError(f"No year=*.parquet files found in {bars_dir}")

    frames = []
    for pf in part_files:
        df_y = pd.read_parquet(pf)
        frames.append(df_y)
        log.info("Loaded %s: %d rows", pf.name, len(df_y))

    all_bars = pd.concat(frames, ignore_index=True)
    orig_cols = list(all_bars.columns)
    orig_rows = len(all_bars)

    # Deduplicate (trade_date, code) and drop zero-vol / non-positive close zombies
    all_bars = all_bars.drop_duplicates(subset=["trade_date", "code"], keep="last")
    valid_mask = (all_bars["close_raw"] > 0) & (all_bars["vol"] > 0) & (all_bars["amount"] > 0)
    dropped_zombies = int((~valid_mask).sum())
    if dropped_zombies > 0:
        all_bars = all_bars[valid_mask].copy()
        log.info("Dropped %d invalid zero-volume/zombie rows", dropped_zombies)

    all_bars = all_bars.sort_values(["code", "trade_date"]).reset_index(drop=True)

    # Stage 1: Exact multiplicative adjustment from official RPT_SHAREBONUS_DET + RPT_IPO_ALLOTMENT
    t1 = time.time()
    cleaned_groups: dict[str, pd.DataFrame] = {}
    suspect_events: list[tuple[str, str, str, float, float, float]] = []

    for code, grp in all_bars.groupby("code", sort=False):
        c_str = str(code)
        c_df = recompute_stock_multiplicative_adjustment(
            grp,
            actions=actions_idx.get(c_str),
            special_ratios=cached_special_by_code.get(c_str),
            anchor_latest_one=True,
        )
        cleaned_groups[c_str] = c_df

        # Detect any remaining post-Stage-1 extreme moves (skip row_idx < 5 which are IPO debut/no-limit days)
        if resolve_special_via_tencent and len(c_df) > 5:
            pcts = c_df["pct"].to_numpy(dtype=float)
            dates = c_df["trade_date"].astype(str).to_numpy()
            closes = c_df["close_raw"].to_numpy(dtype=float)
            # Flag rows with |pct| > 10.8% (excluding IPO first 5 bars) for Tencent HFQ verification
            idx_hits = np.where(np.abs(pcts[5:]) > 10.8)[0] + 5
            for idx in idx_hits:
                suspect_events.append(
                    (c_str, dates[idx - 1], dates[idx], float(closes[idx - 1]), float(closes[idx]), float(pcts[idx]))
                )

    log.info(
        "Stage 1 completed for %d stocks (%d rows) in %.2fs | Stage 2 suspect outliers: %d",
        len(cleaned_groups),
        len(all_bars),
        time.time() - t1,
        len(suspect_events),
    )

    # Stage 2: Verify suspect outliers against Tencent HFQ to catch bankruptcy restructuring transfers / reverse splits
    special_fixed = 0
    special_ratios_by_code: dict[str, dict[str, float]] = {}
    genuine_nolimit = 0
    tencent_unresolved = 0

    if resolve_special_via_tencent and suspect_events:
        t2 = time.time()

        def _probe_one(ev: tuple[str, str, str, float, float, float]):
            code, prev_d, cur_d, prev_c, cur_c, raw_pct = ev
            s = build_session()
            ratio, note = fetch_tencent_hfq_ratio_for_date(code, prev_d, cur_d, prev_c, cur_c, session=s)
            return code, prev_d, cur_d, prev_c, cur_c, raw_pct, ratio, note

        with ThreadPoolExecutor(max_workers=tencent_workers) as ex:
            futs = [ex.submit(_probe_one, ev) for ev in suspect_events]
            for f in as_completed(futs):
                code, prev_d, cur_d, prev_c, cur_c, raw_pct, ratio, note = f.result()
                if ratio is not None:
                    special_ratios_by_code.setdefault(code, {})[cur_d] = ratio
                    special_fixed += 1
                    log.info(
                        "Stage 2 confirmed special corporate action: %s %s (raw_pct=%.2f%%, ex_ratio=%.4f, %s)",
                        code,
                        cur_d,
                        raw_pct,
                        ratio,
                        note,
                    )
                elif note == "genuine_move":
                    genuine_nolimit += 1
                else:
                    tencent_unresolved += 1

        # Recompute affected stocks with confirmed special_ratios
        for code, sp_map in special_ratios_by_code.items():
            grp = cleaned_groups[code]
            cleaned_groups[code] = recompute_stock_multiplicative_adjustment(
                grp,
                actions=actions_idx.get(code),
                special_ratios=sp_map,
                anchor_latest_one=True,
            )

        log.info(
            "Stage 2 finished in %.2fs: confirmed_special=%d (across %d stocks), genuine_nolimit=%d, unresolved=%d",
            time.time() - t2,
            special_fixed,
            len(special_ratios_by_code),
            genuine_nolimit,
            tencent_unresolved,
        )

    final_df = pd.concat(cleaned_groups.values(), ignore_index=True)
    # Restore exact original column order
    final_df = final_df[orig_cols]

    # Pre-write sanity verification
    bad_af = int((final_df["adj_factor"].isna() | (final_df["adj_factor"] <= 0)).sum())
    if bad_af > 0:
        raise RuntimeError(f"Sanity check failed: {bad_af} rows have invalid adj_factor <= 0")
    if len(final_df) < orig_rows * 0.99:
        raise RuntimeError(f"Sanity check failed: row count dropped unexpectedly {orig_rows} -> {len(final_df)}")

    # Stage 3: Atomic partitioned write per year
    written_years: dict[str, int] = {}
    if not dry_run:
        t3 = time.time()
        final_df["_yr"] = final_df["trade_date"].astype(str).str[:4]
        for yr, grp in final_df.groupby("_yr", sort=True):
            out_path = bars_dir / f"year={yr}.parquet"
            part = grp.drop(columns=["_yr"]).sort_values(["trade_date", "code"]).reset_index(drop=True)
            write_parquet_atomic(part, out_path)
            written_years[str(yr)] = len(part)
            log.info("Wrote clean %s: %d rows", out_path.name, len(part))
        log.info("Stage 3 atomic write finished in %.2fs", time.time() - t3)
    else:
        log.info("Dry-run mode: skipped writing parquet files.")

    return {
        "orig_rows": orig_rows,
        "final_rows": len(final_df),
        "dropped_zombies": dropped_zombies,
        "stocks": len(cleaned_groups),
        "actions_count": len(actions_df),
        "stage2_suspects": len(suspect_events),
        "stage2_special_fixed": special_fixed,
        "stage2_special_stocks": len(special_ratios_by_code),
        "stage2_genuine_nolimit": genuine_nolimit,
        "stage2_unresolved": tencent_unresolved,
        "written_years": written_years,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and recalibrate historical daily_bars Parquet adjustment factors")
    parser.add_argument("--refresh-actions", action="store_true", help="Force re-download of Eastmoney corporate actions")
    parser.add_argument("--skip-tencent", action="store_true", help="Skip Stage 2 Tencent HFQ verification of extreme moves")
    parser.add_argument("--dry-run", action="store_true", help="Run full audit without modifying Parquet files")
    parser.add_argument("--workers", type=int, default=12, help="Concurrency for Stage 2 Tencent HFQ checks")
    args = parser.parse_args()

    res = run_clean_daily_bars(
        refresh_actions=args.refresh_actions,
        resolve_special_via_tencent=not args.skip_tencent,
        tencent_workers=args.workers,
        dry_run=args.dry_run,
    )
    print("\n=== CLEAN DAILY BARS SUMMARY ===")
    for k, v in res.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
