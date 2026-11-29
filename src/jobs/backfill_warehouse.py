from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from src.collectors.em_holders import fetch_quarter_holders_pit
from src.collectors.em_kline import fetch_benchmark_indices, fetch_kline_batch
from src.collectors.em_market import fetch_full_market_snapshot
from src.collectors.ths_pool import fetch_limit_up_pool_safe
from src.infra.config import get_parquet_dir
from src.infra.logger import get_logger
from src.infra.storage import write_parquet_atomic, write_partitioned_by_year

log = get_logger("jobs.backfill")

ALL_QUARTERS = [
    f"{yr}-{md}"
    for yr in range(2019, 2027)
    for md in ("03-31", "06-30", "09-30", "12-31")
    if f"{yr}-{md}" <= "2026-09-30"
]


def backfill_indices(beg: str = "20180901", end: str = "20261231") -> list[str]:
    df = fetch_benchmark_indices(beg=beg, end=end)
    if df.empty:
        raise RuntimeError("Failed to fetch benchmark indices")
    write_parquet_atomic(df, get_parquet_dir("index_bars") / "indices.parquet")
    sh_dates = sorted(df[df["index_key"] == "sh_main"]["trade_date"].unique().tolist())
    log.info("Saved benchmark indices: %d total rows, latest date=%s", len(df), sh_dates[-1])
    return sh_dates


def backfill_daily_bars(
    latest_date: str,
    beg: str = "20181001",
    end: str = "20261231",
    main_only: bool = True,
    workers: int = 14,
) -> None:
    snap = fetch_full_market_snapshot(latest_date)
    write_parquet_atomic(snap, get_parquet_dir("daily_bars").parent / "latest_snapshot.parquet")
    target = snap[snap["board"].isin(["sh_main", "sz_main"])].copy() if main_only else snap.copy()
    log.info("Starting dual kline backfill for %d stocks (main_only=%s)...", len(target), main_only)

    # Process in chunks of 400 to keep memory low and checkpoint progress
    chunk_size = 400
    for i in range(0, len(target), chunk_size):
        chunk = target.iloc[i : i + chunk_size]
        t0 = time.time()
        bars = fetch_kline_batch(chunk, beg=beg, end=end, workers=workers)
        if not bars.empty:
            write_partitioned_by_year(bars, "daily_bars", date_col="trade_date", dedup_keys=["trade_date", "code"])
        log.info(
            "Chunk %d-%d/%d saved (%d bars) in %.1fs",
            i + 1, min(i + chunk_size, len(target)), len(target), len(bars), time.time() - t0,
        )


def backfill_holders_pit(quarters: list[str] | None = None, workers: int = 8) -> None:
    qlist = quarters or ALL_QUARTERS
    out_dir = get_parquet_dir("holders_pit")
    for q in qlist:
        q_tag = f"{q[:4]}Q{int(q[5:7]) // 3}"
        target = out_dir / f"quarter={q_tag}.parquet"
        if target.exists():
            log.info("Holders %s already exists, skipping", q_tag)
            continue
        t0 = time.time()
        df = fetch_quarter_holders_pit(q, workers=workers)
        if not df.empty:
            write_parquet_atomic(df, target)
            log.info("Saved holders_pit %s (%d stocks) in %.1fs", q_tag, len(df), time.time() - t0)


def backfill_ths_pool(trading_dates: list[str], recent_days: int = 20) -> None:
    dates = trading_dates[-recent_days:]
    frames = []
    for d in dates:
        try:
            df, degraded = fetch_limit_up_pool_safe(d)
            if not df.empty:
                frames.append(df)
        except Exception as exc:
            log.warning("THS pool skip %s: %s", d, exc)
    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        write_partitioned_by_year(all_df, "limit_up_pool", date_col="trade_date", dedup_keys=["trade_date", "code"])
        log.info("Saved limit_up_pool for %d recent trading days (%d rows)", len(frames), len(all_df))


def main() -> None:
    parser = argparse.ArgumentParser(description="makemerich v2 warehouse cold-start backfill")
    parser.add_argument("--all-boards", action="store_true", help="Include GEM/STAR/BJ in kline backfill")
    parser.add_argument("--skip-klines", action="store_true")
    parser.add_argument("--skip-holders", action="store_true")
    parser.add_argument("--ths-days", type=int, default=20, help="Recent trading days to backfill THS limit-up pool")
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()

    t_start = time.time()
    sh_dates = backfill_indices()
    latest_date = sh_dates[-1]

    if not args.skip_holders:
        backfill_holders_pit(workers=8)
    if not args.skip_klines:
        backfill_daily_bars(latest_date, main_only=not args.all_boards, workers=args.workers)
    if args.ths_days > 0:
        backfill_ths_pool(sh_dates, recent_days=args.ths_days)

    log.info("Warehouse backfill complete in %.1f minutes!", (time.time() - t_start) / 60.0)


if __name__ == "__main__":
    main()
