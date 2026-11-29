from __future__ import annotations

from datetime import datetime
import uuid

from src.collectors.em_holders import fetch_quarter_holders_pit
from src.infra.config import get_parquet_dir
from src.infra.logger import get_logger
from src.infra.storage import OpsDB, write_parquet_atomic

log = get_logger("jobs.weekly_sync")


def _recent_quarters(n: int = 2) -> list[str]:
    now = datetime.now()
    yr = now.year
    cands = []
    for y in (yr - 1, yr):
        for md in ("03-31", "06-30", "09-30", "12-31"):
            d = f"{y}-{md}"
            if d <= now.strftime("%Y-%m-%d"):
                cands.append(d)
    return cands[-n:]


def run_weekly_sync() -> dict:
    """Sunday 20:00 weekly maintenance: refresh latest 2 quarters of PIT freeholders."""
    ops = OpsDB()
    run_id = f"weekly_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    td = datetime.now().strftime("%Y-%m-%d")

    out_dir = get_parquet_dir("holders_pit")
    total_rows = 0
    for q in _recent_quarters(2):
        q_tag = f"{q[:4]}Q{int(q[5:7]) // 3}"
        df = fetch_quarter_holders_pit(q, workers=8)
        if not df.empty:
            write_parquet_atomic(df, out_dir / f"quarter={q_tag}.parquet")
            total_rows += len(df)
            log.info("Weekly synced holders_pit %s: %d stocks", q_tag, len(df))

    ops.execute(
        "INSERT OR REPLACE INTO job_runs VALUES (?,?,?,?,?,?,?,?,?)",
        (run_id, "weekly_sync", td, started, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "OK", 0, total_rows, f"synced {total_rows} holder rows"),
    )
    return {"synced_rows": total_rows}


if __name__ == "__main__":
    run_weekly_sync()
