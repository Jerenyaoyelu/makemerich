from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any
import uuid

import duckdb
import pandas as pd

from src.infra.config import get_ops_db_path, get_parquet_dir

_INITIALIZED_DBS: set[str] = set()
_PARQUET_LOCKS_GUARD = threading.Lock()
_PARQUET_TABLE_LOCKS: dict[str, threading.Lock] = {}


def _get_parquet_table_lock(table: str) -> threading.Lock:
    """Return a per-table re-usable thread lock to serialize Parquet read-concat-replace writes."""
    key = str(table or "").strip().lower()
    with _PARQUET_LOCKS_GUARD:
        lk = _PARQUET_TABLE_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _PARQUET_TABLE_LOCKS[key] = lk
        return lk


def write_parquet_atomic(df: pd.DataFrame, target_path: Path) -> Path:
    """Write Parquet atomically via unique temp file + os.replace to prevent concurrent collisions."""
    if df is None or len(df.columns) == 0:
        raise ValueError(f"Refusing to write schema-less empty DataFrame to {target_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    # Suffix MUST NOT end with .parquet so DuckDB read_parquet('*.parquet') never globs an in-flight temp file!
    tmp_path = target_path.with_name(f"{target_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.parquet.tmp")
    try:
        df.to_parquet(tmp_path, index=False, compression="snappy")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target_path


def write_partitioned_by_year(
    df: pd.DataFrame,
    table: str,
    date_col: str = "trade_date",
    dedup_keys: list[str] | None = None,
) -> list[Path]:
    """Merge-upsert DataFrame into year-partitioned Parquet files atomically."""
    if df.empty:
        return []
    out_dir = get_parquet_dir(table)
    work = df.copy()
    work["_yr"] = work[date_col].astype(str).str[:4]
    written: list[Path] = []
    with _get_parquet_table_lock(table):
        for yr, grp in work.groupby("_yr"):
            part = grp.drop(columns=["_yr"])
            target = out_dir / f"year={yr}.parquet"
            if target.exists():
                existing = pd.read_parquet(target)
                part = pd.concat([existing, part], ignore_index=True)
                if dedup_keys:
                    part = part.drop_duplicates(subset=dedup_keys, keep="last")
            if date_col in part.columns:
                sort_cols = [c for c in ([date_col] + (dedup_keys or [])) if c in part.columns]
                # deduplicate sort_cols preserving order
                sort_cols = list(dict.fromkeys(sort_cols))
                part = part.sort_values(sort_cols).reset_index(drop=True)
            write_parquet_atomic(part, target)
            written.append(target)
    return written


class DuckDBWarehouse:
    """Stateless in-memory DuckDB reader over immutable Parquet partitions."""

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir or get_parquet_dir()

    def table_glob(self, table: str) -> str:
        p = self.base_dir / table
        return str((p / "*.parquet").as_posix())

    def has_table(self, table: str) -> bool:
        p = self.base_dir / table
        return p.exists() and any(p.glob("*.parquet"))

    def query(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        con = duckdb.connect(database=":memory:")
        try:
            con.execute("SET memory_limit='400MB'; SET threads=2;")
            for tbl in [
                "daily_bars",
                "index_bars",
                "holders_pit",
                "announcements",
                "limit_up_pool",
                "lhb_seats",
            ]:
                if self.has_table(tbl):
                    glob_path = self.table_glob(tbl)
                    con.execute(
                        f"CREATE VIEW {tbl} AS SELECT * FROM read_parquet('{glob_path}', union_by_name=true)"
                    )
            if params:
                return con.execute(sql, params).df()
            return con.execute(sql).df()
        finally:
            con.close()


OPS_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS job_runs (
    run_id TEXT PRIMARY KEY,
    job_name TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    degraded INTEGER DEFAULT 0,
    rows_written INTEGER DEFAULT 0,
    message TEXT
);

CREATE TABLE IF NOT EXISTS daily_signals (
    trade_date TEXT NOT NULL,
    code TEXT NOT NULL,
    name TEXT,
    track TEXT NOT NULL,
    role TEXT,
    stage TEXT,
    main_theme TEXT,
    theme_tier TEXT,
    capital_score REAL,
    pit_free_yi REAL,
    price_raw REAL,
    reg_status TEXT,
    boards_left REAL,
    catalyst_tag TEXT,
    neg_flag INTEGER DEFAULT 0,
    open_min_px REAL,
    open_max_px REAL,
    auc_amt_min_yi REAL,
    auc_amt_max_yi REAL,
    pos_cap REAL,
    regime_state TEXT,
    action_note TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, code)
);

CREATE TABLE IF NOT EXISTS regime_history (
    trade_date TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    max_board INTEGER,
    fb_cnt INTEGER,
    promo_2to3 REAL,
    zt_prem_close REAL,
    nuclear_cnt INTEGER,
    dt_cnt INTEGER,
    mkt_amt_tril REAL,
    cap_zt_cnt INTEGER,
    track1_cap REAL,
    track2_cap REAL,
    cooldown_active INTEGER DEFAULT 0,
    reason TEXT
);

CREATE TABLE IF NOT EXISTS watchlist_0925 (
    trade_date TEXT NOT NULL,
    code TEXT NOT NULL,
    name TEXT,
    role TEXT,
    track TEXT,
    prev_close REAL,
    prev_amount REAL,
    pit_free_yi REAL,
    main_theme TEXT,
    is_yizi_prev INTEGER DEFAULT 0,
    open_min_pct REAL,
    open_max_pct REAL,
    PRIMARY KEY (trade_date, code)
);

CREATE TABLE IF NOT EXISTS auction_decisions (
    trade_date TEXT NOT NULL,
    code TEXT NOT NULL,
    name TEXT,
    track TEXT,
    pre_close REAL,
    open_px REAL,
    open_pct REAL,
    auc_amt_yi REAL,
    auc_ratio REAL,
    decision TEXT NOT NULL,
    reason TEXT,
    checked_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, code)
);

CREATE TABLE IF NOT EXISTS positions (
    pos_id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL,
    name TEXT,
    track TEXT NOT NULL,
    account_type TEXT NOT NULL DEFAULT 'SIM_SHORT',
    entry_regime TEXT DEFAULT '',
    entry_date TEXT NOT NULL,
    entry_price REAL NOT NULL,
    shares INTEGER DEFAULT 0,
    pos_pct REAL DEFAULT 0.10,
    status TEXT NOT NULL DEFAULT 'OPEN',
    exit_date TEXT,
    exit_price REAL,
    exit_reason TEXT,
    review_note TEXT DEFAULT '',
    pnl_pct REAL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_reports (
    report_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    passed_admission INTEGER NOT NULL,
    metrics_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bot_chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_context TEXT,
    model TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bot_chat_cid ON bot_chat_history(chat_id, id DESC);

CREATE TABLE IF NOT EXISTS bot_session_summary (
    chat_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL DEFAULT '',
    last_summarized_msg_id INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bot_memory_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL DEFAULT 'global',
    category TEXT NOT NULL,
    entity_code TEXT DEFAULT '',
    content TEXT NOT NULL,
    salience REAL NOT NULL DEFAULT 0.7,
    valid_until TEXT DEFAULT '',
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by INTEGER DEFAULT NULL,
    source TEXT DEFAULT 'auto',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bot_mem_active ON bot_memory_items(status, category, entity_code);

CREATE TABLE IF NOT EXISTS bot_watchlist (
    code TEXT PRIMARY KEY,
    name TEXT DEFAULT '',
    bucket TEXT NOT NULL DEFAULT 'SHORT',
    note TEXT DEFAULT '',
    target_buy_px REAL DEFAULT NULL,
    added_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bot_predictions (
    pred_id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL DEFAULT '',
    pred_date TEXT NOT NULL,
    code TEXT NOT NULL,
    name TEXT DEFAULT '',
    verdict TEXT NOT NULL,
    confidence REAL DEFAULT 0.65,
    base_price REAL DEFAULT 0.0,
    rationale TEXT DEFAULT '',
    model TEXT DEFAULT '',
    t1_buyable INTEGER DEFAULT NULL,
    ret_t1 REAL DEFAULT NULL,
    ret_t3 REAL DEFAULT NULL,
    ret_t5 REAL DEFAULT NULL,
    close_ret_t3 REAL DEFAULT NULL,
    close_ret_t5 REAL DEFAULT NULL,
    graded_at TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bot_pred_date ON bot_predictions(pred_date DESC, code);

CREATE TABLE IF NOT EXISTS reversal_signals (
    trade_date TEXT NOT NULL,
    code TEXT NOT NULL,
    name TEXT,
    industry TEXT,
    close_raw REAL,
    pct REAL,
    drawdown_60d REAL,
    vol_ratio REAL,
    turnover REAL,
    rsi14 REAL,
    ma5 REAL,
    ma20 REAL,
    ma60 REAL,
    pit_free_yi REAL,
    main_net_3d_yi REAL DEFAULT 0.0,
    score REAL,
    pattern_tag TEXT,
    entry_min_px REAL,
    entry_max_px REAL,
    stop_loss_px REAL,
    target_px REAL,
    rr_ratio REAL,
    pos_cap REAL DEFAULT 0.15,
    neg_flag INTEGER DEFAULT 0,
    action_note TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, code)
);

CREATE TABLE IF NOT EXISTS price_alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL,
    name TEXT DEFAULT '',
    alert_type TEXT NOT NULL DEFAULT 'CUSTOM',
    direction TEXT NOT NULL DEFAULT 'LTE',
    trigger_px REAL NOT NULL,
    action_text TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    one_shot INTEGER NOT NULL DEFAULT 1,
    triggered_at TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_price_alerts_active ON price_alerts(status, code);

CREATE TABLE IF NOT EXISTS ic_sessions (
    session_id TEXT PRIMARY KEY,
    code TEXT NOT NULL,
    name TEXT DEFAULT '',
    as_of_date TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'L2_MID',
    horizon TEXT NOT NULL DEFAULT 'MID_20D',
    data_health TEXT NOT NULL DEFAULT 'PASS',
    data_health_json TEXT DEFAULT '{}',
    regime_state TEXT DEFAULT '',
    base_price REAL DEFAULT 0.0,
    fact_digest_md TEXT DEFAULT '',
    web_snapshot_json TEXT DEFAULT '[]',
    final_rating TEXT NOT NULL DEFAULT 'WATCH',
    vetoed_by TEXT DEFAULT '',
    entry_zone TEXT DEFAULT '',
    target_px REAL DEFAULT 0.0,
    stop_px REAL DEFAULT 0.0,
    pos_cap_pct REAL DEFAULT 0.0,
    windvanes_json TEXT DEFAULT '[]',
    verdict_md TEXT DEFAULT '',
    joint_report_md TEXT DEFAULT '',
    report_path TEXT DEFAULT '',
    ret_5d REAL DEFAULT NULL,
    ret_20d REAL DEFAULT NULL,
    ret_60d REAL DEFAULT NULL,
    max_gain_20d REAL DEFAULT NULL,
    max_dd_20d REAL DEFAULT NULL,
    graded_status TEXT NOT NULL DEFAULT 'PENDING',
    graded_at TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ic_sessions_code_date ON ic_sessions(code, as_of_date DESC);
CREATE INDEX IF NOT EXISTS idx_ic_sessions_graded ON ic_sessions(graded_status, as_of_date DESC);

CREATE TABLE IF NOT EXISTS ic_agent_opinions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    agent_name TEXT DEFAULT '',
    round1_md TEXT DEFAULT '',
    round2_md TEXT DEFAULT '',
    stance TEXT NOT NULL DEFAULT 'WATCH',
    horizon TEXT NOT NULL DEFAULT 'MID_20D',
    confidence REAL DEFAULT 50.0,
    entry_zone TEXT DEFAULT '',
    target_px REAL DEFAULT 0.0,
    stop_px REAL DEFAULT 0.0,
    key_tags_json TEXT DEFAULT '[]',
    lessons_used_json TEXT DEFAULT '[]',
    weight_used REAL DEFAULT 0.20,
    score_5d REAL DEFAULT NULL,
    score_20d REAL DEFAULT NULL,
    score_60d REAL DEFAULT NULL,
    brier_score REAL DEFAULT NULL,
    outcome_tag TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ic_opinions_session ON ic_agent_opinions(session_id, agent_id);
CREATE INDEX IF NOT EXISTS idx_ic_opinions_agent ON ic_agent_opinions(agent_id, outcome_tag);

CREATE TABLE IF NOT EXISTS ic_agent_lessons (
    lesson_id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id TEXT NOT NULL,
    lesson_type TEXT NOT NULL DEFAULT 'PITFALL',
    regime_tag TEXT DEFAULT 'ALL',
    pattern_tag TEXT DEFAULT 'ALL',
    content TEXT NOT NULL,
    evidence_sessions_json TEXT DEFAULT '[]',
    hit_count INTEGER NOT NULL DEFAULT 0,
    miss_count INTEGER NOT NULL DEFAULT 0,
    salience REAL NOT NULL DEFAULT 0.70,
    status TEXT NOT NULL DEFAULT 'candidate',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ic_lessons_agent_status ON ic_agent_lessons(agent_id, status);

CREATE TABLE IF NOT EXISTS ic_agent_weights (
    agent_id TEXT NOT NULL,
    regime_state TEXT NOT NULL DEFAULT 'ALL',
    horizon TEXT NOT NULL DEFAULT 'MID_20D',
    sample_n INTEGER NOT NULL DEFAULT 0,
    win_rate REAL DEFAULT 0.0,
    veto_dodge_rate REAL DEFAULT 0.0,
    avg_return REAL DEFAULT 0.0,
    brier_score REAL DEFAULT 0.25,
    weight REAL NOT NULL DEFAULT 0.20,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, regime_state, horizon)
);
"""


class OpsDB:
    """SQLite WAL database for live operational state, signals, and positions."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or get_ops_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        db_key = str(self.db_path.resolve())
        if db_key not in _INITIALIZED_DBS:
            self._init_schema()
            _INITIALIZED_DBS.add(db_key)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=15)
        con.execute("PRAGMA busy_timeout=15000;")
        con.execute("PRAGMA synchronous=NORMAL;")
        return con

    def _init_schema(self) -> None:
        with closing(self._connect()) as con:
            con.executescript(OPS_SCHEMA_SQL)
            # Safe idempotent migrations for existing ops.db files
            for tbl, col, ddl in (
                ("positions", "account_type", "TEXT NOT NULL DEFAULT 'SIM_SHORT'"),
                ("positions", "entry_regime", "TEXT DEFAULT ''"),
                ("positions", "review_note", "TEXT DEFAULT ''"),
                ("bot_watchlist", "target_buy_px", "REAL DEFAULT NULL"),
                ("ic_sessions", "joint_report_md", "TEXT DEFAULT ''"),
                ("ic_sessions", "report_path", "TEXT DEFAULT ''"),
            ):
                cols = {r[1] for r in con.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if col not in cols:
                    con.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {ddl}")
            con.commit()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with closing(self._connect()) as con:
            con.execute(sql, params)
            con.commit()

    def query_df(self, sql: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
        with closing(self._connect()) as con:
            return pd.read_sql_query(sql, con, params=params)

    def upsert_df(self, table: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        cols = list(df.columns)
        placeholders = ",".join(["?"] * len(cols))
        col_sql = ",".join(cols)
        sql = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({placeholders})"
        rows = [tuple(None if pd.isna(v) else v for v in r) for r in df.itertuples(index=False, name=None)]
        with closing(self._connect()) as con:
            con.executemany(sql, rows)
            con.commit()
        return len(rows)

    def save_backtest_report(
        self, report_id: str, created_at: str, strategy_name: str, passed: bool, metrics: dict[str, Any]
    ) -> None:
        self.execute(
            "INSERT OR REPLACE INTO backtest_reports (report_id, created_at, strategy_name, passed_admission, metrics_json) VALUES (?,?,?,?,?)",
            (report_id, created_at, strategy_name, int(passed), json.dumps(metrics, ensure_ascii=False)),
        )

    def get_setting(self, key: str, default: str = "") -> str:
        df = self.query_df("SELECT value FROM app_settings WHERE key = ?", (key,))
        if df.empty or pd.isna(df["value"].iloc[0]):
            return default
        return str(df["value"].iloc[0])

    def set_setting(self, key: str, value: str) -> None:
        from datetime import datetime

        self.execute(
            "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES (?,?,?)",
            (key, value, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )

    def append_chat_turn(
        self,
        chat_id: str,
        role: str,
        content: str,
        tool_context: str = "",
        model: str = "",
    ) -> None:
        from datetime import datetime

        self.execute(
            "INSERT INTO bot_chat_history (chat_id, role, content, tool_context, model, created_at) VALUES (?,?,?,?,?,?)",
            (chat_id, role, content, tool_context[:8000], model, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )

    def get_recent_chat_history(self, chat_id: str, limit_msgs: int = 12) -> list[dict[str, str]]:
        df = self.query_df(
            "SELECT role, content FROM bot_chat_history WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (chat_id, int(limit_msgs)),
        )
        if df.empty:
            return []
        df = df.iloc[::-1]
        return [{"role": str(r["role"]), "content": str(r["content"])} for _, r in df.iterrows()]

    def get_recent_chat_history_with_ids(self, chat_id: str, limit_msgs: int = 20) -> list[dict[str, Any]]:
        df = self.query_df(
            "SELECT id, role, content, created_at FROM bot_chat_history WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (chat_id, int(limit_msgs)),
        )
        if df.empty:
            return []
        df = df.iloc[::-1]
        return [
            {
                "id": int(r["id"]),
                "role": str(r["role"]),
                "content": str(r["content"]),
                "created_at": str(r["created_at"]),
            }
            for _, r in df.iterrows()
        ]

    def get_session_summary(self, chat_id: str) -> tuple[str, int]:
        df = self.query_df(
            "SELECT summary, last_summarized_msg_id FROM bot_session_summary WHERE chat_id = ?",
            (chat_id,),
        )
        if df.empty:
            return "", 0
        return str(df["summary"].iloc[0] or ""), int(df["last_summarized_msg_id"].iloc[0] or 0)

    def save_session_summary(self, chat_id: str, summary: str, last_msg_id: int) -> None:
        from datetime import datetime

        self.execute(
            "INSERT OR REPLACE INTO bot_session_summary (chat_id, summary, last_summarized_msg_id, updated_at) VALUES (?,?,?,?)",
            (chat_id, summary.strip()[:1200], int(last_msg_id), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )

    def add_memory_item(
        self,
        category: str,
        content: str,
        entity_code: str = "",
        salience: float = 0.7,
        valid_until: str = "",
        source: str = "auto",
        chat_id: str = "global",
    ) -> int:
        from datetime import datetime

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as con:
            cur = con.execute(
                """
                INSERT INTO bot_memory_items
                (chat_id, category, entity_code, content, salience, valid_until, access_count, last_accessed_at, status, source, created_at, updated_at)
                VALUES (?,?,?,?,?,?,0,'','active',?,?,?)
                """,
                (chat_id, category, entity_code, content.strip()[:400], float(salience), valid_until, source, now, now),
            )
            con.commit()
            return int(cur.lastrowid)

    def supersede_memory_item(self, old_id: int, new_id: int) -> None:
        from datetime import datetime

        self.execute(
            "UPDATE bot_memory_items SET status = 'superseded', superseded_by = ?, updated_at = ? WHERE id = ?",
            (int(new_id), datetime.now().strftime("%Y-%m-%d %H:%M:%S"), int(old_id)),
        )

    def set_memory_status(self, mem_id: int, status: str) -> None:
        from datetime import datetime

        self.execute(
            "UPDATE bot_memory_items SET status = ?, updated_at = ? WHERE id = ?",
            (status, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), int(mem_id)),
        )

    def list_active_memories(self, category: str | None = None, entity_code: str | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM bot_memory_items WHERE status = 'active'"
        params: list[Any] = []
        if category:
            sql += " AND category = ?"
            params.append(category)
        if entity_code is not None:
            sql += " AND entity_code = ?"
            params.append(entity_code)
        sql += " ORDER BY salience DESC, updated_at DESC"
        return self.query_df(sql, tuple(params))

    def touch_memory_items(self, mem_ids: list[int]) -> None:
        if not mem_ids:
            return
        from datetime import datetime

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        placeholders = ",".join(["?"] * len(mem_ids))
        self.execute(
            f"UPDATE bot_memory_items SET access_count = access_count + 1, last_accessed_at = ? WHERE id IN ({placeholders})",
            tuple([now] + [int(x) for x in mem_ids]),
        )

    def upsert_watchlist(
        self,
        code: str,
        name: str = "",
        bucket: str = "SHORT",
        note: str = "",
        target_buy_px: float | None = None,
    ) -> None:
        from datetime import datetime

        t_px = float(target_buy_px) if (target_buy_px is not None and float(target_buy_px) > 0) else None
        self.execute(
            "INSERT OR REPLACE INTO bot_watchlist (code, name, bucket, note, target_buy_px, added_at) VALUES (?,?,?,?,?,?)",
            (code, name, bucket.upper(), note.strip()[:200], t_px, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )

    def remove_watchlist(self, code: str) -> None:
        self.execute("DELETE FROM bot_watchlist WHERE code = ?", (code,))

    def list_watchlist(self) -> pd.DataFrame:
        return self.query_df("SELECT * FROM bot_watchlist ORDER BY bucket ASC, added_at DESC")

    def add_price_alert(
        self,
        code: str,
        trigger_px: float,
        direction: str = "LTE",
        alert_type: str = "CUSTOM",
        action_text: str = "",
        name: str = "",
        one_shot: bool = True,
    ) -> int:
        from datetime import datetime

        dir_norm = "GTE" if str(direction).upper() in ("GTE", ">=", "UP", "ABOVE", "TAKE_PROFIT", "PROFIT") else "LTE"
        now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # Avoid exact duplicate active alert on same (code, direction, trigger_px)
        dup = self.query_df(
            "SELECT alert_id FROM price_alerts WHERE code = ? AND direction = ? AND ABS(trigger_px - ?) < 0.005 AND status = 'ACTIVE' LIMIT 1",
            (code, dir_norm, float(trigger_px)),
        )
        if not dup.empty:
            aid = int(dup["alert_id"].iloc[0])
            self.execute(
                "UPDATE price_alerts SET alert_type = ?, action_text = ?, name = COALESCE(NULLIF(?, ''), name) WHERE alert_id = ?",
                (str(alert_type).upper(), action_text.strip()[:200], name.strip(), aid),
            )
            return aid
        with closing(self._connect()) as con:
            cur = con.execute(
                """
                INSERT INTO price_alerts (code, name, alert_type, direction, trigger_px, action_text, status, one_shot, created_at)
                VALUES (?,?,?,?,?,?, 'ACTIVE', ?, ?)
                """,
                (code, name.strip(), str(alert_type).upper(), dir_norm, round(float(trigger_px), 3), action_text.strip()[:200], int(one_shot), now_s),
            )
            con.commit()
            return int(cur.lastrowid)

    def list_price_alerts(self, active_only: bool = True, code: str | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM price_alerts WHERE 1=1"
        params: list[Any] = []
        if active_only:
            sql += " AND status = 'ACTIVE'"
        if code:
            sql += " AND code = ?"
            params.append(code)
        sql += " ORDER BY code ASC, direction ASC, trigger_px ASC"
        return self.query_df(sql, tuple(params))

    def delete_price_alert(self, alert_id: int) -> int:
        with closing(self._connect()) as con:
            cur = con.execute("DELETE FROM price_alerts WHERE alert_id = ?", (int(alert_id),))
            con.commit()
            return int(cur.rowcount or 0)

    def mark_price_alert_triggered(self, alert_id: int) -> None:
        from datetime import datetime

        self.execute(
            "UPDATE price_alerts SET status = 'TRIGGERED', triggered_at = ? WHERE alert_id = ?",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), int(alert_id)),
        )

    def cleanup_old_chat_tool_context(self, keep_days: int = 30) -> int:
        from datetime import datetime, timedelta

        cutoff = (datetime.now() - timedelta(days=int(keep_days))).strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as con:
            cur = con.execute(
                "UPDATE bot_chat_history SET tool_context = '' WHERE created_at < ? AND length(coalesce(tool_context, '')) > 0",
                (cutoff,),
            )
            con.commit()
            return int(cur.rowcount or 0)
