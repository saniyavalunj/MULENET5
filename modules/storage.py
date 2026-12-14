"""SQLite persistence layer for investigation case state, analyst notes, and run logs."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from utils.config import DEFAULT_CONFIG


def _connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = Path(db_path or DEFAULT_CONFIG.db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create SQLite tables for case workflow state and dataset audit runs."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS case_states (
                case_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                analyst_notes TEXT DEFAULT '',
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                tx_count INTEGER NOT NULL,
                account_count INTEGER NOT NULL,
                flagged_count INTEGER NOT NULL,
                case_count INTEGER NOT NULL,
                duration_sec REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_case_state(
    case_id: str,
    status: str,
    analyst_notes: str = "",
    db_path: Optional[str] = None,
) -> None:
    """Persist investigator case status and notes."""
    init_db(db_path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO case_states (case_id, status, analyst_notes, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(case_id) DO UPDATE SET
                status = excluded.status,
                analyst_notes = excluded.analyst_notes,
                updated_at = excluded.updated_at
            """,
            (case_id, status, analyst_notes, now),
        )
        conn.commit()


def load_case_states(db_path: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    """Load persisted case statuses and notes keyed by case_id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT case_id, status, analyst_notes, updated_at FROM case_states").fetchall()
    return {r["case_id"]: dict(r) for r in rows}


def log_analysis_run(
    dataset_name: str,
    tx_count: int,
    account_count: int,
    flagged_count: int,
    case_count: int,
    duration_sec: float,
    db_path: Optional[str] = None,
) -> None:
    """Record a completed pipeline analysis run in SQLite."""
    init_db(db_path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analysis_runs (
                dataset_name, tx_count, account_count, flagged_count, case_count, duration_sec, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (dataset_name, tx_count, account_count, flagged_count, case_count, round(duration_sec, 3), now),
        )
        conn.commit()


def get_recent_runs(limit: int = 10, db_path: Optional[str] = None) -> List[Dict[str, object]]:
    """Retrieve recent dataset processing logs."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM analysis_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
