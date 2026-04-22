# db.py — SQLite persistence layer
# ==================================
"""
All SQL is parameterized. No f-string SQL anywhere.
Thread-safe: every call opens its own connection (SQLite allows that for
read-heavy workloads; for write-heavy use WAL mode as shown below).
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Generator

from config import DB_FILE


# ─────────────────────────────────────────────────────────────
# Connection helper
# ─────────────────────────────────────────────────────────────

@contextmanager
def _conn() -> Generator[sqlite3.Connection, None, None]:
    """Context manager that opens, yields, commits/closes a connection."""
    con = sqlite3.connect(DB_FILE, timeout=10)
    con.execute("PRAGMA journal_mode=WAL")   # better concurrency
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


# ─────────────────────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────────────────────

DDL = """
CREATE TABLE IF NOT EXISTS users (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT    UNIQUE NOT NULL,
    password TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    username           TEXT    NOT NULL,
    login_time         TEXT    NOT NULL,
    logout_time        TEXT,
    total_real_seconds REAL    DEFAULT 0,
    focused_seconds    REAL    DEFAULT 0,
    focus_score        INTEGER DEFAULT 0,
    active_app         TEXT,
    final_status       TEXT,
    productive_seconds REAL    DEFAULT 0,
    productivity_score REAL    DEFAULT 0
);

CREATE TABLE IF NOT EXISTS logs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL REFERENCES sessions(id),
    timestamp    TEXT    NOT NULL,
    window_title TEXT,
    process_name TEXT,
    duration_s   INTEGER DEFAULT 10,
    category     TEXT
);
"""


def init_db(seed_admin: bool = True) -> None:
    """Create tables if they don't exist and optionally seed an admin user."""
    with _conn() as con:
        con.executescript(DDL)
        if seed_admin:
            con.execute(
                "INSERT OR IGNORE INTO users (username, password) VALUES (?, ?)",
                ("admin", "admin123"),
            )
    print(f"[DB] Initialized → {DB_FILE}")


# ─────────────────────────────────────────────────────────────
# Users
# ─────────────────────────────────────────────────────────────

def get_user(username: str, password: str) -> bool:
    with _conn() as con:
        row = con.execute(
            "SELECT id FROM users WHERE username=? AND password=?",
            (username, password),
        ).fetchone()
    return row is not None


def create_user(username: str, password: str) -> None:
    with _conn() as con:
        con.execute(
            "INSERT OR IGNORE INTO users (username, password) VALUES (?, ?)",
            (username, password),
        )


# ─────────────────────────────────────────────────────────────
# Sessions
# ─────────────────────────────────────────────────────────────

def create_session(username: str) -> int:
    now = datetime.now().isoformat(sep=" ", timespec="seconds")
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO sessions (username, login_time) VALUES (?, ?)",
            (username, now),
        )
        return cur.lastrowid


def close_session(
    session_id: int,
    total_real: float,
    focused: float,
    focus_score: int,
    active_app: str,
    final_status: str,
    productive_seconds: float,
    productivity_score: float,
) -> None:
    now = datetime.now().isoformat(sep=" ", timespec="seconds")
    with _conn() as con:
        con.execute(
            """UPDATE sessions SET
                logout_time        = ?,
                total_real_seconds = ?,
                focused_seconds    = ?,
                focus_score        = ?,
                active_app         = ?,
                final_status       = ?,
                productive_seconds = ?,
                productivity_score = ?
            WHERE id = ?""",
            (
                now,
                total_real,
                focused,
                focus_score,
                active_app,
                final_status,
                productive_seconds,
                productivity_score,
                session_id,
            ),
        )


def get_all_sessions() -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM sessions ORDER BY login_time DESC"
        ).fetchall()
    return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────
# App-usage logs
# ─────────────────────────────────────────────────────────────

def insert_log(
    session_id: int,
    window_title: str,
    process_name: str,
    category: str,
    duration_s: int = 10,
) -> None:
    now = datetime.now().isoformat(sep=" ", timespec="microseconds")
    with _conn() as con:
        con.execute(
            """INSERT INTO logs
               (session_id, timestamp, window_title, process_name, duration_s, category)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (session_id, now, window_title, process_name, duration_s, category),
        )


def get_logs_for_session(session_id: int) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM logs WHERE session_id=? ORDER BY timestamp ASC",
            (session_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_today_app_usage() -> list[tuple[str, int]]:
    """Returns [(window_title, total_seconds), ...] sorted by usage DESC."""
    today = datetime.now().strftime("%Y-%m-%d")
    with _conn() as con:
        rows = con.execute(
            """SELECT window_title, SUM(duration_s) as total
               FROM logs
               WHERE timestamp LIKE ?
               GROUP BY window_title
               ORDER BY total DESC
               LIMIT 20""",
            (f"{today}%",),
        ).fetchall()
    return [(r["window_title"], r["total"]) for r in rows]


def calculate_productivity(session_id: int) -> tuple[float, float, float]:
    """Returns (productive_seconds, total_seconds, pct)."""
    with _conn() as con:
        rows = con.execute(
            "SELECT category, duration_s FROM logs WHERE session_id=?",
            (session_id,),
        ).fetchall()
    prod  = sum(r["duration_s"] for r in rows if r["category"] == "productive")
    total = sum(r["duration_s"] for r in rows)
    pct   = (prod / total * 100) if total > 0 else 0.0
    return float(prod), float(total), pct
