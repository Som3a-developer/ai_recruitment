"""
database.py
-----------
SQLite persistence layer for the AI Recruitment System.

Tables
------
requests  — every analysis run (job title, description, route, top_k, timestamp)
results   — ranked candidates linked to a request
history   — full JSON snapshot of each run for the State Inspector
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sqlite3
import json
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

import config

logger = logging.getLogger(__name__)


def get_connection() -> sqlite3.Connection:
    """Open (or create) the SQLite database and return a connection."""
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row   # rows behave like dicts
    return conn


def init_db():
    """Create all tables if they don't exist yet. Safe to call on every startup."""
    conn = get_connection()
    with conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS requests (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                task        TEXT    NOT NULL,
                job_desc    TEXT    NOT NULL,
                route       TEXT    NOT NULL,
                top_k       INTEGER NOT NULL,
                threshold   REAL    NOT NULL,
                n_retrieved INTEGER DEFAULT 0,
                n_ranked    INTEGER DEFAULT 0,
                n_reports   INTEGER DEFAULT 0,
                created_at  TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS results (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id   INTEGER NOT NULL REFERENCES requests(id),
                candidate    TEXT    NOT NULL,
                rank         INTEGER,
                final_score  REAL,
                skill_match  REAL,
                experience   REAL,
                education    REAL,
                certifications REAL,
                keyword_relevance REAL,
                recommendation TEXT,
                created_at   TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id  INTEGER NOT NULL REFERENCES requests(id),
                state_json  TEXT    NOT NULL,
                created_at  TEXT    NOT NULL
            );
        """)
    conn.close()
    logger.info("SQLite DB initialised at %s", config.DB_PATH)


def save_request(state: Dict[str, Any]) -> int:
    """
    Insert a new row into `requests` and return the new request_id.
    Called by memory_update_node after a successful graph run.
    """
    conn = get_connection()
    now  = datetime.utcnow().isoformat()
    with conn:
        cur = conn.execute(
            """INSERT INTO requests
               (task, job_desc, route, top_k, threshold,
                n_retrieved, n_ranked, n_reports, created_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                state.get("task", ""),
                state.get("job_description", "")[:500],  # truncate for DB
                state.get("route", "rank"),
                state.get("top_k", 3),
                state.get("similarity_threshold", 0.30),
                len(state.get("retrieved_candidates", [])),
                len(state.get("rankings", [])),
                len(state.get("reports", [])),
                now,
            ),
        )
        request_id = cur.lastrowid

    # Save per-candidate results
    rankings = state.get("rankings") or state.get("retrieved_candidates", [])
    reports  = {r["name"]: r.get("report", {}) for r in state.get("reports", [])}

    rows = []
    for c in rankings:
        sc  = c.get("scores", {})
        rpt = reports.get(c["name"], {})
        rows.append((
            request_id,
            c["name"],
            c.get("rank"),
            sc.get("final_score"),
            sc.get("skill_match"),
            sc.get("experience"),
            sc.get("education"),
            sc.get("certifications"),
            sc.get("keyword_relevance"),
            rpt.get("recommendation", ""),
            now,
        ))

    with conn:
        conn.executemany(
            """INSERT INTO results
               (request_id, candidate, rank, final_score,
                skill_match, experience, education, certifications,
                keyword_relevance, recommendation, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )

    # Save full state snapshot
    safe_state = {k: v for k, v in state.items() if k not in ("resumes",)}
    with conn:
        conn.execute(
            "INSERT INTO history (request_id, state_json, created_at) VALUES (?,?,?)",
            (request_id, json.dumps(safe_state, default=str), now),
        )

    conn.close()
    logger.info("Saved request_id=%d to SQLite.", request_id)
    return request_id


def load_requests(limit: int = 50) -> List[Dict]:
    """Return the last `limit` requests ordered by most recent first."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM requests ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def load_results(request_id: int) -> List[Dict]:
    """Return all candidate results for a given request_id."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM results WHERE request_id=? ORDER BY rank ASC",
        (request_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def load_history_snapshot(request_id: int) -> Optional[Dict]:
    """Return the full state JSON snapshot for a given request_id."""
    conn = get_connection()
    row = conn.execute(
        "SELECT state_json FROM history WHERE request_id=?", (request_id,)
    ).fetchone()
    conn.close()
    if row:
        try:
            return json.loads(row["state_json"])
        except Exception:
            return None
    return None


def delete_request(request_id: int):
    """Delete a request and all linked rows (cascade)."""
    conn = get_connection()
    with conn:
        conn.execute("DELETE FROM results WHERE request_id=?", (request_id,))
        conn.execute("DELETE FROM history WHERE request_id=?", (request_id,))
        conn.execute("DELETE FROM requests WHERE id=?", (request_id,))
    conn.close()
    logger.info("Deleted request_id=%d.", request_id)


# Initialise on import
init_db()
