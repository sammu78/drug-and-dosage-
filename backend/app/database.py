"""SQLite database helper for application configuration, analysis metadata, model metadata, and chat sessions.

Note: Does not duplicate raw identifiable patient records.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.config import settings


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(settings.SQLITE_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create application metadata tables if they do not exist."""
    with db_session() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS app_config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_metadata (
                analysis_id TEXT PRIMARY KEY,
                module_name TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS model_experiments (
                experiment_id TEXT PRIMARY KEY,
                task_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                citations_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id)
            )
            """
        )


def save_analysis_metadata(analysis_id: str, module_name: str, summary: Dict[str, Any]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO analysis_metadata (analysis_id, module_name, summary_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(analysis_id) DO UPDATE SET
                module_name=excluded.module_name,
                summary_json=excluded.summary_json,
                created_at=excluded.created_at
            """,
            (analysis_id, module_name, json.dumps(summary), now),
        )


def get_analysis_metadata(analysis_id: str) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        row = conn.execute(
            "SELECT summary_json FROM analysis_metadata WHERE analysis_id = ?",
            (analysis_id,),
        ).fetchone()
    return json.loads(row["summary_json"]) if row else None


def save_model_experiment(
    experiment_id: str, task_name: str, model_name: str, metrics: Dict[str, Any]
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO model_experiments (experiment_id, task_name, model_name, metrics_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(experiment_id) DO UPDATE SET
                metrics_json=excluded.metrics_json,
                created_at=excluded.created_at
            """,
            (experiment_id, task_name, model_name, json.dumps(metrics), now),
        )


def list_model_experiments() -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT experiment_id, task_name, model_name, metrics_json, created_at FROM model_experiments"
        ).fetchall()
    return [
        {
            "experiment_id": r["experiment_id"],
            "task_name": r["task_name"],
            "model_name": r["model_name"],
            "metrics": json.loads(r["metrics_json"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def append_chat_message(
    session_id: str, role: str, content: str, citations: Optional[List[Dict[str, Any]]] = None
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with db_session() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chat_sessions (session_id, created_at) VALUES (?, ?)",
            (session_id, now),
        )
        conn.execute(
            """
            INSERT INTO chat_messages (session_id, role, content, citations_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, role, content, json.dumps(citations or []), now),
        )


def get_chat_history(session_id: str) -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT role, content, citations_json, created_at FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "citations": json.loads(r["citations_json"] or "[]"),
            "created_at": r["created_at"],
        }
        for r in rows
    ]
