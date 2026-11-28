"""User-scoped SQLite persistence for recent analytics conversations."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def _connect(database_path: Path | str) -> sqlite3.Connection:
    resolved_path = Path(database_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(resolved_path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS analytics_history (
            history_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            thread_id TEXT,
            question TEXT NOT NULL,
            status TEXT NOT NULL,
            response_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, history_id)
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_analytics_history_user_updated
        ON analytics_history (user_id, updated_at DESC)
        """
    )
    connection.commit()
    return connection


@contextmanager
def _connection(database_path: Path | str):
    connection = _connect(database_path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _safe_response(response: dict[str, Any]) -> dict[str, Any]:
    snapshot = dict(response)
    if snapshot.get("status") == "failed":
        snapshot["error"] = {
            "error_type": "WorkflowError",
            "message": "The analytics request could not be completed.",
            "retryable": False,
            "stage": None,
        }
    return snapshot


def save_history(
    database_path: Path | str,
    user_id: str,
    response: dict[str, Any],
) -> str:
    if not user_id:
        raise ValueError("A user ID is required to save history.")
    thread_id = response.get("thread_id")
    history_id = (
        thread_id
        if isinstance(thread_id, str) and thread_id
        else str(uuid4())
    )
    now = datetime.now(timezone.utc).isoformat()
    safe_response = _safe_response(response)
    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO analytics_history (
                history_id, user_id, thread_id, question, status,
                response_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, history_id) DO UPDATE SET
                thread_id = excluded.thread_id,
                question = excluded.question,
                status = excluded.status,
                response_json = excluded.response_json,
                updated_at = excluded.updated_at
            """,
            (
                history_id,
                user_id,
                thread_id if isinstance(thread_id, str) else None,
                str(response.get("question", "")),
                str(response.get("status", "failed")),
                json.dumps(safe_response, ensure_ascii=True),
                now,
                now,
            ),
        )
    return history_id


def list_history(
    database_path: Path | str,
    user_id: str,
    limit: int = 50,
) -> list[dict[str, Any]]:
    bounded_limit = max(1, min(limit, 100))
    with _connection(database_path) as connection:
        rows = connection.execute(
            """
            SELECT history_id, thread_id, question, status, updated_at
            FROM analytics_history
            WHERE user_id = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (user_id, bounded_limit),
        ).fetchall()
    return [dict(row) for row in rows]


def get_history(
    database_path: Path | str,
    user_id: str,
    history_id: str,
) -> dict[str, Any] | None:
    with _connection(database_path) as connection:
        row = connection.execute(
            """
            SELECT history_id, thread_id, question, status,
                   response_json, created_at, updated_at
            FROM analytics_history
            WHERE user_id = ? AND history_id = ?
            """,
            (user_id, history_id),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["response"] = json.loads(result.pop("response_json"))
    return result


def clear_history(database_path: Path | str, user_id: str) -> int:
    with _connection(database_path) as connection:
        cursor = connection.execute(
            "DELETE FROM analytics_history WHERE user_id = ?",
            (user_id,),
        )
        return int(cursor.rowcount)
