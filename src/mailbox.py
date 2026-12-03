"""A mailbox: a reply is scheduled for a later day, never returned instantly.

Delivery is cursor based, not consuming. Each thread remembers the id of the last
message it read and asks for anything newer. That makes reading idempotent: if the
process dies before the step's checkpoint is written, the re-run reads the same
message again instead of losing it. At-least-once, never silently dropped.
"""
import sqlite3
from pathlib import Path


class Mailbox:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=10)
        self.conn.row_factory = sqlite3.Row
        with self.conn:
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS messages (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       thread_key TEXT NOT NULL,
                       body TEXT NOT NULL,
                       deliver_at INTEGER NOT NULL
                   )"""
            )

    def send(self, thread_key: str, body: str, *, deliver_at: int) -> int:
        """Queue a message for a thread. Returns its id, which is the read cursor."""
        if deliver_at < 0:
            raise ValueError("deliver_at cannot be negative")
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO messages (thread_key, body, deliver_at) VALUES (?, ?, ?)",
                (thread_key, body, deliver_at),
            )
        return int(cursor.lastrowid)

    def take(self, thread_key: str, *, after_id: int = 0, now: int) -> dict | None:
        """The oldest message newer than after_id that is due by now, or None."""
        row = self.conn.execute(
            """SELECT id, body FROM messages
               WHERE thread_key = ? AND id > ? AND deliver_at <= ?
               ORDER BY id LIMIT 1""",
            (thread_key, after_id, now),
        ).fetchone()
        return {"id": row["id"], "body": row["body"]} if row else None

    def count_due(self, thread_key: str, *, after_id: int = 0, now: int) -> int:
        row = self.conn.execute(
            """SELECT COUNT(*) AS n FROM messages
               WHERE thread_key = ? AND id > ? AND deliver_at <= ?""",
            (thread_key, after_id, now),
        ).fetchone()
        return row["n"]

    def waiting(self, *, now: int) -> list[str]:
        """Every thread that has a message due by now, in a stable order."""
        rows = self.conn.execute(
            "SELECT DISTINCT thread_key FROM messages WHERE deliver_at <= ? ORDER BY thread_key",
            (now,),
        )
        return [row["thread_key"] for row in rows]

    def close(self) -> None:
        self.conn.close()
