"""A simulated clock: the agent works in whole days, not real time.

Day 0 is "today". Asking for a reply in 2 days means deliver_at = now + 2.
Stored in SQLite so a restart cannot rewind time.
"""
import sqlite3
from pathlib import Path


class Clock:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Streamlit can run the next rerun on a different script thread while the same
        # session keeps this object. The UI serialises calls, so sharing the connection is
        # safe; without this flag a day-advance would fail on the second rerun.
        self.conn = sqlite3.connect(path, timeout=10, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS clock (id INTEGER PRIMARY KEY, day INTEGER NOT NULL)"
            )

    def now(self) -> int:
        """The current simulated day. Starts at 0 and only moves forward."""
        row = self.conn.execute("SELECT day FROM clock WHERE id = 1").fetchone()
        if row is not None:
            return row["day"]
        with self.conn:
            self.conn.execute("INSERT INTO clock (id, day) VALUES (1, 0)")
        return 0

    def advance(self, days: int) -> int:
        """Move time forward and return the new day. Backwards is not allowed."""
        if days < 0:
            raise ValueError("time only moves forward")
        current = self.now()
        with self.conn:
            self.conn.execute("UPDATE clock SET day = ? WHERE id = 1", (current + days,))
        return current + days

    def close(self) -> None:
        self.conn.close()
