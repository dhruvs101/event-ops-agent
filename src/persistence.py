"""SQLite storage for graph checkpoints: one saved state per vendor thread."""
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

DB_PATH = "logs/threads.db"


def open_checkpointer(path: str = DB_PATH) -> SqliteSaver:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(connection)
