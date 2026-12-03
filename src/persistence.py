"""SQLite storage for graph checkpoints: one saved state per vendor thread."""
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

DB_PATH = "logs/threads.db"


def open_checkpointer(path: str = DB_PATH) -> SqliteSaver:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(connection)


def open_store(path: str = DB_PATH) -> SqliteStore:
    """Long-term memory (operator rulings), in the same file as the checkpoints.

    The store is a separate table family from the checkpointer, and it is not part of any
    thread's state: a ruling must outlive the thread that caused it. isolation_level=None
    puts SQLite in autocommit mode, which is what SqliteStore expects.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    store = SqliteStore(connection)
    store.setup()
    return store
