"""Pluggable usage-storage backends for the rate limiter.

Two implementations with the same tiny interface:
  - MemoryBackend  : in-process dict (default; used by tests, single process)
  - SqliteBackend  : file-backed, survives restarts, safe across processes

Swap in a Redis/DB backend later by implementing get/put/delete/clear.
Values are plain JSON-serializable dicts (the rate limiter's Usage record).
"""
import json
import os
import sqlite3
import threading
from typing import Dict, Optional


class MemoryBackend:
    """Non-persistent, single-process store."""

    def __init__(self):
        self._d: Dict[str, dict] = {}

    def get(self, key: str) -> Optional[dict]:
        v = self._d.get(key)
        return dict(v) if v is not None else None

    def put(self, key: str, data: dict) -> None:
        self._d[key] = dict(data)

    def delete(self, key: str) -> None:
        self._d.pop(key, None)

    def clear(self) -> None:
        self._d.clear()


class SqliteBackend:
    """File-backed store. Survives restarts; usable from multiple processes.

    One row per user id, value stored as JSON. A process-level lock guards
    writes; SQLite's own file locking handles cross-process contention (fine
    for human-chat volumes — move to Redis/Postgres for high throughput).
    """

    def __init__(self, path: str, table: str = "usage"):
        # `table` lets several independent stores share one .db file (e.g. quota
        # in `usage`, guest transcripts in `conversations`). Validated because it
        # is interpolated into SQL — keep it to identifier-safe characters.
        if not table.replace("_", "").isalnum():
            raise ValueError(f"invalid table name: {table!r}")
        self._path = path
        self._table = table
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            f"CREATE TABLE IF NOT EXISTS {table} ("
            "user_id TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        self._conn.commit()

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                f"SELECT data FROM {self._table} WHERE user_id = ?", (key,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, data: dict) -> None:
        payload = json.dumps(data)
        with self._lock:
            self._conn.execute(
                f"INSERT INTO {self._table} (user_id, data) VALUES (?, ?) "
                "ON CONFLICT(user_id) DO UPDATE SET data = excluded.data",
                (key, payload),
            )
            self._conn.commit()

    def delete(self, key: str) -> None:
        with self._lock:
            self._conn.execute(
                f"DELETE FROM {self._table} WHERE user_id = ?", (key,)
            )
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute(f"DELETE FROM {self._table}")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
