"""SQLite 浮点向量存储：按 key 读写 float32 向量，供去重与检索复用缓存。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

import sqlite3

class SqliteVectorStore:
    def __init__(self, path: str | Path, *, check_same_thread: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=check_same_thread)
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS vectors ("
            "key TEXT PRIMARY KEY, dim INTEGER NOT NULL, vector BLOB NOT NULL)"
        )
        self.conn.commit()
        self._pending = 0

    @staticmethod
    def _encode(vector: Sequence[float]) -> Tuple[int, bytes]:
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        if not arr.size:
            raise ValueError("vector store received an empty vector")
        return int(arr.size), arr.tobytes()

    @staticmethod
    def _decode(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)

    def get(self, key: str) -> np.ndarray | None:
        row = self.conn.execute(
            "SELECT vector FROM vectors WHERE key = ?", (key,)
        ).fetchone()
        return self._decode(row[0]) if row else None

    def put(self, key: str, vector: Sequence[float]) -> None:
        dim, blob = self._encode(vector)
        self.conn.execute(
            "INSERT OR REPLACE INTO vectors (key, dim, vector) VALUES (?,?,?)",
            (key, dim, blob),
        )
        self._pending += 1
        if self._pending >= 500:
            self.flush()

    def flush(self) -> None:
        self.conn.commit()
        self._pending = 0

    def count(self) -> int:
        return int(self.conn.execute("SELECT count(*) FROM vectors").fetchone()[0])

    def close(self) -> None:
        self.flush()
        self.conn.close()

    def __enter__(self) -> "SqliteVectorStore":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
