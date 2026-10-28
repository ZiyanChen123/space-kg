"""SQLite 知识图谱存储。

对外暴露 :class:`SQLiteKGStore`：一个 ``.db`` 文件承载一张图谱，
读写接口与旧 JSON 结构（``knowledge_nodes`` / ``binary_relations`` /
``hyperedges`` / ``metadata`` / ``deduplication_map``）保持同构。

核心保证：
* ``store.load()`` 与原始 JSON 做 ``==`` 比较完全相等（含未知字段）；
* :meth:`SQLiteKGStore.merge_paper` 与 ``pipeline.merge_paper_to_global``
  的合并口径一致，但只触达本次涉及的条目，不再整图重写；
* 名称/类型/关系三元组/超边成员/来源均建有索引，Web 与统计脚本可走 SQL。
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1"
SCHEMA_PATH = Path(__file__).with_name("schema.sql")

#: 顶层三大数组在数据库里的归属。
STANDARD_ITEM_KEYS: Dict[str, str] = {
    "knowledge_nodes": "entity",
    "binary_relations": "binary",
    "hyperedges": "hyperedge",
}

_DEFAULT_TOP_LEVEL = ["knowledge_nodes", "binary_relations", "hyperedges"]


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _loads(value: Optional[str], default: Any = None) -> Any:
    if value is None:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def name_key(value: Any) -> str:
    """名称比较键：与 ``KGInterface`` 完全一致（``lower().strip()``）。"""
    return str(value or "").lower().strip()


def hyper_member_key(entities: Iterable[Any]) -> str:
    """超边成员键：与 ``merge_paper_to_global`` 一致（排序后小写拼接）。"""
    return "|".join(sorted(name_key(n) for n in (entities or [])))


def _float_or_none(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class EntityHit:
    """一次实体检索结果：原始条目 + 计算出的度数。"""

    item: Dict[str, Any]
    degree: int


class SQLiteKGStore:
    """单文件 SQLite 图谱存储。

    线程安全：内部用一把可重入锁串行化所有操作，连接本身
    ``check_same_thread=False``，因此可以被 Web 的多线程请求直接复用。
    """

    def __init__(self, path: str | os.PathLike[str], *, create: bool = True):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connect(create=create)

    # ------------------------------------------------------------------
    # 连接与 schema
    # ------------------------------------------------------------------
    def _connect(self, *, create: bool) -> None:
        if not create and not self.path.exists():
            raise FileNotFoundError(f"知识图谱数据库不存在: {self.path}")
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=30000")
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.DatabaseError:
                # 某些共享文件系统不支持 WAL；退回 rollback journal 即可。
                pass
            self._conn.execute("PRAGMA synchronous=NORMAL")
            if create:
                self._conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
                existing = self._get_meta("schema_version")
                if existing is None:
                    self._set_meta("schema_version", SCHEMA_VERSION)
                    self._set_meta("top_level", _DEFAULT_TOP_LEVEL)
                    self._set_meta("created_at", time.strftime("%Y-%m-%dT%H:%M:%S"))

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "SQLiteKGStore":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteKGStore 已关闭")
        return self._conn

    # ------------------------------------------------------------------
    # meta
    # ------------------------------------------------------------------
    def _get_meta(self, key: str) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _set_meta(self, key: str, value: Any) -> None:
        if not isinstance(value, str):
            value = _dumps(value)
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def _del_meta(self, key: str) -> None:
        self.conn.execute("DELETE FROM meta WHERE key=?", (key,))

    def get_metadata(self) -> Dict[str, Any]:
        with self._lock:
            return _loads(self._get_meta("metadata"), {}) or {}

    def set_metadata(self, metadata: Dict[str, Any]) -> None:
        with self._lock, self.conn:
            self._set_meta("metadata", metadata)

    def update_metadata(self, **updates: Any) -> Dict[str, Any]:
        """浅合并 metadata 后写回，返回合并结果。"""
        metadata = self.get_metadata()
        metadata.update(updates)
        self.set_metadata(metadata)
        return metadata

    def get_deduplication_map(self) -> Dict[str, str]:
        with self._lock:
            return _loads(self._get_meta("deduplication_map"), {}) or {}

    # ------------------------------------------------------------------
    # 全量读写
    # ------------------------------------------------------------------
    def counts(self) -> Dict[str, int]:
        with self._lock:
            return {
                "knowledge_nodes": self.conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0],
                "binary_relations": self.conn.execute("SELECT COUNT(*) FROM relations").fetchone()[
                    0
                ],
                "hyperedges": self.conn.execute("SELECT COUNT(*) FROM hyperedges").fetchone()[0],
            }

    def is_empty(self) -> bool:
        return all(v == 0 for v in self.counts().values())

    def replace_all(self, data: Dict[str, Any]) -> None:
        """用完整 KG dict 覆盖数据库（用于全局去重后的整图落库）。"""
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM sources")
            self.conn.execute("DELETE FROM hyperedge_members")
            self.conn.execute("DELETE FROM entities")
            self.conn.execute("DELETE FROM relations")
            self.conn.execute("DELETE FROM hyperedges")
            self.conn.execute("DELETE FROM dedup_map")
            self.conn.execute("DELETE FROM extra")

            order: List[str] = []
            for key, value in data.items():
                if key in STANDARD_ITEM_KEYS and isinstance(value, list):
                    order.append(key)
                    for item in value:
                        if isinstance(item, dict):
                            self._insert_standard(key, item)
                elif key == "metadata":
                    order.append(key)
                    self._set_meta("metadata", value)
                elif key == "deduplication_map":
                    order.append(key)
                    self._set_meta("deduplication_map", value)
                    items = value if isinstance(value, dict) else {}
                    self.conn.executemany(
                        "INSERT OR REPLACE INTO dedup_map(src, dst) VALUES(?, ?)",
                        [(str(k), str(v)) for k, v in items.items()],
                    )
                else:
                    # 未知顶层字段原样保留，保证往返不丢信息。
                    order.append(key)
                    self.conn.execute(
                        "INSERT OR REPLACE INTO extra(key, payload) VALUES(?, ?)",
                        (key, _dumps(value)),
                    )

            if "metadata" not in data:
                self._del_meta("metadata")
            if "deduplication_map" not in data:
                self._del_meta("deduplication_map")
            self._set_meta("top_level", order)
            self._set_meta("updated_at", time.strftime("%Y-%m-%dT%H:%M:%S"))

    def load(self) -> Dict[str, Any]:
        """还原成与 JSON 文件同构的 dict（字段级无损）。"""
        with self._lock:
            order = _loads(self._get_meta("top_level"), None)
            if not isinstance(order, list):
                order = list(_DEFAULT_TOP_LEVEL)
            out: Dict[str, Any] = {}
            for key in order:
                if key == "knowledge_nodes":
                    out[key] = [r[0] for r in self._select_payloads("entities")]
                elif key == "binary_relations":
                    out[key] = [r[0] for r in self._select_payloads("relations")]
                elif key == "hyperedges":
                    out[key] = [r[0] for r in self._select_payloads("hyperedges")]
                elif key == "metadata":
                    if self._get_meta("metadata") is not None:
                        out[key] = _loads(self._get_meta("metadata"), {})
                elif key == "deduplication_map":
                    if self._get_meta("deduplication_map") is not None:
                        out[key] = _loads(self._get_meta("deduplication_map"), {})
                else:
                    row = self.conn.execute(
                        "SELECT payload FROM extra WHERE key=?", (key,)
                    ).fetchone()
                    if row:
                        out[key] = _loads(row[0], None)
            return out

    def _select_payloads(self, table: str) -> Iterator[Tuple[Any]]:
        for row in self.conn.execute(f"SELECT payload FROM {table} ORDER BY seq"):
            yield (_loads(row[0], {}),)

    def to_json(self, path: str | os.PathLike[str], *, indent: int = 2) -> Path:
        """导出为 JSON（原子写入）。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self.load(), ensure_ascii=False, indent=indent),
            encoding="utf-8",
        )
        os.replace(tmp, target)
        return target

    @classmethod
    def from_json(
        cls, json_path: str | os.PathLike[str], db_path: str | os.PathLike[str] | None = None
    ) -> "SQLiteKGStore":
        """把 JSON 图谱导入为新数据库（默认同名 ``.db``）。"""
        src = Path(json_path)
        data = json.loads(src.read_text(encoding="utf-8"))
        target = Path(db_path) if db_path else src.with_suffix(".db")
        if target.exists():
            raise FileExistsError(f"目标数据库已存在: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".building")
        if tmp.exists():
            tmp.unlink()
        store = cls(tmp)
        try:
            store.replace_all(data)
        finally:
            store.close()
        os.replace(tmp, target)
        return cls(target, create=False)

    # ------------------------------------------------------------------
    # 单条写入
    # ------------------------------------------------------------------
    def _insert_standard(self, top_key: str, item: Dict[str, Any]) -> int:
        if top_key == "knowledge_nodes":
            return self._insert_entity(item)
        if top_key == "binary_relations":
            return self._insert_relation(item)
        return self._insert_hyperedge(item)

    def _insert_entity(self, item: Dict[str, Any]) -> int:
        name = str(item.get("name") or "")
        description = str(item.get("description") or "")
        cur = self.conn.execute(
            "INSERT INTO entities(id, name, name_key, type, normalized_name, search_text, payload) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            (
                item.get("id") or "",
                name,
                name_key(name),
                str(item.get("type") or ""),
                str(item.get("normalized_name") or ""),
                f"{name} {description}".lower(),
                _dumps(item),
            ),
        )
        seq = int(cur.lastrowid)
        self._write_sources("entity", seq, item.get("id"), item)
        return seq

    def _insert_relation(self, item: Dict[str, Any]) -> int:
        head = str(item.get("head") or "")
        relation = str(item.get("relation") or "")
        tail = str(item.get("tail") or "")
        cur = self.conn.execute(
            "INSERT INTO relations(id, head, head_key, relation, relation_key, tail, tail_key, "
            "head_type, tail_type, confidence, payload) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                item.get("id") or "",
                head,
                name_key(head),
                relation,
                name_key(relation),
                tail,
                name_key(tail),
                str(item.get("head_type") or ""),
                str(item.get("tail_type") or ""),
                _float_or_none(item.get("confidence")),
                _dumps(item),
            ),
        )
        seq = int(cur.lastrowid)
        self._write_sources("binary", seq, item.get("id"), item)
        return seq

    def _insert_hyperedge(self, item: Dict[str, Any]) -> int:
        entities = item.get("entities") or []
        cur = self.conn.execute(
            "INSERT INTO hyperedges(id, member_key, description, confidence, payload) "
            "VALUES(?, ?, ?, ?, ?)",
            (
                item.get("id") or "",
                hyper_member_key(entities),
                str(item.get("description") or ""),
                _float_or_none(item.get("confidence")),
                _dumps(item),
            ),
        )
        seq = int(cur.lastrowid)
        for position, member in enumerate(entities):
            self.conn.execute(
                "INSERT OR IGNORE INTO hyperedge_members"
                "(hyperedge_seq, entity_name, entity_key, position) VALUES(?, ?, ?, ?)",
                (seq, str(member or ""), name_key(member), position),
            )
        self._write_sources("hyperedge", seq, item.get("id"), item)
        return seq

    # ------------------------------------------------------------------
    # 来源
    # ------------------------------------------------------------------
    @staticmethod
    def _source_entries(item: Any) -> List[Dict[str, Any]]:
        from agent.data_types import get_source_entries

        return get_source_entries(item)

    def _write_sources(self, kind: str, seq: int, owner_id: Any, item: Any) -> None:
        self.conn.execute("DELETE FROM sources WHERE owner_kind=? AND owner_seq=?", (kind, seq))
        rows = []
        for entry in self._source_entries(item):
            file = str(entry.get("file") or "")
            for chunk_id in entry.get("chunk_ids") or []:
                rows.append((kind, seq, owner_id, file, int(chunk_id)))
        if rows:
            self.conn.executemany(
                "INSERT OR IGNORE INTO sources(owner_kind, owner_seq, owner_id, file, chunk_id) "
                "VALUES(?, ?, ?, ?, ?)",
                rows,
            )

    def all_source_files(self) -> List[str]:
        with self._lock:
            return [
                r[0]
                for r in self.conn.execute(
                    "SELECT DISTINCT file FROM sources WHERE file<>'' ORDER BY file"
                )
            ]

    def has_entity_source(self, source_file: str) -> bool:
        """全局图里是否已有来自该文件的实体（等价于原 processed_files 判断）。"""
        if not source_file:
            return False
        with self._lock:
            row = self.conn.execute(
                "SELECT 1 FROM sources WHERE owner_kind='entity' AND file=? LIMIT 1",
                (source_file,),
            ).fetchone()
            return row is not None

    # ------------------------------------------------------------------
    # 增量合并：与 pipeline.merge_paper_to_global 同口径
    # ------------------------------------------------------------------
    def merge_paper(self, paper_result: Dict[str, Any]) -> Dict[str, int]:
        """把一篇论文的结果并入全局图，只更新涉及的条目。

        返回本批次新增条数；若该 ``source_file`` 已存在，则原样返回 0
        （与 ``merge_paper_to_global`` 的早退语义一致）。
        """
        from agent.data_types import (
            get_source_entries,
            merge_into,
            set_source_entries,
        )

        source_file = paper_result.get("source_file", "")
        for bucket in ("knowledge_nodes", "binary_relations", "hyperedges"):
            for item in paper_result.get(bucket, []) or []:
                if isinstance(item, dict):
                    set_source_entries(item, get_source_entries(item))

        stats = {"entities": 0, "relations": 0, "hyperedges": 0, "skipped": 0}
        with self._lock, self.conn:
            if source_file and self.has_entity_source(source_file):
                stats["skipped"] = 1
                return stats

            for item in paper_result.get("knowledge_nodes", []) or []:
                if not isinstance(item, dict):
                    continue
                eid = item.get("id")
                row = None
                if eid:
                    row = self.conn.execute(
                        "SELECT seq, payload FROM entities WHERE id=? ORDER BY seq LIMIT 1",
                        (eid,),
                    ).fetchone()
                if row:
                    existing = _loads(row["payload"], {})
                    merge_into(existing, item)
                    existing["occurrences"] = existing.get("occurrences", 1) + item.get(
                        "occurrences", 1
                    )
                    self._update_entity_payload(int(row["seq"]), existing)
                else:
                    self._insert_entity(item)
                    stats["entities"] += 1

            for item in paper_result.get("binary_relations", []) or []:
                if not isinstance(item, dict):
                    continue
                h, rel, t = (
                    name_key(item.get("head")),
                    name_key(item.get("relation")),
                    name_key(item.get("tail")),
                )
                row = self.conn.execute(
                    "SELECT seq, payload FROM relations "
                    "WHERE head_key=? AND relation_key=? AND tail_key=? ORDER BY seq LIMIT 1",
                    (h, rel, t),
                ).fetchone()
                if row:
                    existing = _loads(row["payload"], {})
                    merge_into(existing, item)
                    self._update_relation_payload(int(row["seq"]), existing)
                else:
                    self._insert_relation(item)
                    stats["relations"] += 1

            for item in paper_result.get("hyperedges", []) or []:
                if not isinstance(item, dict):
                    continue
                members = hyper_member_key(item.get("entities") or [])
                row = self.conn.execute(
                    "SELECT seq, payload FROM hyperedges "
                    "WHERE member_key=? AND description=? ORDER BY seq LIMIT 1",
                    (members, str(item.get("description") or "")),
                ).fetchone()
                if row:
                    existing = _loads(row["payload"], {})
                    merge_into(existing, item)
                    self._update_hyperedge_payload(int(row["seq"]), existing)
                else:
                    self._insert_hyperedge(item)
                    stats["hyperedges"] += 1

            paper_conflict = (paper_result.get("metadata") or {}).get("conflict_stats") or {}
            metadata = self.get_metadata()
            if paper_conflict:
                aggregate = metadata.setdefault("conflict_stats", {})
                for key, value in paper_conflict.items():
                    if isinstance(value, (int, float)):
                        aggregate[key] = aggregate.get(key, 0) + value
            metadata["papers_merged"] = metadata.get("papers_merged", 0) + 1
            self._set_meta("metadata", metadata)
        return stats

    def _update_entity_payload(self, seq: int, item: Dict[str, Any]) -> None:
        name = str(item.get("name") or "")
        self.conn.execute(
            "UPDATE entities SET id=?, name=?, name_key=?, type=?, normalized_name=?, "
            "search_text=?, payload=? WHERE seq=?",
            (
                item.get("id") or "",
                name,
                name_key(name),
                str(item.get("type") or ""),
                str(item.get("normalized_name") or ""),
                f"{name} {item.get('description') or ''}".lower(),
                _dumps(item),
                seq,
            ),
        )
        self._write_sources("entity", seq, item.get("id"), item)

    def _update_relation_payload(self, seq: int, item: Dict[str, Any]) -> None:
        head = str(item.get("head") or "")
        tail = str(item.get("tail") or "")
        relation = str(item.get("relation") or "")
        self.conn.execute(
            "UPDATE relations SET id=?, head=?, head_key=?, relation=?, relation_key=?, "
            "tail=?, tail_key=?, head_type=?, tail_type=?, confidence=?, payload=? WHERE seq=?",
            (
                item.get("id") or "",
                head,
                name_key(head),
                relation,
                name_key(relation),
                tail,
                name_key(tail),
                str(item.get("head_type") or ""),
                str(item.get("tail_type") or ""),
                _float_or_none(item.get("confidence")),
                _dumps(item),
                seq,
            ),
        )
        self._write_sources("binary", seq, item.get("id"), item)

    def _update_hyperedge_payload(self, seq: int, item: Dict[str, Any]) -> None:
        entities = item.get("entities") or []
        self.conn.execute(
            "UPDATE hyperedges SET id=?, member_key=?, description=?, confidence=?, "
            "payload=? WHERE seq=?",
            (
                item.get("id") or "",
                hyper_member_key(entities),
                str(item.get("description") or ""),
                _float_or_none(item.get("confidence")),
                _dumps(item),
                seq,
            ),
        )
        self.conn.execute("DELETE FROM hyperedge_members WHERE hyperedge_seq=?", (seq,))
        for position, member in enumerate(entities):
            self.conn.execute(
                "INSERT OR IGNORE INTO hyperedge_members"
                "(hyperedge_seq, entity_name, entity_key, position) VALUES(?, ?, ?, ?)",
                (seq, str(member or ""), name_key(member), position),
            )
        self._write_sources("hyperedge", seq, item.get("id"), item)

    # ------------------------------------------------------------------
    # 索引查询
    # ------------------------------------------------------------------
    _BINARY_DEGREE_SQL = (
        "(SELECT COUNT(*) FROM relations r WHERE r.head_key=e.name_key)"
        " + (SELECT COUNT(*) FROM relations r WHERE r.tail_key=e.name_key)"
    )
    _DEGREE_SQL = (
        _BINARY_DEGREE_SQL
        + " + (SELECT COUNT(*) FROM hyperedge_members m WHERE m.entity_key=e.name_key)"
    )

    def get_entity(self, name: str) -> Optional[Dict[str, Any]]:
        key = name_key(name)
        if not key:
            return None
        with self._lock:
            row = self.conn.execute(
                "SELECT payload FROM entities WHERE name_key=? ORDER BY seq LIMIT 1",
                (key,),
            ).fetchone()
            return _loads(row[0], {}) if row else None

    def get_entity_by_id(self, entity_id: str) -> Optional[Dict[str, Any]]:
        if not entity_id:
            return None
        with self._lock:
            row = self.conn.execute(
                "SELECT payload FROM entities WHERE id=? ORDER BY seq LIMIT 1",
                (entity_id,),
            ).fetchone()
            return _loads(row[0], {}) if row else None

    def locate_entity(self, name_or_id: str) -> Optional[Dict[str, Any]]:
        """实体定位：name → id → original_names，与 ``KGService.locate_item`` 同序。"""
        if not name_or_id:
            return None
        with self._lock:
            row = self.conn.execute(
                "SELECT payload FROM entities WHERE name=? OR id=? ORDER BY seq LIMIT 1",
                (name_or_id, name_or_id),
            ).fetchone()
            if row:
                return _loads(row[0], {})
            try:
                row = self.conn.execute(
                    "SELECT payload FROM entities WHERE EXISTS ("
                    "  SELECT 1 FROM json_each(json_extract(payload, '$.original_names')) "
                    "  WHERE value=?"
                    ") ORDER BY seq LIMIT 1",
                    (name_or_id,),
                ).fetchone()
            except sqlite3.OperationalError:
                for payload in self.iter_items("entity"):
                    if name_or_id in (payload.get("original_names") or []):
                        return payload
                row = None
            return _loads(row[0], {}) if row else None

    def locate_relation(self, head: str, relation: str, tail: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self.conn.execute(
                "SELECT payload FROM relations WHERE head=? AND relation=? AND tail=? "
                "ORDER BY seq LIMIT 1",
                (head, relation, tail),
            ).fetchone()
            return _loads(row[0], {}) if row else None

    def locate_hyperedge(
        self, members: Sequence[str], description: str = ""
    ) -> Optional[Dict[str, Any]]:
        key = hyper_member_key(members)
        want = (description or "")[:400]
        with self._lock:
            rows = self.conn.execute(
                "SELECT payload FROM hyperedges WHERE member_key=? ORDER BY seq", (key,)
            ).fetchall()
            for row in rows:
                payload = _loads(row[0], {})
                if not want or str(payload.get("description") or "")[:400] == want:
                    return payload
            return None

    def search_entities(
        self,
        query: str = "",
        etype: str = "",
        limit: int = 50,
        offset: int = 0,
        sort: str = "degree",
    ) -> Tuple[List[EntityHit], int]:
        """带分页的实体检索；返回 ``(hits, total)``。"""
        where: List[str] = []
        params: List[Any] = []
        q = (query or "").strip().lower()
        if q:
            where.append("e.search_text LIKE ?")
            params.append(f"%{q}%")
        if etype:
            where.append("UPPER(e.type)=UPPER(?)")
            params.append(etype)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        sort_key = (sort or "degree").lower()

        expr = {
            "name": "e.name_key ASC",
            "confidence": (
                "COALESCE(CAST(json_extract(e.payload, '$.quality.confidence') AS REAL),"
                " CAST(json_extract(e.payload, '$.confidence') AS REAL), 0) DESC"
            ),
            "relevance": (
                "COALESCE(CAST(json_extract(e.payload, '$.quality.relevance') AS REAL),"
                " CAST(json_extract(e.payload, '$.relevance') AS REAL), 0) DESC"
            ),
            "degree": f"{self._DEGREE_SQL} DESC",
        }.get(sort_key, f"{self._DEGREE_SQL} DESC")
        order = f"ORDER BY {expr}, e.seq ASC"

        with self._lock:
            total = self.conn.execute(
                f"SELECT COUNT(*) FROM entities e{clause}", params
            ).fetchone()[0]
            try:
                rows = self.conn.execute(
                    f"SELECT e.payload, {self._DEGREE_SQL} AS degree FROM entities e"
                    f"{clause} {order} LIMIT ? OFFSET ?",
                    [*params, int(limit), int(offset)],
                ).fetchall()
            except sqlite3.OperationalError:
                # 极老的 SQLite 没有 JSON1：退回内存排序，行为保持一致。
                rows = self.conn.execute(
                    f"SELECT e.payload, {self._DEGREE_SQL} AS degree FROM entities e{clause}",
                    params,
                ).fetchall()
                items = [(_loads(r["payload"], {}), int(r["degree"])) for r in rows]
                if sort_key == "name":
                    items.sort(key=lambda x: name_key(x[0].get("name")))
                elif sort_key in ("confidence", "relevance"):

                    def _score(item: dict) -> float:
                        quality = item.get("quality") or {}
                        return float(quality.get(sort_key) or item.get(sort_key) or 0.0)

                    items.sort(key=_score, reverse=True)
                else:
                    items.sort(key=lambda x: x[1], reverse=True)
                rows = [
                    {"payload": _dumps(item), "degree": deg}
                    for item, deg in items[offset : offset + limit]
                ]
        hits = [EntityHit(item=_loads(r["payload"], {}), degree=int(r["degree"])) for r in rows]
        return hits, int(total)

    def degree_of(self, name: str, *, include_hyperedges: bool = True) -> int:
        key = name_key(name)
        sql = (
            "SELECT (SELECT COUNT(*) FROM relations WHERE head_key=?)"
            " + (SELECT COUNT(*) FROM relations WHERE tail_key=?)"
        )
        params: List[Any] = [key, key]
        if include_hyperedges:
            sql += " + (SELECT COUNT(*) FROM hyperedge_members WHERE entity_key=?)"
            params.append(key)
        with self._lock:
            row = self.conn.execute(sql, params).fetchone()
        return int(row[0] or 0)

    def binary_degree_of(self, name: str) -> int:
        """仅二元关系度数（不含超边成员），与 Web 子图节点的口径一致。"""
        return self.degree_of(name, include_hyperedges=False)

    def degrees(self, names: Iterable[str]) -> Dict[str, int]:
        keys = sorted({name_key(n) for n in names if name_key(n)})
        if not keys:
            return {}
        sql = (
            "SELECT k, "
            "(SELECT COUNT(*) FROM relations r WHERE r.head_key=k)"
            " + (SELECT COUNT(*) FROM relations r WHERE r.tail_key=k)"
            " + (SELECT COUNT(*) FROM hyperedge_members m WHERE m.entity_key=k) AS degree "
            "FROM (SELECT value AS k FROM json_each(?))"
        )
        with self._lock:
            try:
                rows = self.conn.execute(sql, (_dumps(keys),)).fetchall()
            except sqlite3.OperationalError:
                return {k: self.degree_of(k) for k in keys}
        return {str(r["k"]): int(r["degree"] or 0) for r in rows}

    def relations_from(self, name: str) -> List[Dict[str, Any]]:
        return self._relations_where("head_key", name_key(name))

    def relations_to(self, name: str) -> List[Dict[str, Any]]:
        return self._relations_where("tail_key", name_key(name))

    def _relations_where(self, column: str, key: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                f"SELECT payload FROM relations WHERE {column}=? ORDER BY seq", (key,)
            ).fetchall()
        return [_loads(r[0], {}) for r in rows]

    def relations_among(self, names: Iterable[str]) -> List[Dict[str, Any]]:
        keys = sorted({name_key(n) for n in names if name_key(n)})
        if not keys:
            return []
        marks = ",".join("?" for _ in keys)
        with self._lock:
            rows = self.conn.execute(
                f"SELECT payload FROM relations WHERE head_key IN ({marks}) "
                f"AND tail_key IN ({marks}) ORDER BY seq",
                [*keys, *keys],
            ).fetchall()
        return [_loads(r[0], {}) for r in rows]

    def hyperedges_with(self, name: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        key = name_key(name)
        sql = (
            "SELECT h.payload FROM hyperedges h "
            "JOIN hyperedge_members m ON m.hyperedge_seq=h.seq "
            "WHERE m.entity_key=? ORDER BY h.seq"
        )
        params: List[Any] = [key]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [_loads(r[0], {}) for r in rows]

    def hyperedges_with_members(
        self, names: Iterable[str], min_members: int = 2
    ) -> List[Dict[str, Any]]:
        keys = sorted({name_key(n) for n in names if name_key(n)})
        if not keys:
            return []
        marks = ",".join("?" for _ in keys)
        with self._lock:
            rows = self.conn.execute(
                f"SELECT h.payload FROM hyperedges h "
                f"JOIN hyperedge_members m ON m.hyperedge_seq=h.seq "
                f"WHERE m.entity_key IN ({marks}) "
                f"GROUP BY h.seq HAVING COUNT(*)>=? ORDER BY h.seq",
                [*keys, int(min_members)],
            ).fetchall()
        return [_loads(r[0], {}) for r in rows]

    def top_entities(self, limit: int = 200, *, include_hyperedges: bool = True) -> List[EntityHit]:
        expr = self._DEGREE_SQL if include_hyperedges else self._BINARY_DEGREE_SQL
        with self._lock:
            # name/type 的次级排序对齐旧 Web 路径的 ``sort(reverse=True)``，
            # 否则同度数实体在截断边界上会选出不同的一批。
            rows = self.conn.execute(
                f"SELECT e.payload, {expr} AS degree FROM entities e "
                f"ORDER BY degree DESC, e.name DESC, e.type DESC, e.seq ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [EntityHit(_loads(r["payload"], {}), int(r["degree"])) for r in rows]

    def iter_items(self, item_type: str) -> Iterator[Dict[str, Any]]:
        table = {"entity": "entities", "binary": "relations", "hyperedge": "hyperedges"}.get(
            item_type
        )
        if table is None:
            return iter(())
        with self._lock:
            rows = self.conn.execute(f"SELECT payload FROM {table} ORDER BY seq").fetchall()
        return iter([_loads(r[0], {}) for r in rows])

    # ------------------------------------------------------------------
    # 校验与维护
    # ------------------------------------------------------------------
    def verify_against(self, data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """逐桶比较数据库与 JSON dict；返回 ``(是否相等, 差异说明)``。"""
        loaded = self.load()
        problems: List[str] = []
        if set(loaded) != set(data):
            problems.append(f"顶层键不同: db={sorted(loaded)} json={sorted(data)}")
        for key in sorted(set(loaded) | set(data)):
            a, b = loaded.get(key), data.get(key)
            if a != b:
                if isinstance(a, list) and isinstance(b, list):
                    problems.append(f"{key}: 长度 db={len(a)} json={len(b)}")
                else:
                    problems.append(f"{key}: 内容不同")
        return not problems, problems

    def integrity_check(self) -> str:
        with self._lock:
            return self.conn.execute("PRAGMA integrity_check").fetchone()[0]

    def vacuum(self) -> None:
        with self._lock:
            self.conn.execute("VACUUM")

    def stats(self) -> Dict[str, Any]:
        counts = self.counts()
        with self._lock:
            sources = self.conn.execute(
                "SELECT COUNT(DISTINCT file) FROM sources WHERE file<>''"
            ).fetchone()[0]
            size = self.path.stat().st_size if self.path.exists() else 0
        metadata = self.get_metadata()
        return {
            **counts,
            "source_files": int(sources),
            "size_bytes": int(size),
            "metadata_papers_merged": metadata.get("papers_merged"),
            "path": str(self.path),
        }


__all__ = [
    "SQLiteKGStore",
    "EntityHit",
    "name_key",
    "hyper_member_key",
    "SCHEMA_VERSION",
    "STANDARD_ITEM_KEYS",
]
