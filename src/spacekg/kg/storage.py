"""raw 逐篇存储、resolved SQLite 存储与项目路径/LLM 工厂。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from dotenv import load_dotenv

from .records import PaperRecord

ENV_PATH = ROOT / "config" / ".env"

load_dotenv(ENV_PATH, override=False)

def get_config():
    from spacekg.agents.config import get_config as legacy_get_config

    return legacy_get_config()

def get_llm_factory():
    from spacekg.agents.llm_factory import LLMFactory

    return LLMFactory()

def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p

def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)

def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

class RawStore:
    """One JSON file per paper; no global graph is written during build."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, stem: str) -> Path:
        return self.root / f"{stem}.json"

    def exists(self, stem: str) -> bool:
        return self.path_for(stem).is_file()

    def load(self, stem: str) -> PaperRecord:
        return PaperRecord.load(self.path_for(stem))

    def save(self, stem: str, record: PaperRecord) -> Path:
        path = self.path_for(stem)
        record.save(path)
        return path

    def iter_records(self) -> Iterable[PaperRecord]:
        for path in sorted(self.root.glob("*.json")):
            if path.name in {"build_summary.json", "manifest.json"}:
                continue
            if path.name.endswith(".error.json"):
                continue
            yield PaperRecord.load(path)

    def summary_path(self) -> Path:
        return self.root / "build_summary.json"

    def write_summary(self, summary: Dict[str, Any]) -> None:
        path = self.summary_path()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

class ResolvedStore:
    """New resolved schema; independent of the legacy kgstore."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS entities (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        name_key TEXT NOT NULL,
        type TEXT,
        normalized_name TEXT,
        normalized_id TEXT,
        description TEXT,
        evidence TEXT,
        quality TEXT,
        properties TEXT,
        source_files TEXT,
        original_names TEXT
    );
    CREATE TABLE IF NOT EXISTS relations (
        id TEXT PRIMARY KEY,
        head TEXT NOT NULL,
        head_key TEXT NOT NULL,
        relation TEXT NOT NULL,
        relation_key TEXT NOT NULL,
        tail TEXT NOT NULL,
        tail_key TEXT NOT NULL,
        head_type TEXT,
        tail_type TEXT,
        confidence REAL,
        clarity REAL,
        evidence TEXT,
        quality TEXT,
        properties TEXT,
        source_files TEXT
    );
    CREATE TABLE IF NOT EXISTS hyperedges (
        id TEXT PRIMARY KEY,
        description TEXT,
        evidence TEXT,
        quality TEXT,
        properties TEXT,
        source_files TEXT,
        entity_count INTEGER,
        confidence REAL,
        clarity REAL
    );
    CREATE TABLE IF NOT EXISTS hyperedge_members (
        hyperedge_id TEXT NOT NULL,
        entity_name TEXT NOT NULL,
        position INTEGER NOT NULL,
        PRIMARY KEY (hyperedge_id, entity_name)
    );
    CREATE TABLE IF NOT EXISTS resolution_map (
        old_id TEXT NOT NULL,
        new_id TEXT NOT NULL,
        reason TEXT,
        score REAL
    );
    CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name_key, type);
    CREATE INDEX IF NOT EXISTS idx_relations_head_tail ON relations(head_key, relation_key, tail_key);
    CREATE INDEX IF NOT EXISTS idx_members_entity ON hyperedge_members(entity_name);
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(self.SCHEMA)
        self._ensure_hyperedge_quality_columns()

    def _ensure_hyperedge_quality_columns(self) -> None:
        """旧库补列：CREATE TABLE IF NOT EXISTS 不会修改已存在的表。"""
        cols = {row[1] for row in self.conn.execute("pragma table_info(hyperedges)")}
        for name in ("confidence", "clarity"):
            if name not in cols:
                self.conn.execute(f"ALTER TABLE hyperedges ADD COLUMN {name} REAL")
        self.conn.commit()

    @staticmethod
    def _entity_row(e: Dict[str, Any]) -> tuple:
        return (
            e.get("id"),
            e.get("name", ""),
            (e.get("name") or "").strip().lower(),
            e.get("type", "Other"),
            e.get("normalized_name") or e.get("name", ""),
            e.get("normalized_id") or "N/A",
            e.get("description", ""),
            e.get("evidence_sentence", ""),
            _dump(e.get("quality") or {}),
            _dump(e.get("properties") or {}),
            _dump(e.get("source_files") or []),
            _dump(e.get("original_names") or []),
        )

    @staticmethod
    def _relation_row(r: Dict[str, Any]) -> tuple:
        return (
            r.get("id"),
            r.get("head", ""),
            (r.get("head") or "").strip().lower(),
            r.get("relation", ""),
            (r.get("relation") or "").strip().lower(),
            r.get("tail", ""),
            (r.get("tail") or "").strip().lower(),
            r.get("head_type", ""),
            r.get("tail_type", ""),
            float(r.get("confidence", 0.0) or 0.0),
            float(r.get("clarity", 0.0) or 0.0),
            r.get("evidence_sentence", ""),
            _dump(r.get("quality") or {}),
            _dump(r.get("properties") or {}),
            _dump(r.get("source_files") or []),
        )

    def write(
        self,
        entities: List[Dict[str, Any]],
        relations: List[Dict[str, Any]],
        hyperedges: List[Dict[str, Any]],
        resolution_map: Dict[str, str] | None = None,
        meta: Dict[str, Any] | None = None,
        merge_reasons: Dict[str, Dict[str, Any]] | None = None,
    ) -> None:
        merge_reasons = merge_reasons or {}
        with self.conn:
            self.conn.execute("DELETE FROM entities")
            self.conn.execute("DELETE FROM relations")
            self.conn.execute("DELETE FROM hyperedges")
            self.conn.execute("DELETE FROM hyperedge_members")
            self.conn.execute("DELETE FROM resolution_map")
            self.conn.execute("DELETE FROM meta")

            self.conn.executemany(
                "INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [self._entity_row(e) for e in entities],
            )
            self.conn.executemany(
                "INSERT OR REPLACE INTO relations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [self._relation_row(r) for r in relations],
            )
            h_rows = []
            m_rows = []
            for h in hyperedges:
                members: List[str] = []
                seen = set()
                for x in h.get("entities") or []:
                    name = str(x).strip()
                    if name and name not in seen:
                        seen.add(name)
                        members.append(name)
                h_rows.append(
                    (
                        h.get("id"),
                        h.get("description", ""),
                        h.get("evidence_sentence", ""),
                        _dump(h.get("quality") or {}),
                        _dump(h.get("properties") or {}),
                        _dump(h.get("source_files") or []),
                        len(members),
                        _opt_float(h.get("confidence")),
                        _opt_float(h.get("clarity")),
                    )
                )
                for pos, name in enumerate(members):
                    m_rows.append((h.get("id"), name, pos))
            self.conn.executemany(
                "INSERT OR REPLACE INTO hyperedges "
                "(id, description, evidence, quality, properties, source_files, "
                "entity_count, confidence, clarity) VALUES (?,?,?,?,?,?,?,?,?)",
                h_rows,
            )
            self.conn.executemany(
                "INSERT INTO hyperedge_members VALUES (?,?,?)", m_rows
            )
            for old, new in (resolution_map or {}).items():
                info = merge_reasons.get(old, {})
                self.conn.execute(
                    "INSERT INTO resolution_map VALUES (?,?,?,?)",
                    (old, new, info.get("reason", ""), float(info.get("score", 0.0) or 0.0)),
                )
            meta = dict(meta or {})
            meta.setdefault("schema_version", "kgnext.resolved/2")
            meta.setdefault("built_at", datetime.now().isoformat(timespec="seconds"))
            meta["entity_count"] = len(entities)
            meta["relation_count"] = len(relations)
            meta["hyperedge_count"] = len(hyperedges)
            self.conn.executemany(
                "INSERT INTO meta VALUES (?,?)",
                [(k, json.dumps(v, ensure_ascii=False)) for k, v in meta.items()],
            )

    def counts(self) -> Dict[str, int]:
        return {
            "entities": self.conn.execute("select count(*) from entities").fetchone()[0],
            "relations": self.conn.execute("select count(*) from relations").fetchone()[0],
            "hyperedges": self.conn.execute("select count(*) from hyperedges").fetchone()[0],
            "members": self.conn.execute("select count(*) from hyperedge_members").fetchone()[0],
        }

    def meta(self) -> Dict[str, Any]:
        out = {}
        for row in self.conn.execute("select key,value from meta"):
            try:
                out[row["key"]] = json.loads(row["value"])
            except Exception:
                out[row["key"]] = row["value"]
        return out

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

def _loads(value: Any) -> Any:
    if value is None or value == "":
        return []
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return [value]
    return []

def _entity_aliases(name: str, normalized: str, original: Any) -> List[str]:
    seen = {str(name or "").strip().lower()}
    out: List[str] = []
    for value in [normalized] + list(_loads(original)):
        alias = str(value or "").strip()
        key = alias.lower()
        if not alias or key in seen:
            continue
        seen.add(key)
        out.append(alias)
    return out

def load_resolved_kg(
    path: str | Path,
    include_hyperedges: bool = True,
    *,
    include_merged: bool = True,
    include_rejected: bool = False,
    include_raw: bool = False,
    active_only: bool = False,
    embed_observations: bool = True,
) -> Dict[str, Any]:
    """读取 resolved 图；bundle 优先，旧 SQLite v2 自动回退。

    bundle 返回 legacy keys（knowledge_nodes / binary_relations / hyperedges）以及
    entity_units / relation_units / hyperedge_units 完整单元。v2 只返回 legacy keys。
    """
    from .resolved_store import NotResolvedGraph, find_bundle, load_resolved_bundle

    bundle = find_bundle(path)
    if bundle is not None:
        return load_resolved_bundle(
            bundle,
            include_hyperedges=include_hyperedges,
            include_merged=include_merged,
            include_rejected=include_rejected,
            include_raw=include_raw,
            active_only=active_only,
            embed_observations=embed_observations,
        )
    try:
        return load_resolved_bundle(
            path,
            include_hyperedges=include_hyperedges,
            include_merged=include_merged,
            include_rejected=include_rejected,
            include_raw=include_raw,
            active_only=active_only,
            embed_observations=embed_observations,
        )
    except NotResolvedGraph:
        pass
    return _load_resolved_v2(path, include_hyperedges=include_hyperedges)

def _load_resolved_v2(
    path: str | Path, include_hyperedges: bool = True
) -> Dict[str, Any]:
    """旧 v2 resolved SQLite 读取（保留给历史库/单元测试）。"""
    db_path = Path(path)
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        nodes = []
        for r in con.execute(
            "select id, name, type, description, evidence, source_files, "
            "normalized_name, normalized_id, original_names from entities"
        ):
            nodes.append({
                "id": r["id"],
                "name": r["name"],
                "type": r["type"] or "Unknown",
                "description": r["description"] or "",
                "evidence": r["evidence"] or "",
                "normalized_name": r["normalized_name"] or "",
                "normalized_id": r["normalized_id"] or "",
                "aliases": _entity_aliases(
                    r["name"], r["normalized_name"], r["original_names"]
                ),
                "source_files": _loads(r["source_files"]),
            })

        rels = []
        for r in con.execute(
            "select id, head, relation, tail, head_type, tail_type, evidence, "
            "confidence, clarity, source_files from relations"
        ):
            rels.append({
                "id": r["id"],
                "head": r["head"],
                "relation": r["relation"],
                "tail": r["tail"],
                "head_type": r["head_type"] or "",
                "tail_type": r["tail_type"] or "",
                "evidence": r["evidence"] or "",
                "confidence": r["confidence"],
                "clarity": r["clarity"],
                "source_files": _loads(r["source_files"]),
            })

        members: Dict[str, List[Tuple[int, str]]] = {}
        for r in con.execute(
            "select hyperedge_id, entity_name, position from hyperedge_members"
        ):
            members.setdefault(r["hyperedge_id"], []).append(
                (r["position"] if r["position"] is not None else 0, r["entity_name"])
            )

        hypers = []
        if include_hyperedges:
            hcols = {
                row[1] for row in con.execute("pragma table_info(hyperedges)")
            }
            has_quality = {"confidence", "clarity"} <= hcols
            select = (
                "select id, description, evidence, source_files, confidence, clarity "
                "from hyperedges"
                if has_quality
                else "select id, description, evidence, source_files from hyperedges"
            )
            for r in con.execute(select):
                hypers.append({
                    "id": r["id"],
                    "entities": [n for _, n in sorted(members.get(r["id"], []))],
                    "description": r["description"] or "",
                    "evidence": r["evidence"] or "",
                    "confidence": r["confidence"] if has_quality else None,
                    "clarity": r["clarity"] if has_quality else None,
                    "source_files": _loads(r["source_files"]),
                })
    finally:
        con.close()

    return {
        "knowledge_nodes": nodes,
        "binary_relations": rels,
        "hyperedges": hypers,
    }

def write_json(path: str | Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
