"""resolved-graph 存储：JSONL document form 为 canonical，SQLite 为派生索引，写入按原子替换。"""

from __future__ import annotations

import json
import shutil
import sqlite3
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import contracts as C

DEFAULT_DB_SUFFIXES = {".db", ".sqlite", ".sqlite3"}

LEGACY_SCHEMA = """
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
    original_names TEXT,
    summary TEXT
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

RESOLVED_SCHEMA = """
CREATE TABLE IF NOT EXISTS units (
    kind TEXT NOT NULL,
    id TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,
    merged_into TEXT,
    superseded_by TEXT,
    name_key TEXT,
    type TEXT,
    head_id TEXT,
    tail_id TEXT,
    payload TEXT NOT NULL,
    sort_key TEXT,
    PRIMARY KEY (kind, id)
);
CREATE TABLE IF NOT EXISTS observations (
    observation_id TEXT PRIMARY KEY,
    unit_kind TEXT NOT NULL,
    unit_id TEXT NOT NULL,
    raw_id TEXT NOT NULL,
    raw_kind TEXT NOT NULL,
    paper_id TEXT,
    file TEXT,
    chunk_id INTEGER,
    sort_key TEXT,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS unit_members (
    unit_kind TEXT NOT NULL,
    unit_id TEXT NOT NULL,
    raw_id TEXT NOT NULL,
    merge_id TEXT,
    reason TEXT,
    score REAL,
    payload TEXT NOT NULL,
    PRIMARY KEY (unit_kind, unit_id, raw_id)
);
CREATE TABLE IF NOT EXISTS merge_log (
    merge_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    target_id TEXT NOT NULL,
    policy TEXT NOT NULL,
    model TEXT,
    prompt_version TEXT,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conflict_log (
    conflict_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    group_key TEXT NOT NULL,
    decision TEXT,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS merge_candidates (
    candidate_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    left_id TEXT NOT NULL,
    right_id TEXT NOT NULL,
    method TEXT,
    score REAL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS id_map (
    raw_kind TEXT NOT NULL,
    raw_id TEXT NOT NULL,
    canonical_id TEXT,
    status TEXT NOT NULL,
    method TEXT,
    merge_id TEXT,
    conflict_id TEXT,
    reason TEXT,
    PRIMARY KEY (raw_kind, raw_id)
);
CREATE TABLE IF NOT EXISTS raw_units (
    kind TEXT NOT NULL,
    raw_id TEXT NOT NULL,
    paper_id TEXT,
    raw_path TEXT,
    payload TEXT NOT NULL,
    PRIMARY KEY (kind, raw_id)
);
CREATE TABLE IF NOT EXISTS hyperedge_member_ids (
    hyperedge_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    entity_name TEXT NOT NULL,
    position INTEGER NOT NULL,
    role TEXT,
    PRIMARY KEY (hyperedge_id, position)
);
CREATE INDEX IF NOT EXISTS idx_units_kind_status ON units(kind, status);
CREATE INDEX IF NOT EXISTS idx_units_head_tail ON units(head_id, tail_id);
CREATE INDEX IF NOT EXISTS idx_obs_unit ON observations(unit_kind, unit_id);
CREATE INDEX IF NOT EXISTS idx_members_unit ON unit_members(unit_kind, unit_id);
CREATE INDEX IF NOT EXISTS idx_id_map_canonical ON id_map(canonical_id);
"""

def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)

def _load_json(value: Any) -> Any:
    if value is None or value == "":
        return []
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return []

def _opt_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _encode_blob(value: Any) -> bytes:
    """SQLite 派生索引里压缩大 JSON；JSONL canonical 仍是明文。"""
    return zlib.compress(_json(value).encode("utf-8"), 6)

def _decode_blob(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return json.loads(zlib.decompress(bytes(value)).decode("utf-8"))
    return _load_json(value)

def bundle_and_db_paths(out: str | Path) -> Tuple[Path, Path]:
    """返回 (bundle_dir, db_path)。"""
    p = Path(out)
    if p.suffix.lower() in DEFAULT_DB_SUFFIXES:
        return p.parent / f"{p.stem}.resolved", p
    return p, p / "graph.db"

class NotResolvedGraph(ValueError):
    """输入不是 resolved-graph 产物（bundle 或 units 表）。用于和"resolved 产物已损坏"区分。"""

def find_bundle(path: str | Path) -> Optional[Path]:
    """定位 bundle：目录本身，或 ``<db-stem>.resolved/`` 侧车目录。"""
    p = Path(path)
    candidates: List[Path] = []
    if p.is_dir():
        candidates.append(p)
        if (p / "manifest.json").is_file() and p.name.endswith(".resolved"):
            candidates.append(p)
    if p.is_file():
        candidates.append(p.parent / f"{p.stem}.resolved")
    if p.name.endswith(".resolved") and p.is_dir():
        candidates.append(p)
    for candidate in candidates:
        manifest = candidate / "manifest.json"
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"损坏的 bundle manifest（{manifest}）：{exc}") from exc
            if data.get("contract") == C.CONTRACT or str(data.get("schema_version", "")).startswith("kgnext.resolved/2026-11"):
                return candidate
    return None

def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count

def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"损坏的 JSONL（{path} 第 {lineno} 行）：{exc}") from exc
    return rows

class ResolvedBundleStore:
    """写 bundle + SQLite 索引。"""

    def __init__(self, path: str | Path):
        self.out = Path(path)
        self.bundle_dir, self.db_path = bundle_and_db_paths(self.out)
        self._counts: Dict[str, Any] = {}

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def write(
        self,
        *,
        units: Sequence[Dict[str, Any]],
        observations: Sequence[Dict[str, Any]],
        id_map: Sequence[Dict[str, Any]],
        merge_log: Sequence[Dict[str, Any]],
        conflict_log: Sequence[Dict[str, Any]],
        merge_candidates: Sequence[Dict[str, Any]],
        raw_units: Sequence[Dict[str, Any]],
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        meta = dict(meta or {})
        observations = [dict(o) for o in observations]
        obs_by_id = {o["observation_id"]: o for o in observations}
        units = [dict(u) for u in units]

        for unit in units:
            source_files = unit.get("source_files") or []
            unit["source_files"] = C.embed_observations(source_files, observations)

        generated_at = C.now_iso()
        counts_units = Counter((u.get("kind"), u.get("status")) for u in units)
        counts = {
            "entities": sum(1 for u in units if u.get("kind") == "entity"),
            "relations": sum(1 for u in units if u.get("kind") == "relation"),
            "hyperedges": sum(1 for u in units if u.get("kind") == "hyperedge"),
            "active_entities": counts_units.get(("entity", C.STATUS_ACTIVE), 0),
            "active_relations": counts_units.get(("relation", C.STATUS_ACTIVE), 0),
            "active_hyperedges": counts_units.get(("hyperedge", C.STATUS_ACTIVE), 0),
            "rejected_relations": counts_units.get(("relation", C.STATUS_REJECTED), 0),
            "rejected_hyperedges": counts_units.get(("hyperedge", C.STATUS_REJECTED), 0),
            "degenerate_hyperedges": counts_units.get(("hyperedge", C.STATUS_DEGENERATE), 0),
            "pruned_entities": counts_units.get(("entity", C.STATUS_PRUNED), 0),
            "pruned_relations": counts_units.get(("relation", C.STATUS_PRUNED), 0),
            "pruned_hyperedges": counts_units.get(("hyperedge", C.STATUS_PRUNED), 0),
            "archived_entities": counts_units.get(("entity", C.STATUS_ARCHIVED), 0),
            "archived_relations": counts_units.get(("relation", C.STATUS_ARCHIVED), 0),
            "archived_hyperedges": counts_units.get(("hyperedge", C.STATUS_ARCHIVED), 0),
            "observations": len(observations),
            "merged_members": sum(len(u.get("merged_from") or []) for u in units),
            "merge_log": len(merge_log),
            "conflict_log": len(conflict_log),
            "merge_candidates": len(merge_candidates),
            "id_map": len(id_map),
            "raw_units": len(raw_units),
        }

        def build_bundle(root: Path) -> Dict[str, Any]:
            root.mkdir(parents=True, exist_ok=True)
            file_stats: Dict[str, Dict[str, Any]] = {}
            payloads = {
                "entities.jsonl": [u for u in units if u.get("kind") == "entity"],
                "relations.jsonl": [u for u in units if u.get("kind") == "relation"],
                "hyperedges.jsonl": [u for u in units if u.get("kind") == "hyperedge"],
                "merge_log.jsonl": list(merge_log),
                "conflict_log.jsonl": list(conflict_log),
                "merge_candidates.jsonl": list(merge_candidates),
                "id_map.jsonl": list(id_map),
                "raw_units.jsonl": list(raw_units),
            }
            for name, rows in payloads.items():
                path = root / name
                lines = _write_jsonl(path, rows)
                file_stats[name] = {"sha256": _sha256_file(path), "lines": lines}
            manifest = {
                "schema_version": C.SCHEMA_VERSION,
                "contract": C.CONTRACT,
                "generated_at": generated_at,
                "observation_form": "document",
                "counts": counts,
                "quality_weights": C.QUALITY_WEIGHTS,
                "merge_similarity_threshold": C.MERGE_SIMILARITY_THRESHOLD,
                "generator": meta.get("generator") or {},
                "source": meta.get("source") or {},
                "id_policy": {
                    "entity": "sha256(identity_key)[:16]",
                    "relation": "sha256(head_id|relation_key|tail_id|qualifier_key)[:16]",
                    "hyperedge": "sha256(sorted(member_ids)|description_key)[:16]",
                    "version": "sha256(canonical semantic payload)[:16]",
                },
                "meta": meta,
                "files": file_stats,
                "bundle_dir": str(root),
                "db_path": str(self.db_path),
            }
            (root / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return manifest

        self.bundle_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_bundle = self.bundle_dir.with_name(self.bundle_dir.name + ".tmp")
        if tmp_bundle.exists():
            shutil.rmtree(tmp_bundle)
        manifest = build_bundle(tmp_bundle)

        dir_mode = self.out.suffix.lower() not in DEFAULT_DB_SUFFIXES
        if dir_mode:
            tmp_db = tmp_bundle / "graph.db"
        else:
            tmp_db = self.db_path.with_name(self.db_path.name + ".tmp")
            if tmp_db.exists():
                tmp_db.unlink()
        self._write_sqlite(
            tmp_db,
            units=units,
            observations=observations,
            id_map=id_map,
            merge_log=merge_log,
            conflict_log=conflict_log,
            merge_candidates=merge_candidates,
            raw_units=raw_units,
            meta=meta,
        )
        if not dir_mode:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        old_bundle = self.bundle_dir.with_name(self.bundle_dir.name + ".bak")
        old_db = self.db_path.with_name(self.db_path.name + ".bak")
        if old_bundle.exists():
            shutil.rmtree(old_bundle)
        if self.bundle_dir.exists():
            self.bundle_dir.rename(old_bundle)
        tmp_bundle.rename(self.bundle_dir)
        manifest["bundle_dir"] = str(self.bundle_dir)
        manifest["db_path"] = str(self.db_path)
        (self.bundle_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if not dir_mode:
            if old_db.exists():
                old_db.unlink()
            if self.db_path.exists():
                self.db_path.replace(old_db)
            tmp_db.replace(self.db_path)
        if old_bundle.exists():
            shutil.rmtree(old_bundle)
        if old_db.exists():
            old_db.unlink()
        self._counts = counts
        return manifest

    def _write_sqlite(
        self,
        db_path: Path,
        *,
        units: Sequence[Dict[str, Any]],
        observations: Sequence[Dict[str, Any]],
        id_map: Sequence[Dict[str, Any]],
        merge_log: Sequence[Dict[str, Any]],
        conflict_log: Sequence[Dict[str, Any]],
        merge_candidates: Sequence[Dict[str, Any]],
        raw_units: Sequence[Dict[str, Any]],
        meta: Dict[str, Any],
    ) -> None:
        con = sqlite3.connect(db_path)
        try:
            con.executescript(LEGACY_SCHEMA)
            con.executescript(RESOLVED_SCHEMA)
            active = [u for u in units if u.get("status") == C.STATUS_ACTIVE]

            entity_rows = []
            for unit in active:
                if unit.get("kind") != "entity":
                    continue
                row = C.unit_to_legacy_entity(unit)
                entity_rows.append(
                    (
                        row["id"],
                        row["name"],
                        C.name_key(row["name"]),
                        row["type"],
                        row["normalized_name"] or row["name"],
                        row["normalized_id"] or "N/A",
                        row["description"],
                        row["evidence"],
                        _json(row["quality"]),
                        _json(row["properties"]),
                        _json(row["source_files"]),
                        _json((unit.get("identity") or {}).get("aliases") or []),
                        row.get("summary") or "",
                    )
                )
            con.executemany("INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", entity_rows)

            rel_rows = []
            for unit in active:
                if unit.get("kind") != "relation":
                    continue
                row = C.unit_to_legacy_relation(unit)
                rel_rows.append(
                    (
                        row["id"],
                        row["head"],
                        C.name_key(row["head"]),
                        row["relation"],
                        C.name_key(row["relation"]),
                        row["tail"],
                        C.name_key(row["tail"]),
                        row["head_type"],
                        row["tail_type"],
                        _opt_float(row["confidence"]),
                        _opt_float(row["clarity"]),
                        row["evidence"],
                        _json(row["quality"]),
                        _json(row["properties"]),
                        _json(row["source_files"]),
                    )
                )
            con.executemany("INSERT OR REPLACE INTO relations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rel_rows)

            hyper_rows = []
            member_rows = []
            member_id_rows = []
            for unit in active:
                if unit.get("kind") != "hyperedge":
                    continue
                row = C.unit_to_legacy_hyperedge(unit)
                seen = set()
                names = []
                for member in unit.get("members") or []:
                    name = str(member.get("entity_name") or "").strip()
                    if name and name not in seen:
                        seen.add(name)
                        names.append(name)
                hyper_rows.append(
                    (
                        row["id"],
                        row["description"],
                        row["evidence"],
                        _json(row["quality"]),
                        _json(row["properties"]),
                        _json(row["source_files"]),
                        len(names),
                        _opt_float(row["confidence"]),
                        _opt_float(row["clarity"]),
                    )
                )
                for pos, member in enumerate(unit.get("members") or []):
                    name = str(member.get("entity_name") or "").strip()
                    if name:
                        member_rows.append((row["id"], name, pos))
                    member_id_rows.append(
                        (
                            row["id"],
                            str(member.get("entity_id") or ""),
                            name,
                            pos,
                            str(member.get("role") or ""),
                        )
                    )
            dedup_members = {}
            for hid, name, pos in member_rows:
                dedup_members[(hid, name)] = (hid, name, pos)
            con.executemany(
                "INSERT OR REPLACE INTO hyperedges VALUES (?,?,?,?,?,?,?,?,?)", hyper_rows
            )
            con.executemany(
                "INSERT OR REPLACE INTO hyperedge_members VALUES (?,?,?)",
                list(dedup_members.values()),
            )
            con.executemany(
                "INSERT OR REPLACE INTO hyperedge_member_ids VALUES (?,?,?,?,?)",
                member_id_rows,
            )

            resolution_rows = []
            for row in id_map:
                resolution_rows.append(
                    (
                        str(row.get("raw_id") or ""),
                        str(row.get("canonical_id") or ""),
                        str(row.get("reason") or row.get("method") or ""),
                        float(row.get("score") or 0.0),
                    )
                )
            con.executemany("INSERT OR REPLACE INTO resolution_map VALUES (?,?,?,?)", resolution_rows)

            con.executemany(
                "INSERT OR REPLACE INTO units VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        u.get("kind"),
                        u.get("id"),
                        u.get("version") or "",
                        u.get("status") or C.STATUS_ACTIVE,
                        u.get("merged_into"),
                        u.get("superseded_by"),
                        (u.get("identity") or {}).get("name_key") if u.get("kind") == "entity" else None,
                        (u.get("identity") or {}).get("type") if u.get("kind") == "entity" else None,
                        u.get("head_id") if u.get("kind") == "relation" else None,
                        u.get("tail_id") if u.get("kind") == "relation" else None,
                        _encode_blob({**u, "source_files": C.unembed_observations(u.get("source_files") or [])}),
                        _json(u.get("sort_key") or []),
                    )
                    for u in units
                ],
            )
            obs_unit = {}
            for unit in units:
                for obs in C.collect_observations(unit):
                    obs_unit[obs.get("observation_id")] = (unit.get("kind"), unit.get("id"))
            obs_rows = []
            for obs in observations:
                kind, uid = obs_unit.get(obs.get("observation_id"), (None, None))
                obs_rows.append(
                    (
                        obs.get("observation_id"),
                        kind,
                        uid,
                        obs.get("raw_id"),
                        obs.get("raw_kind"),
                        obs.get("paper_id"),
                        obs.get("file"),
                        obs.get("primary_chunk_id"),
                        _json(obs.get("sort_key") or []),
                        _encode_blob(obs),
                    )
                )
            con.executemany(
                "INSERT OR REPLACE INTO observations VALUES (?,?,?,?,?,?,?,?,?,?)", obs_rows
            )
            con.executemany(
                "INSERT OR REPLACE INTO unit_members VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        u.get("kind"),
                        u.get("id"),
                        str(m.get("raw_id") or ""),
                        m.get("merge_id"),
                        m.get("reason"),
                        _opt_float(m.get("score")),
                        _json(m),
                    )
                    for u in units for m in (u.get("merged_from") or [])
                ],
            )
            con.executemany(
                "INSERT OR REPLACE INTO merge_log VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        m.get("merge_id"),
                        m.get("kind"),
                        m.get("target_id"),
                        m.get("policy"),
                        m.get("model"),
                        m.get("prompt_version"),
                        _json(m),
                    )
                    for m in merge_log
                ],
            )
            con.executemany(
                "INSERT OR REPLACE INTO conflict_log VALUES (?,?,?,?,?)",
                [
                    (
                        c.get("conflict_id"),
                        c.get("kind"),
                        c.get("group_key"),
                        c.get("decision"),
                        _json(c),
                    )
                    for c in conflict_log
                ],
            )
            con.executemany(
                "INSERT OR REPLACE INTO merge_candidates VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        c.get("candidate_id"),
                        c.get("kind"),
                        c.get("left_id"),
                        c.get("right_id"),
                        c.get("method"),
                        _opt_float(c.get("score")),
                        _json(c),
                    )
                    for c in merge_candidates
                ],
            )
            con.executemany(
                "INSERT OR REPLACE INTO id_map VALUES (?,?,?,?,?,?,?,?)",
                [
                    (
                        m.get("raw_kind"),
                        m.get("raw_id"),
                        m.get("canonical_id"),
                        m.get("status") or C.STATUS_ACTIVE,
                        m.get("method"),
                        m.get("merge_id"),
                        m.get("conflict_id"),
                        m.get("reason"),
                    )
                    for m in id_map
                ],
            )
            con.executemany(
                "INSERT OR REPLACE INTO raw_units VALUES (?,?,?,?,?)",
                [
                    (
                        r.get("raw_kind"),
                        r.get("raw_id"),
                        r.get("paper_id"),
                        r.get("raw_path"),
                        _json(r),
                    )
                    for r in raw_units
                ],
            )
            meta_rows = {k: _json(v) for k, v in meta.items()}
            meta_rows["schema_version"] = _json(C.SCHEMA_VERSION)
            meta_rows["contract"] = _json(C.CONTRACT)
            meta_rows["built_at"] = _json(C.now_iso())
            con.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)", list(meta_rows.items()))
            con.commit()
        finally:
            con.close()

    def counts(self) -> Dict[str, Any]:
        return dict(self._counts)

    def meta(self) -> Dict[str, Any]:
        if not self.db_path.is_file():
            return {}
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            out = {}
            for row in con.execute("select key,value from meta"):
                try:
                    out[row["key"]] = json.loads(row["value"])
                except (TypeError, ValueError):
                    out[row["key"]] = row["value"]
            return out
        finally:
            con.close()

def _load_bundle_from_db(db_path: Path) -> Optional[Dict[str, Any]]:
    """bundle 缺失时的降级：从 units/observations 表重建完整单元。"""
    if not db_path.is_file():
        return None
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
        if "units" not in tables:
            return None
        units = []
        for row in con.execute("select kind,id,payload from units"):
            try:
                units.append(_decode_blob(row["payload"]))
            except (TypeError, ValueError, zlib.error) as exc:
                raise ValueError(
                    f"units 表中 {row['kind']}/{row['id']} 的 payload 无法解码：{exc}"
                ) from exc
        observations = []
        if "observations" in tables:
            for row in con.execute("select observation_id,payload from observations"):
                try:
                    observations.append(_decode_blob(row["payload"]))
                except (TypeError, ValueError, zlib.error) as exc:
                    raise ValueError(
                        f"observations 表中 {row['observation_id']} 的 payload 无法解码：{exc}"
                    ) from exc
        by_id = {o["observation_id"]: o for o in observations}
        for unit in units:
            unit["source_files"] = C.embed_observations(unit.get("source_files") or [], observations)
        meta = {}
        for row in con.execute("select key,value from meta"):
            try:
                meta[row["key"]] = json.loads(row["value"])
            except (TypeError, ValueError):
                meta[row["key"]] = row["value"]

        def payload_rows(table: str) -> List[Dict[str, Any]]:
            if table not in tables:
                return []
            out = []
            for i, row in enumerate(con.execute(f"select payload from {table}"), 1):
                try:
                    out.append(json.loads(row["payload"]))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{table} 表第 {i} 行无法解析：{exc}") from exc
            return out

        return {
            "units": units,
            "observations": observations,
            "meta": meta,
            "manifest": None,
            "merge_log": payload_rows("merge_log"),
            "conflict_log": payload_rows("conflict_log"),
            "merge_candidates": payload_rows("merge_candidates"),
            "id_map": [
                {
                    "raw_kind": r["raw_kind"],
                    "raw_id": r["raw_id"],
                    "canonical_id": r["canonical_id"],
                    "status": r["status"],
                    "method": r["method"],
                    "merge_id": r["merge_id"],
                    "conflict_id": r["conflict_id"],
                    "reason": r["reason"],
                }
                for r in con.execute("select * from id_map")
            ]
            if "id_map" in tables
            else [],
            "raw_units": payload_rows("raw_units"),
        }
    finally:
        con.close()

def _verify_bundle_files(
    bundle: Path,
    manifest: Dict[str, Any],
    loaded_files: Dict[str, List[Dict[str, Any]]],
    *,
    verify_hashes: bool = False,
) -> None:
    """用 manifest 的 lines/sha256 校验已读文件，防止"合法但被截断"的 bundle。"""
    file_meta = manifest.get("files") or {}
    counts = manifest.get("counts") or {}
    for name, rows in loaded_files.items():
        meta = file_meta.get(name) or {}
        expected = meta.get("lines")
        if expected is not None and int(expected) != len(rows):
            raise ValueError(
                f"bundle 文件 {name} 行数不一致：manifest={expected} actual={len(rows)}"
            )
        if verify_hashes and meta.get("sha256"):
            actual = _sha256_file(bundle / name)
            if actual != meta["sha256"]:
                raise ValueError(
                    f"bundle 文件 {name} sha256 不一致："
                    f"manifest={meta['sha256']} actual={actual}"
                )

    expected_counts = {
        "entities": counts.get("entities"),
        "relations": counts.get("relations"),
        "hyperedges": counts.get("hyperedges"),
        "merge_log": counts.get("merge_log"),
        "conflict_log": counts.get("conflict_log"),
        "merge_candidates": counts.get("merge_candidates"),
        "id_map": counts.get("id_map"),
        "raw_units": counts.get("raw_units"),
    }
    actual_counts = {
        "merge_log": len(loaded_files.get("merge_log.jsonl", [])),
        "conflict_log": len(loaded_files.get("conflict_log.jsonl", [])),
        "merge_candidates": len(loaded_files.get("merge_candidates.jsonl", [])),
        "id_map": len(loaded_files.get("id_map.jsonl", [])),
    }
    if "entities.jsonl" in loaded_files:
        actual_counts["entities"] = len(loaded_files["entities.jsonl"])
    if "relations.jsonl" in loaded_files:
        actual_counts["relations"] = len(loaded_files["relations.jsonl"])
    if "hyperedges.jsonl" in loaded_files:
        actual_counts["hyperedges"] = len(loaded_files["hyperedges.jsonl"])
    if "raw_units.jsonl" in loaded_files:
        actual_counts["raw_units"] = len(loaded_files["raw_units.jsonl"])
    for key, actual in actual_counts.items():
        expected = expected_counts.get(key)
        if expected is not None and int(expected) != int(actual):
            raise ValueError(
                f"bundle counts.{key} 不一致：manifest={expected} actual={actual}"
            )

def load_resolved_bundle(
    path: str | Path,
    *,
    include_hyperedges: bool = True,
    include_merged: bool = True,
    include_rejected: bool = False,
    include_raw: bool = False,
    active_only: bool = False,
    embed_observations: bool = True,
    verify_manifest: bool = True,
    verify_hashes: bool = True,
) -> Dict[str, Any]:
    bundle = find_bundle(path)
    if bundle is not None:
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        entity_rows = _read_jsonl(bundle / "entities.jsonl")
        relation_rows = _read_jsonl(bundle / "relations.jsonl")
        hyperedge_rows = _read_jsonl(bundle / "hyperedges.jsonl")
        units = entity_rows + relation_rows + hyperedge_rows
        loaded_files: Dict[str, List[Dict[str, Any]]] = {
            "entities.jsonl": entity_rows,
            "relations.jsonl": relation_rows,
            "hyperedges.jsonl": hyperedge_rows,
        }
        observations = [obs for unit in units for obs in C.collect_observations(unit)]
        observation_form = manifest.get("observation_form", "document")
        if observation_form != "document":
            obs_path = bundle / "observations.jsonl"
            if not obs_path.is_file():
                raise ValueError(
                    f"bundle 声明 observation_form={observation_form!r}，"
                    f"但缺少 {obs_path}"
                )
            observations = _read_jsonl(obs_path)
            loaded_files["observations.jsonl"] = observations
            if not observations:
                raise ValueError(f"bundle 的 {obs_path} 为空")
            for unit in units:
                unit["source_files"] = C.embed_observations(unit.get("source_files") or [], observations)
        merge_log = _read_jsonl(bundle / "merge_log.jsonl")
        conflict_log = _read_jsonl(bundle / "conflict_log.jsonl")
        merge_candidates = _read_jsonl(bundle / "merge_candidates.jsonl")
        id_map = _read_jsonl(bundle / "id_map.jsonl")
        raw_units = _read_jsonl(bundle / "raw_units.jsonl") if include_raw else []
        loaded_files.update({
            "merge_log.jsonl": merge_log,
            "conflict_log.jsonl": conflict_log,
            "merge_candidates.jsonl": merge_candidates,
            "id_map.jsonl": id_map,
        })
        if include_raw:
            loaded_files["raw_units.jsonl"] = raw_units
        if verify_manifest:
            _verify_bundle_files(
                bundle, manifest, loaded_files, verify_hashes=verify_hashes
            )
        meta = manifest.get("meta") or {}
    else:
        db_path = Path(path)
        loaded = _load_bundle_from_db(db_path)
        if loaded is None:
            raise NotResolvedGraph(f"not a resolved-graph bundle or database: {path}")
        units = loaded["units"]
        observations = loaded["observations"]
        manifest = loaded["manifest"]
        meta = loaded["meta"]
        merge_log = loaded.get("merge_log") or []
        conflict_log = loaded.get("conflict_log") or []
        merge_candidates = loaded.get("merge_candidates") or []
        id_map = loaded.get("id_map") or []
        raw_units = (loaded.get("raw_units") or []) if include_raw else []

    def keep(unit: Dict[str, Any]) -> bool:
        status = unit.get("status") or C.STATUS_ACTIVE
        if active_only and status != C.STATUS_ACTIVE:
            return False
        if status == C.STATUS_REJECTED and not include_rejected:
            return False
        if status == C.STATUS_MERGED and not include_merged:
            return False
        return True

    filtered = [u for u in units if keep(u)]
    entities = [u for u in filtered if u.get("kind") == "entity"]
    relations = [u for u in filtered if u.get("kind") == "relation"]
    hyperedges = [u for u in filtered if u.get("kind") == "hyperedge"]

    active_entities = [u for u in entities if (u.get("status") or C.STATUS_ACTIVE) == C.STATUS_ACTIVE]
    active_relations = [u for u in relations if (u.get("status") or C.STATUS_ACTIVE) == C.STATUS_ACTIVE]
    active_hyperedges = [u for u in hyperedges if (u.get("status") or C.STATUS_ACTIVE) == C.STATUS_ACTIVE]

    def maybe_unembed(unit: Dict[str, Any]) -> Dict[str, Any]:
        if embed_observations:
            return unit
        out = dict(unit)
        out["source_files"] = C.unembed_observations(unit.get("source_files") or [])
        return out

    out = {
        "schema_version": C.SCHEMA_VERSION,
        "contract": C.CONTRACT,
        "meta": meta,
        "manifest": manifest,
        "knowledge_nodes": [C.unit_to_legacy_entity(maybe_unembed(u)) for u in active_entities],
        "binary_relations": [C.unit_to_legacy_relation(maybe_unembed(u)) for u in active_relations],
        "hyperedges": [C.unit_to_legacy_hyperedge(maybe_unembed(u)) for u in active_hyperedges]
        if include_hyperedges
        else [],
        "entity_units": [maybe_unembed(u) for u in entities],
        "relation_units": [maybe_unembed(u) for u in relations],
        "hyperedge_units": [maybe_unembed(u) for u in hyperedges] if include_hyperedges else [],
        "merge_log": merge_log,
        "conflict_log": conflict_log,
        "merge_candidates": merge_candidates,
        "id_map": id_map,
        "raw_units": raw_units if include_raw else None,
    }
    return out

__all__ = [
    "ResolvedBundleStore",
    "NotResolvedGraph",
    "bundle_and_db_paths",
    "find_bundle",
    "load_resolved_bundle",
]
