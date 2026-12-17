"""知识图谱完整性修复。处理 sense-aware 实体合并、引用重写和边去重。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Tuple

from ..config import PipelineConfig, entity_compare_key
from ..data_types import (
    BinaryRelation,
    Hyperedge,
    IntermediateOutput,
    KGEntity,
    merge_evidence_text,
    source_chunk_ids,
)
from ..entity_identity import cluster_by_sense, entity_identity_text, make_entity_id

@dataclass
class IntegrityStats:
    entities_before: int = 0
    entities_after: int = 0
    merged_entity_groups: int = 0
    type_conflicts: int = 0
    binary_before: int = 0
    binary_after: int = 0
    binary_dropped: int = 0
    hyper_before: int = 0
    hyper_after: int = 0
    hyper_dropped: int = 0
    unresolved_refs: int = 0
    ambiguous_refs: int = 0
    details: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "entities_before": self.entities_before,
            "entities_after": self.entities_after,
            "merged_entity_groups": self.merged_entity_groups,
            "type_conflicts": self.type_conflicts,
            "binary_before": self.binary_before,
            "binary_after": self.binary_after,
            "binary_dropped": self.binary_dropped,
            "hyper_before": self.hyper_before,
            "hyper_after": self.hyper_after,
            "hyper_dropped": self.hyper_dropped,
            "unresolved_refs": self.unresolved_refs,
            "ambiguous_refs": self.ambiguous_refs,
            **self.details,
        }

def _merge_sources(dst: Any, src: Any) -> None:
    by_file: Dict[str, set] = {}
    for entry in list(dst.source_files or []) + list(src.source_files or []):
        if not isinstance(entry, dict):
            continue
        path = str(entry.get("file") or "")
        if not path:
            continue
        by_file.setdefault(path, set()).update(int(x) for x in entry.get("chunk_ids") or [])
    dst.source_files = [
        {"file": path, "chunk_ids": sorted(chunks)} for path, chunks in by_file.items()
    ]

def _merge_entity(dst: KGEntity, src: KGEntity) -> None:
    _merge_sources(dst, src)
    dst.evidence_sentence = merge_evidence_text(dst.evidence_sentence, src.evidence_sentence)
    names = list(dict.fromkeys(list(dst.original_names or []) + list(src.original_names or [])))
    if src.name not in names:
        names.append(src.name)
    dst.original_names = names
    for key, value in (src.properties or {}).items():
        dst.properties.setdefault(key, value)

def _sense_threshold() -> float:
    try:
        return float(PipelineConfig().get_nested("deduplication.entity_sense_merge_threshold", 0.9))
    except Exception:
        return 0.9

def consolidate_entities(
    entities: Iterable[KGEntity],
    expansions: Dict[str, str] | None = None,
) -> Tuple[List[KGEntity], Dict[str, str], Dict[str, str], IntegrityStats]:
    """返回 (节点, 唯一别名→规范名, 旧 ID→新 ID, 统计)。"""
    stats = IntegrityStats(entities_before=len(list(entities)) if isinstance(entities, list) else 0)
    rows = list(entities)
    stats.entities_before = len(rows)
    clusters = cluster_by_sense(rows, threshold=_sense_threshold(), expansions=expansions)

    alias_targets: Dict[str, set] = defaultdict(set)
    id_map: Dict[str, str] = {}
    out: List[KGEntity] = []
    used_ids = set()
    for group in clusters:
        canonical = max(
            group,
            key=lambda e: (
                len(source_chunk_ids(e)),
                len(e.description or ""),
                len(e.name or ""),
                e.name or "",
            ),
        )
        for other in group:
            if other is not canonical:
                _merge_entity(canonical, other)
                stats.merged_entity_groups += 1
        types = sorted({e.entity_type for e in group if e.entity_type})
        if len(types) > 1:
            stats.type_conflicts += 1
            canonical.properties["type_candidates"] = types
            canonical.properties["type_conflict"] = True

        base_id = make_entity_id(canonical.name, canonical.entity_type, entity_identity_text(canonical))
        eid = base_id
        suffix = 1
        while eid in used_ids:
            suffix += 1
            eid = f"{base_id}_{suffix}"
        used_ids.add(eid)
        for e in group:
            if e.entity_id and e.entity_id != eid:
                id_map[e.entity_id] = eid
        canonical.entity_id = eid
        out.append(canonical)
        for e in group:
            for alias in [e.name, e.normalized_name, *e.original_names]:
                if alias:
                    alias_targets[entity_compare_key(alias)].add(canonical.name)

    alias_map = {key: next(iter(vals)) for key, vals in alias_targets.items() if len(vals) == 1}
    stats.entities_after = len(out)
    return out, alias_map, id_map, stats

def _rewrite_name(name: str, alias_map: Dict[str, str]) -> Tuple[str, bool]:
    key = entity_compare_key(name)
    if key in alias_map:
        return alias_map[key], True
    return name, False

def _endpoint_from_id(
    old_id: Any,
    id_map: Dict[str, str],
    canonical_by_id: Dict[str, KGEntity],
) -> Tuple[KGEntity, bool]:
    if not old_id:
        return None, False
    new_id = id_map.get(str(old_id), str(old_id))
    entity = canonical_by_id.get(new_id)
    return entity, entity is not None

def _rewrite_binary(
    rows: Iterable[BinaryRelation],
    alias_map: Dict[str, str],
    id_map: Dict[str, str],
    canonical_by_id: Dict[str, KGEntity],
    by_key: Dict[str, KGEntity],
    stats: IntegrityStats,
) -> List[BinaryRelation]:
    seen: Dict[Tuple[str, str, str], BinaryRelation] = {}
    out: List[BinaryRelation] = []
    for rel in rows:
        props = rel.properties or {}
        head_entity, ok_h = _endpoint_from_id(props.get("head_id"), id_map, canonical_by_id)
        tail_entity, ok_t = _endpoint_from_id(props.get("tail_id"), id_map, canonical_by_id)
        if head_entity is not None:
            rel.head = head_entity.name
            rel.head_type = head_entity.entity_type
            props["head_id"] = head_entity.entity_id
        else:
            head, _ = _rewrite_name(rel.head, alias_map)
            head_entity = by_key.get(entity_compare_key(head))
            if head_entity is not None:
                rel.head = head_entity.name
                rel.head_type = head_entity.entity_type
                props["head_id"] = head_entity.entity_id
            else:
                rel.head = head
                props.pop("head_id", None)
                ok_h = False
        if tail_entity is not None:
            rel.tail = tail_entity.name
            rel.tail_type = tail_entity.entity_type
            props["tail_id"] = tail_entity.entity_id
        else:
            tail, _ = _rewrite_name(rel.tail, alias_map)
            tail_entity = by_key.get(entity_compare_key(tail))
            if tail_entity is not None:
                rel.tail = tail_entity.name
                rel.tail_type = tail_entity.entity_type
                props["tail_id"] = tail_entity.entity_id
            else:
                rel.tail = tail
                props.pop("tail_id", None)
                ok_t = False
        rel.properties = props
        if not (rel.head and rel.tail):
            stats.unresolved_refs += 1
            stats.binary_dropped += 1
            continue
        if not (ok_h or head_entity is not None) or not (ok_t or tail_entity is not None):
            if props.get("endpoint_ambiguous"):
                stats.ambiguous_refs += 1
            else:
                stats.unresolved_refs += 1
            stats.binary_dropped += 1
            continue
        head_key = str(props.get("head_id") or entity_compare_key(rel.head))
        tail_key = str(props.get("tail_id") or entity_compare_key(rel.tail))
        key = (head_key, entity_compare_key(rel.relation), tail_key)
        if key in seen:
            _merge_sources(seen[key], rel)
            continue
        seen[key] = rel
        out.append(rel)
    return out

def _rewrite_hyper(
    rows: Iterable[Hyperedge],
    alias_map: Dict[str, str],
    id_map: Dict[str, str],
    canonical_by_id: Dict[str, KGEntity],
    by_key: Dict[str, KGEntity],
    stats: IntegrityStats,
) -> List[Hyperedge]:
    seen: Dict[Tuple[Tuple[str, ...], str], Hyperedge] = {}
    out: List[Hyperedge] = []
    for hyp in rows:
        props = hyp.properties or {}
        old_ids = list(props.get("entity_ids") or [])
        members: List[str] = []
        member_types: List[str] = []
        new_ids: List[str] = []
        ok = True
        for idx, entity in enumerate(hyp.entities):
            old_id = old_ids[idx] if idx < len(old_ids) else None
            member_entity, resolved = _endpoint_from_id(old_id, id_map, canonical_by_id)
            if member_entity is not None:
                members.append(member_entity.name)
                member_types.append(member_entity.entity_type)
                new_ids.append(member_entity.entity_id)
                continue
            name, _ = _rewrite_name(entity, alias_map)
            member_entity = by_key.get(entity_compare_key(name))
            if member_entity is None:
                ok = False
                stats.unresolved_refs += 1
                break
            members.append(member_entity.name)
            member_types.append(member_entity.entity_type)
            new_ids.append(member_entity.entity_id)
        if not ok:
            stats.hyper_dropped += 1
            continue
        if len(set(members)) < 3:
            stats.hyper_dropped += 1
            continue
        hyp.entities = members
        hyp.entity_types = member_types
        props["entity_ids"] = new_ids
        hyp.properties = props
        member_key = tuple(sorted(str(x or entity_compare_key(n)) for x, n in zip(new_ids, members)))
        key = (member_key, hyp.description.strip().lower())
        if key in seen:
            _merge_sources(seen[key], hyp)
            continue
        seen[key] = hyp
        out.append(hyp)
    return out

def consolidate_io(io: IntermediateOutput) -> IntegrityStats:
    """就地修复 IO 的三类对象；返回统计。"""
    entities = io.normalized_entities or io.entities
    expansions = (io.metadata or {}).get("alias_expansions") or {}
    new_entities, alias_map, id_map, stats = consolidate_entities(entities, expansions)
    io.entities = list(new_entities)
    io.normalized_entities = list(new_entities)
    canonical_by_id = {e.entity_id: e for e in new_entities if e.entity_id}
    by_key: Dict[str, KGEntity] = {}
    ambiguous_keys: set[str] = set()
    for e in new_entities:
        if not e.name:
            continue
        key = entity_compare_key(e.name)
        if key in by_key and by_key[key].entity_id != e.entity_id:
            ambiguous_keys.add(key)
        by_key.setdefault(key, e)
    for key in ambiguous_keys:
        by_key.pop(key, None)

    seen_binary: Dict[int, Any] = {}
    for attr in ("binary_relations", "aligned_binary", "final_binary"):
        rows = getattr(io, attr, None)
        if rows:
            fixed = seen_binary.get(id(rows))
            if fixed is None:
                fixed = _rewrite_binary(rows, alias_map, id_map, canonical_by_id, by_key, stats)
                seen_binary[id(rows)] = fixed
            setattr(io, attr, fixed)
            if attr == "binary_relations":
                stats.binary_before = len(rows)
                stats.binary_after = len(fixed)

    seen_hyper: Dict[int, Any] = {}
    for attr in ("hyperedges", "aligned_hyperedges", "final_hyperedges"):
        rows = getattr(io, attr, None)
        if rows:
            fixed = seen_hyper.get(id(rows))
            if fixed is None:
                fixed = _rewrite_hyper(rows, alias_map, id_map, canonical_by_id, by_key, stats)
                seen_hyper[id(rows)] = fixed
            setattr(io, attr, fixed)
            if attr == "hyperedges":
                stats.hyper_before = len(rows)
                stats.hyper_after = len(fixed)
    return stats

__all__ = [
    "IntegrityStats",
    "consolidate_entities",
    "consolidate_io",
]
