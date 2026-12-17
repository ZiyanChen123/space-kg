"""超图结构、候选与问题实体链接。"""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from spacekg.kg.storage import load_resolved_kg

@dataclass
class Entity:
    id: str
    name: str
    type: str = ""
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    source_files: List[Dict[str, Any]] = field(default_factory=list)
    normalized: str = ""

@dataclass
class BinaryCandidate:
    id: str
    head: str
    relation: str
    tail: str
    evidence: str = ""
    confidence: Optional[float] = None
    clarity: Optional[float] = None
    source_files: List[Dict[str, Any]] = field(default_factory=list)
    kind: str = "binary"
    head_id: str = ""
    tail_id: str = ""
    head_type: str = ""
    tail_type: str = ""

    @property
    def statement(self) -> str:
        return f"{self.head} --[{self.relation}]--> {self.tail}"

    def text_for_embedding(self, evidence_chars: int = 800) -> str:
        ev = self.evidence[:evidence_chars]
        return self.statement + (f". evidence: {ev}" if ev else "")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "head": self.head,
            "relation": self.relation,
            "tail": self.tail,
            "statement": self.statement,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "clarity": self.clarity,
            "head_type": self.head_type,
            "tail_type": self.tail_type,
            "source_files": self.source_files,
        }

@dataclass
class HyperCandidate:
    id: str
    entities: List[str]
    description: str = ""
    evidence: str = ""
    source_files: List[Dict[str, Any]] = field(default_factory=list)
    kind: str = "hyperedge"
    entity_ids: List[str] = field(default_factory=list)
    confidence: Optional[float] = None
    clarity: Optional[float] = None

    @property
    def statement(self) -> str:
        return f"({', '.join(self.entities)}) {self.description}".strip()

    def text_for_embedding(self, evidence_chars: int = 800) -> str:
        ev = self.evidence[:evidence_chars]
        return self.statement + (f". evidence: {ev}" if ev else "")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "entities": self.entities,
            "description": self.description,
            "statement": self.statement,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "clarity": self.clarity,
            "source_files": self.source_files,
        }

Candidate = Union[BinaryCandidate, HyperCandidate]

_WORD_RE = re.compile(r"[a-z0-9]+")

def _tokens(text: Any) -> List[str]:
    """小写、按非字母数字切词。用于“词序列精确匹配”，不做子串匹配。"""
    return _WORD_RE.findall(str(text or "").lower())

def _compact(tokens: Sequence[str]) -> str:
    """把词序列压成无分隔串，用来吸收连字符/空格差异（micro-gravity ~ microgravity）。"""
    return "".join(tokens)

class KnowledgeGraph:
    """resolved KG 的只读表示；实体图包含二元关系与超边成员投影。"""

    def __init__(
        self,
        entities: Dict[str, Entity],
        binary: Dict[str, BinaryCandidate],
        hyper: Dict[str, HyperCandidate],
    ):
        self.entities = entities
        self.binary = binary
        self.hyper = hyper
        self.alias: Dict[str, List[str]] = {}
        self.canonical_index: Dict[str, List[str]] = {}
        self.name_index: Dict[str, List[str]] = {}
        self.ambiguities: List[Dict[str, Any]] = []
        self.type_conflicts: List[Dict[str, Any]] = []
        self._build_alias()
        self._build_canonical()
        self._canonicalize_candidates()

    @classmethod
    def from_resolved_db(
        cls, path: str | Path, include_hyperedges: bool = True
    ) -> "KnowledgeGraph":
        return cls.from_dict(load_resolved_kg(path, include_hyperedges=include_hyperedges))

    @classmethod
    def from_frozen_db(
        cls, path: str | Path, include_hyperedges: bool = True
    ) -> "KnowledgeGraph":
        """Read a frozen t0 database with its minimal schema.

        The frozen database omits evidence and provenance columns required by
        `load_resolved_kg`; the same dict is assembled directly from the frozen schema.
        """
        db = Path(path)
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            nodes = [
                {"id": r["id"], "name": r["name"], "type": r["type"] or "Unknown",
                 "description": r["description"] or "",
                 "normalized_name": r["normalized_name"] or "",
                 "normalized_id": r["normalized_id"] or "",
                 "aliases": [], "source_files": []}
                for r in con.execute(
                    "select id, name, type, description, normalized_name, normalized_id "
                    "from entities order by id")
            ]
            rels = [
                {"id": r["id"], "head": r["head"], "relation": r["relation"],
                 "tail": r["tail"], "head_type": r["head_type"] or "",
                 "tail_type": r["tail_type"] or "", "evidence": r["evidence"] or "",
                 "confidence": r["confidence"], "clarity": r["clarity"],
                 "source_files": []}
                for r in con.execute(
                    "select id, head, tail, relation, head_type, tail_type, evidence, "
                    "confidence, clarity from relations order by id")
            ]
            hypers = []
            if include_hyperedges:
                by_hyp: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
                for r in con.execute("select hyperedge_id, entity_id, entity_name, position "
                                     "from hyperedge_members"):
                    by_hyp[r["hyperedge_id"]].append(
                        (r["position"] if r["position"] is not None else 0,
                         r["entity_id"] or "", r["entity_name"] or ""))
                for r in con.execute(
                    "select id, description, evidence, confidence, clarity "
                    "from hyperedges order by id"
                ):
                    rows = sorted(by_hyp.get(r["id"], []))
                    hypers.append({
                        "id": r["id"], "description": r["description"] or "",
                        "evidence": r["evidence"] or "",
                        "entities": [name for _, _, name in rows if name],
                        "entity_ids": [eid for _, eid, _ in rows if eid],
                        "confidence": r["confidence"], "clarity": r["clarity"],
                        "source_files": []})
        finally:
            con.close()
        return cls.from_dict({"knowledge_nodes": nodes, "binary_relations": rels,
                              "hyperedges": hypers})

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeGraph":
        entities: Dict[str, Entity] = {}
        for i, row in enumerate(data.get("knowledge_nodes") or []):
            name = str(row.get("name") or "").strip()
            eid = str(row.get("id") or name or f"entity:{i}")
            aliases = [
                str(x).strip()
                for x in (row.get("aliases") or row.get("original_names") or [])
                if str(x).strip()
            ]
            normalized = str(row.get("normalized_name") or "").strip()
            if normalized and normalized not in aliases:
                aliases.insert(0, normalized)
            entities[eid] = Entity(
                id=eid,
                name=name,
                type=str(row.get("type") or ""),
                description=str(row.get("description") or ""),
                aliases=aliases,
                source_files=list(row.get("source_files") or []),
                normalized=normalized,
            )

        binary: Dict[str, BinaryCandidate] = {}
        for i, row in enumerate(data.get("binary_relations") or []):
            rid = str(row.get("id") or f"rel:{i}")
            if rid in binary:
                rid = f"{rid}:{i}"
            binary[rid] = BinaryCandidate(
                id=rid,
                head=str(row.get("head") or ""),
                relation=str(row.get("relation") or ""),
                tail=str(row.get("tail") or ""),
                evidence=str(row.get("evidence") or row.get("evidence_sentence") or ""),
                confidence=row.get("confidence"),
                clarity=row.get("clarity"),
                head_type=str(row.get("head_type") or ""),
                tail_type=str(row.get("tail_type") or ""),
                source_files=list(row.get("source_files") or []),
                head_id=str(row.get("head_id") or ""),
                tail_id=str(row.get("tail_id") or ""),
            )

        hyper: Dict[str, HyperCandidate] = {}
        for i, row in enumerate(data.get("hyperedges") or []):
            hid = str(row.get("id") or f"hyper:{i}")
            if hid in hyper:
                hid = f"{hid}:{i}"
            hyper[hid] = HyperCandidate(
                id=hid,
                entities=[str(x) for x in (row.get("entities") or []) if str(x)],
                description=str(row.get("description") or ""),
                evidence=str(row.get("evidence") or row.get("evidence_sentence") or ""),
                source_files=list(row.get("source_files") or []),
                entity_ids=[str(x) for x in (row.get("entity_ids") or []) if str(x)],
                confidence=row.get("confidence"),
                clarity=row.get("clarity"),
            )
        return cls(entities, binary, hyper)

    def _build_alias(self) -> None:
        for entity in self.entities.values():
            keys = [entity.name] + list(entity.aliases)
            for key in keys:
                key = key.strip().lower()
                if not key:
                    continue
                bucket = self.alias.setdefault(key, [])
                if entity.id not in bucket:
                    bucket.append(entity.id)

    def _build_canonical(self) -> None:
        """规范名/主名 -> 实体 ID；只用于“整串相等”，别名不参与。

        主名与规范化名分开索引：主名完全相同比“规范化名撞车”强，重排时优先主名。
        """
        for entity in self.entities.values():
            for text, index in ((entity.name, self.name_index),
                                (entity.normalized, self.canonical_index),
                                (entity.name, self.canonical_index)):
                key = _compact(_tokens(text))
                if not key:
                    continue
                bucket = index.setdefault(key, [])
                if entity.id not in bucket:
                    bucket.append(entity.id)

    def _canonical_id(self, name: str, type_hint: str = "") -> str:
        key = str(name or "").strip().lower()
        ids = list(self.alias.get(key) or [])
        if not ids:
            return str(name or "")

        chosen: Optional[str] = None
        reason = "alias"
        typed: List[str] = []
        if type_hint:
            typed = [
                eid for eid in ids
                if eid in self.entities
                and self.entities[eid].type.strip().upper() == type_hint.strip().upper()
            ]
            if len(typed) == 1:
                chosen = typed[0]
                reason = "type"
            elif typed:
                ids = typed
                reason = "type_multi"
        exact = [
            eid for eid in ids
            if eid in self.entities
            and self.entities[eid].name.strip().lower() == key
        ]
        if chosen is None:
            if exact:
                chosen = exact[0]
                reason = reason if reason != "alias" else "exact_name"
            else:
                chosen = ids[0]

        chosen_type = (
            self.entities[chosen].type.strip().upper()
            if chosen in self.entities else ""
        )
        hint = type_hint.strip().upper()
        if hint and chosen_type != hint:
            self.type_conflicts.append({
                "name": str(name or ""),
                "type_hint": type_hint,
                "chosen": chosen,
                "chosen_type": chosen_type,
            })

        resolved_by_type = reason == "type"
        resolved_by_exact = len(exact) == 1
        if not (resolved_by_type or resolved_by_exact) and len(ids) > 1:
            self.ambiguities.append({
                "name": str(name or ""),
                "type_hint": type_hint,
                "candidates": ids,
                "exact_name_candidates": exact,
                "chosen": chosen,
                "reason": reason,
            })
        return chosen

    def _canonicalize_candidates(self) -> None:
        for rel in self.binary.values():
            rel.head_id = rel.head_id or self._canonical_id(rel.head, rel.head_type)
            rel.tail_id = rel.tail_id or self._canonical_id(rel.tail, rel.tail_type)
        for hyp in self.hyper.values():
            ids = hyp.entity_ids or [self._canonical_id(e) for e in hyp.entities]
            deduped: List[str] = []
            for eid in ids:
                if eid and eid not in deduped:
                    deduped.append(eid)
            hyp.entity_ids = deduped

    def candidate(self, cid: str) -> Optional[Candidate]:
        return self.binary.get(cid) or self.hyper.get(cid)

    def incident_candidates(self, entity_ids: Iterable[str]) -> List[Candidate]:
        wanted = set(entity_ids)
        out: List[Candidate] = []
        seen: set[str] = set()
        for rel in self.binary.values():
            if rel.id in seen:
                continue
            if rel.head_id in wanted or rel.tail_id in wanted:
                out.append(rel)
                seen.add(rel.id)
        for hyp in self.hyper.values():
            if hyp.id in seen:
                continue
            if wanted & set(hyp.entity_ids):
                out.append(hyp)
                seen.add(hyp.id)
        return out

    def resolve_entity_names(self, names: Sequence[str]) -> List[str]:
        """把评估器给出的实体名落到图上：只认规范名/主名的整串相等（含连字符归一）。"""
        out: List[str] = []
        for name in names:
            key = _compact(_tokens(name))
            if not key:
                continue
            for eid in self.canonical_index.get(key, []):
                if eid not in out:
                    out.append(eid)
        return out
