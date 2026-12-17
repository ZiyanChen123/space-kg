"""Unified evaluation unit for relation-quality assessment."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List

# ---------------------------------------------------------------- 图与单元种类

GRAPH_OURS = "ours"
GRAPH_KARMA = "karma"
GRAPH_KGGEN = "kggen"
GRAPH_SINGLE_AGENT = "single_agent"
GRAPH_HYPERGRAPHRAG = "hypergraphrag"

GRAPHS: tuple[str, ...] = (
    GRAPH_OURS,
    GRAPH_KARMA,
    GRAPH_KGGEN,
    GRAPH_SINGLE_AGENT,
    GRAPH_HYPERGRAPHRAG,
)

GRAPH_LABELS: Dict[str, str] = {
    GRAPH_OURS: "本系统（resolved 图谱）",
    GRAPH_KARMA: "KARMA",
    GRAPH_KGGEN: "kg-gen",
    GRAPH_SINGLE_AGENT: "单智能体",
    GRAPH_HYPERGRAPHRAG: "HyperGraphRAG",
}

KIND_BINARY = "binary"
KIND_HYPEREDGE = "hyperedge"

KINDS: tuple[str, ...] = (KIND_BINARY, KIND_HYPEREDGE)

#: 实体上下文的丰富度（按图结构自动标注，汇总时按该维度拆分）。
CONTEXT_FULL = "full"  # 别名 + 类型 + 合并/观测描述
CONTEXT_FULL_NO_ALIASES = "full_no_aliases"  # 类型 + 描述，无别名
CONTEXT_TYPE_ALIAS_ONLY = "type_alias_only"  # 类型 + 别名，无描述
CONTEXT_NAMES_TYPES_ONLY = "names_types_only"  # 只有名字 + 类型，无描述无别名

#: 来源证据的取法（写进输出行，便于解释四套图为什么材料不同）。
EVIDENCE_SENTENCE = "evidence_sentence"
EVIDENCE_CHUNK_OCCURRENCE = "chunk_occurrence"
EVIDENCE_NONE = "none"

def unit_key(graph: str, kind: str, unit_id: str) -> str:
    """断点续跑 / 去重用的稳定 key，与装载顺序无关。"""
    payload = json.dumps([graph, kind, str(unit_id)], ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

def sample_sort_key(seed: int, graph: str, kind: str, unit_id: str) -> str:
    """确定性抽样排序键：同一 seed 下顺序固定，与库行序/文件顺序无关。"""
    payload = json.dumps([int(seed), graph, kind, str(unit_id)], ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()

@dataclass
class EntityContext:

    name: str
    type: str = ""
    aliases: List[str] = field(default_factory=list)
    descriptions: List[str] = field(default_factory=list)
    #: ``merged`` = canonical.summary；``observed`` = 单条 canonical.description
    description_kind: str = ""
    missing_summary: bool = False
    entity_id: str = ""
    #: 适配器补充的说明（例如"该图实体无描述"），渲染时一并展示。
    notes: List[str] = field(default_factory=list)

    def prompt_aliases(self, limit: int = 6) -> List[str]:
        """去重、去掉与规范名相同的别名，最多 ``limit`` 个。"""
        seen = {str(self.name or "").strip().lower()}
        out: List[str] = []
        for alias in self.aliases or []:
            text = str(alias or "").strip()
            if not text or text.lower() in seen:
                continue
            seen.add(text.lower())
            out.append(text)
            if len(out) >= limit:
                break
        return out

    def prompt_descriptions(self) -> List[str]:
        out: List[str] = []
        seen = set()
        for desc in self.descriptions or []:
            text = str(desc or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            out.append(text)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "type": self.type,
            "aliases": list(self.aliases),
            "descriptions": list(self.descriptions),
            "description_kind": self.description_kind,
            "missing_summary": self.missing_summary,
        }

@dataclass
class SourceChunk:
    """回溯到的一条原文分块。"""

    source_file: str
    chunk_id: int
    text: str
    paper_id: str = ""

    def label(self) -> str:
        paper = self.paper_id or self.source_file
        return f"{paper} | {self.source_file}#{self.chunk_id}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_file": self.source_file,
            "chunk_id": self.chunk_id,
            "paper_id": self.paper_id,
            "chars": len(self.text),
        }

@dataclass
class EvalUnit:
    """一条待判定的关系单元（二元关系或超边）。"""

    graph: str
    kind: str
    unit_id: str
    head: str = ""
    tail: str = ""
    relation: str = ""
    entities: List[EntityContext] = field(default_factory=list)
    evidence: str = ""
    source_chunks: List[SourceChunk] = field(default_factory=list)
    raw_ids: List[str] = field(default_factory=list)
    papers: List[str] = field(default_factory=list)
    context_level: str = CONTEXT_FULL
    evidence_origin: str = EVIDENCE_SENTENCE

    # ------------------------------------------------------------- 便捷属性
    @property
    def key(self) -> str:
        return unit_key(self.graph, self.kind, self.unit_id)

    @property
    def is_hyperedge(self) -> bool:
        return self.kind == KIND_HYPEREDGE

    def head_tail(self) -> tuple[str, str]:
        """二元关系端点；超边没有单一端点，返回 ("", "")。"""
        return (self.head, self.tail) if self.kind == KIND_BINARY else ("", "")

    def label(self) -> str:
        """一行摘要，用于进度/预览输出。"""
        if self.kind == KIND_BINARY:
            return f"({self.head}) --[{self.relation}]--> ({self.tail})"
        members = ", ".join(e.name for e in self.entities if e.name)
        statement = self.relation or self.evidence
        return f"hyperedge[{members}] :: {statement}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph": self.graph,
            "kind": self.kind,
            "unit_id": self.unit_id,
            "head": self.head,
            "tail": self.tail,
            "relation": self.relation,
            "entities": [e.to_dict() for e in self.entities],
            "evidence": self.evidence,
            "source_chunks": [c.to_dict() for c in self.source_chunks],
            "raw_ids": list(self.raw_ids),
            "papers": list(self.papers),
            "context_level": self.context_level,
            "evidence_origin": self.evidence_origin,
        }

__all__ = [
    "CONTEXT_FULL",
    "CONTEXT_FULL_NO_ALIASES",
    "CONTEXT_NAMES_TYPES_ONLY",
    "CONTEXT_TYPE_ALIAS_ONLY",
    "EVIDENCE_CHUNK_OCCURRENCE",
    "EVIDENCE_NONE",
    "EVIDENCE_SENTENCE",
    "EntityContext",
    "EvalUnit",
    "GRAPH_KARMA",
    "GRAPH_KGGEN",
    "GRAPH_LABELS",
    "GRAPH_OURS",
    "GRAPH_SINGLE_AGENT",
    "GRAPHS",
    "KIND_BINARY",
    "KIND_HYPEREDGE",
    "KINDS",
    "SourceChunk",
    "sample_sort_key",
    "unit_key",
]