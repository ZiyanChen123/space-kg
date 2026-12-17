"""Adapters mapping graph backends to EvalUnit for relation-quality evaluation."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from spacekg.paths import ROOT

from .units import (
    CONTEXT_FULL,
    CONTEXT_FULL_NO_ALIASES,
    CONTEXT_NAMES_TYPES_ONLY,
    CONTEXT_TYPE_ALIAS_ONLY,
    EVIDENCE_CHUNK_OCCURRENCE,
    EVIDENCE_NONE,
    EVIDENCE_SENTENCE,
    EntityContext,
    EvalUnit,
    GRAPH_HYPERGRAPHRAG,
    GRAPH_KARMA,
    GRAPH_KGGEN,
    GRAPH_OURS,
    GRAPH_SINGLE_AGENT,
    GRAPHS,
    KIND_BINARY,
    KIND_HYPEREDGE,
    KINDS,
    SourceChunk,
)

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_DIR = ROOT / "data" / "processed" / "chunks"

#: 各图的默认输入路径（可被 ``--graph <name>=<path>`` 覆盖）。
DEFAULT_PATHS: Dict[str, Path] = {
    GRAPH_OURS: ROOT / "data" / "graph" / "resolved" / "ablation_main.db",
    GRAPH_KARMA: ROOT / "data" / "graph" / "baselines" / "kg_global_KARMA.json",
    GRAPH_KGGEN: ROOT / "data" / "graph" / "baselines" / "kg_global_KGGEN.json",
    GRAPH_SINGLE_AGENT: ROOT / "datasets" / "baselines" / "single_agent_100" / "kg_global.json",
    GRAPH_HYPERGRAPHRAG: ROOT / "data" / "processed" / "hypergraphrag_index",
}

#: 分块缓存后缀（ChunkStore 文件名 ``{stem}_{suffix}_chunks.json``）。
CHUNK_SUFFIXES: Dict[str, str] = {
    GRAPH_OURS: "graph",
    GRAPH_KARMA: "karma",
    GRAPH_KGGEN: "kggen",
    GRAPH_SINGLE_AGENT: "single_agent",
    GRAPH_HYPERGRAPHRAG: "hypergraphrag",
}

class MissingSummaryError(RuntimeError):
    """合并实体缺少 canonical.summary；默认拒绝评估。"""

    def __init__(self, names: Sequence[str], graph: str = GRAPH_OURS):
        self.names = sorted({str(n) for n in names if str(n).strip()})
        self.count = len(self.names)
        sample = ", ".join(self.names[:5])
        super().__init__(
            f"{graph}: {self.count} 个合并实体缺少 canonical.summary（例如 {sample}）。"
            "合并实体只允许用 canonical.summary；先跑 bucket summary，"
            "或加 --allow-missing-summary 放行（会警告并降级为 observed description）。"
        )

# ------------------------------------------------------------------ 小工具

def _as_list(value: Any) -> List[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return []
        return parsed if isinstance(parsed, list) else []
    return []

def file_stem(name: str) -> str:
    text = str(name or "").replace("\\", "/").split("/")[-1]
    if text.endswith(".md"):
        text = text[:-3]
    elif text.endswith(".pdf"):
        text = text[:-4]
    return text

def chunk_refs(entries: Sequence[Dict[str, Any]]) -> List[Tuple[str, List[int], str]]:
    """把 source_files 归一成 ``(file, [chunk_id], paper_id)``。"""
    out: List[Tuple[str, List[int], str]] = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        name = str(
            entry.get("file")
            or entry.get("source_file")
            or entry.get("filename")
            or entry.get("path")
            or ""
        ).strip()
        ids: List[int] = []
        raw_ids = entry.get("chunk_ids")
        if raw_ids:
            for value in _as_list(raw_ids):
                try:
                    ids.append(int(value))
                except (TypeError, ValueError):
                    continue
        for chunk in entry.get("chunks") or []:
            if not isinstance(chunk, dict):
                continue
            try:
                chunk_id = int(chunk.get("chunk_id", chunk.get("chunk_index", -1)))
            except (TypeError, ValueError):
                continue
            if chunk_id >= 0:
                ids.append(chunk_id)
        if not name or not ids:
            continue
        paper = str(entry.get("paper_id") or "").strip() or file_stem(name)
        unique = list(dict.fromkeys(ids))
        out.append((name, unique, paper))
    return out

def provenance(source_files: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """从 source_files 里榨出 raw_ids 与 papers（断点续跑/分层统计用）。"""
    raw_ids: List[str] = []
    papers: List[str] = []
    for entry in source_files or []:
        if not isinstance(entry, dict):
            continue
        paper = str(entry.get("paper_id") or "").strip() or file_stem(
            str(entry.get("file") or entry.get("source_file") or "")
        )
        if paper:
            papers.append(paper)
        for chunk in entry.get("chunks") or []:
            if not isinstance(chunk, dict):
                continue
            for obs in chunk.get("observations") or []:
                if isinstance(obs, dict):
                    if obs.get("raw_id"):
                        raw_ids.append(str(obs["raw_id"]))
                    if obs.get("paper_id"):
                        papers.append(str(obs["paper_id"]))
    return list(dict.fromkeys(raw_ids)), list(dict.fromkeys(papers))

class BaseAdapter:
    """适配器公共部分：分块回溯、单元缓存与 summary 规则钩子。"""

    graph: str = ""
    chunk_suffix: str = ""

    def __init__(
        self,
        chunk_dir: Optional[str | Path] = None,
        chunk_store: Any = None,
        max_chunks: int = 8,
    ):
        if chunk_store is None:
            from spacekg.retrieval.chunk_store import ChunkStore

            chunk_store = ChunkStore(
                chunk_dir=Path(chunk_dir) if chunk_dir else DEFAULT_CHUNK_DIR,
                cache_suffix=self.chunk_suffix or None,
                strict_suffix=bool(self.chunk_suffix),
            )
        self.chunk_store = chunk_store
        self.max_chunks = max(1, int(max_chunks))
        self.warnings: List[str] = []
        self._cache: Dict[str, List[EvalUnit]] = {}

    # --------------------------------------------------------------- 单元
    def units(self, kind: str) -> List[EvalUnit]:
        if kind not in KINDS:
            return []
        if kind not in self._cache:
            self._cache[kind] = self._load(kind)
        return self._cache[kind]

    def iter_units(self, kinds: Sequence[str] = KINDS) -> Iterable[EvalUnit]:
        for kind in kinds:
            if kind in KINDS:
                yield from self.units(kind)

    def _load(self, kind: str) -> List[EvalUnit]:  # pragma: no cover - 子类实现
        raise NotImplementedError

    def entity_context(self, unit: EvalUnit) -> List[EntityContext]:
        return list(unit.entities)

    # --------------------------------------------------------------- 分块
    def source_chunks(self, source_files: Sequence[Dict[str, Any]]) -> List[SourceChunk]:
        """用 ChunkStore 按 (file, chunk_id) 取原文；取不到的静默跳过。"""
        out: List[SourceChunk] = []
        for name, ids, paper in chunk_refs(source_files):
            if not ids:
                continue
            try:
                result = self.chunk_store.get_chunks(name, ids)
            except Exception as exc:  # 分块缓存不可用不应拖垮整批评估
                logger.warning("[%s] 取分块失败 %s: %s", self.graph, name, exc)
                continue
            for chunk in result.found:
                out.append(
                    SourceChunk(
                        source_file=str(chunk.source_file or name),
                        chunk_id=int(chunk.chunk_index),
                        text=str(chunk.text or ""),
                        paper_id=paper,
                    )
                )
                if len(out) >= self.max_chunks:
                    return out
        return out

    def _finish(
        self,
        unit: EvalUnit,
        source_files: Sequence[Dict[str, Any]] = (),
        extra_raw_ids: Sequence[str] = (),
        extra_papers: Sequence[str] = (),
    ) -> EvalUnit:
        """统一补齐 raw_ids / papers / evidence_origin。"""
        raw_ids, papers = provenance(source_files)
        unit.raw_ids = list(
            dict.fromkeys([str(x) for x in list(extra_raw_ids) + raw_ids if str(x)])
        )
        unit.papers = list(
            dict.fromkeys([str(x) for x in list(extra_papers) + papers if str(x)])
        )
        if unit.evidence:
            unit.evidence_origin = EVIDENCE_SENTENCE
        elif unit.source_chunks:
            unit.evidence_origin = EVIDENCE_CHUNK_OCCURRENCE
        else:
            unit.evidence_origin = EVIDENCE_NONE
        return unit

    # --------------------------------------------------------------- summary
    def missing_summary_report(self) -> List[str]:
        """合并实体缺 canonical.summary 的实体名（默认无此约束）。"""
        return []

    def check_summaries(self) -> None:
        missing = self.missing_summary_report()
        if missing:
            raise MissingSummaryError(missing, graph=self.graph)

    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"graph": self.graph, "chunk_suffix": self.chunk_suffix}
        if self.chunk_store is not None and hasattr(self.chunk_store, "stats"):
            try:
                out["chunk_store"] = self.chunk_store.stats()
            except Exception:  # pragma: no cover - 诊断信息尽力而为
                pass
        out["warnings"] = list(self.warnings)
        out["missing_summary"] = len(self.missing_summary_report())
        return out

# ---------------------------------------------------------------- resolved

class ResolvedAdapter(BaseAdapter):
    """本系统 resolved 图谱（JSONL bundle / SQLite 派生索引）。

    summary 规则：``merged_from`` 非空的实体只允许用 ``canonical.summary``；
    缺 summary 默认抛 :class:`MissingSummaryError` 并列出数量，只有
    ``allow_missing_summary=True`` 才降级（标注 ``missing_summary``）。
    """

    graph = GRAPH_OURS
    chunk_suffix = CHUNK_SUFFIXES[GRAPH_OURS]

    def __init__(
        self,
        path: str | Path,
        chunk_dir: Optional[str | Path] = None,
        chunk_store: Any = None,
        max_chunks: int = 8,
        allow_missing_summary: bool = False,
        include_rejected: bool = False,
    ):
        super().__init__(chunk_dir=chunk_dir, chunk_store=chunk_store, max_chunks=max_chunks)
        from spacekg.kg.storage import load_resolved_kg

        self.path = Path(path)
        kg = load_resolved_kg(
            self.path,
            include_hyperedges=True,
            include_merged=True,
            include_rejected=include_rejected,
            active_only=True,
        )
        self.kg = kg
        self._entities: Dict[str, Dict[str, Any]] = {
            str(unit.get("id")): unit for unit in kg.get("entity_units") or []
        }
        self._raw_units: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for kind, key in (("entity", "entity_units"), ("relation", "relation_units"), ("hyperedge", "hyperedge_units")):
            for unit in kg.get(key) or []:
                self._raw_units[(kind, str(unit.get("id")))] = unit

        self._entity_ctx_cache: Dict[str, EntityContext] = {}
        self._missing_summary = sorted(
            str((unit.get("canonical") or {}).get("name") or unit.get("id"))
            for unit in kg.get("entity_units") or []
            if self._is_merged(unit) and not self._summary_of(unit)
        )
        self.allow_missing_summary = bool(allow_missing_summary)
        if self._missing_summary:
            message = (
                f"{self.graph}: {len(self._missing_summary)} 个合并实体缺少 "
                f"canonical.summary（例如 {', '.join(self._missing_summary[:5])}）"
            )
            if not self.allow_missing_summary:
                raise MissingSummaryError(self._missing_summary, graph=self.graph)
            self.warnings.append(message + "；已允许缺失，降级为 observed description")

    # ------------------------------------------------------------- summary
    @staticmethod
    def _is_merged(unit: Dict[str, Any]) -> bool:
        return bool(unit.get("merged_from"))

    @staticmethod
    def _summary_of(unit: Dict[str, Any]) -> str:
        return str(((unit.get("canonical") or {}).get("summary") or "")).strip()

    def missing_summary_report(self) -> List[str]:
        return list(self._missing_summary)

    # ------------------------------------------------------------- entities
    @staticmethod
    def _raw_kind(kind: str) -> str:
        return "relation" if kind == KIND_BINARY else "hyperedge"

    def _build_entity_context(
        self,
        entity_id: str,
        fallback_name: str = "",
        fallback_type: str = "",
    ) -> EntityContext:
        cached = self._entity_ctx_cache.get(entity_id)
        if cached is not None:
            return cached

        unit = self._entities.get(str(entity_id))
        if unit is None:
            ctx = EntityContext(
                name=fallback_name or str(entity_id),
                type=fallback_type,
                entity_id=str(entity_id),
                notes=["entity record missing from resolved graph"],
            )
            self._entity_ctx_cache[entity_id] = ctx
            return ctx

        canonical = unit.get("canonical") or {}
        identity = unit.get("identity") or {}
        merged = self._is_merged(unit)
        summary = self._summary_of(unit)
        description = str(canonical.get("description") or "").strip()

        if merged:
            if summary:
                descriptions = [summary]
                description_kind = "merged"
                missing = False
            else:  # 只可能在 allow_missing_summary=True 时走到这里
                descriptions = [description] if description else []
                description_kind = "observed" if description else ""
                missing = True
        else:
            descriptions = [description] if description else []
            description_kind = "observed" if description else ""
            missing = False

        ctx = EntityContext(
            name=str(canonical.get("name") or identity.get("name_key") or fallback_name),
            type=str(canonical.get("type") or identity.get("type") or fallback_type),
            aliases=[str(a) for a in _as_list(identity.get("aliases")) if str(a).strip()],
            descriptions=descriptions,
            description_kind=description_kind,
            missing_summary=missing,
            entity_id=str(entity_id),
        )
        self._entity_ctx_cache[entity_id] = ctx
        return ctx

    def entity_context(self, unit: EvalUnit) -> List[EntityContext]:
        raw = self._raw_units.get((self._raw_kind(unit.kind), unit.unit_id))
        if raw is None:
            return []
        if unit.kind == KIND_BINARY:
            pairs = [
                (raw.get("head_id"), raw.get("head_name"), raw.get("head_type")),
                (raw.get("tail_id"), raw.get("tail_name"), raw.get("tail_type")),
            ]
        else:
            pairs = [
                (member.get("entity_id"), member.get("entity_name"), member.get("type"))
                for member in raw.get("members") or []
            ]
        return [
            self._build_entity_context(str(entity_id or ""), str(name or ""), str(typ or ""))
            for entity_id, name, typ in pairs
        ]

    # ------------------------------------------------------------- units
    def _load(self, kind: str) -> List[EvalUnit]:
        keys = "relation_units" if kind == KIND_BINARY else "hyperedge_units"
        units: List[EvalUnit] = []
        for raw in self.kg.get(keys) or []:
            if str(raw.get("status") or "active") != "active":
                continue
            unit_id = str(raw.get("id"))
            canonical = raw.get("canonical") or {}
            source_files = raw.get("source_files") or []
            merged_from = raw.get("merged_from") or []
            if kind == KIND_BINARY:
                unit = EvalUnit(
                    graph=self.graph,
                    kind=KIND_BINARY,
                    unit_id=unit_id,
                    head=str(raw.get("head_name") or ""),
                    tail=str(raw.get("tail_name") or ""),
                    relation=str(raw.get("relation") or ""),
                    evidence=str(canonical.get("evidence") or ""),
                    source_chunks=self.source_chunks(source_files),
                    context_level=CONTEXT_FULL,
                )
            else:
                unit = EvalUnit(
                    graph=self.graph,
                    kind=KIND_HYPEREDGE,
                    unit_id=unit_id,
                    relation=str(
                        canonical.get("summary")
                        or canonical.get("description")
                        or raw.get("description")
                        or ""
                    ),
                    evidence=str(canonical.get("evidence") or ""),
                    source_chunks=self.source_chunks(source_files),
                    context_level=CONTEXT_FULL,
                )
            unit.entities = self.entity_context(unit)
            extra_raw = [str(item.get("raw_id")) for item in merged_from if item.get("raw_id")]
            self._finish(unit, source_files, extra_raw_ids=extra_raw)
            units.append(unit)
        units.sort(key=lambda u: u.unit_id)
        return units

# ------------------------------------------------------------- json baselines

class JsonBaselineAdapter(BaseAdapter):
    """KARMA / kg-gen / 单智能体：都是 ``kg_global*.json`` 三表结构。"""

    context_level = CONTEXT_FULL_NO_ALIASES
    evidence_field = "evidence_sentence"

    def __init__(
        self,
        path: str | Path,
        chunk_dir: Optional[str | Path] = None,
        chunk_store: Any = None,
        max_chunks: int = 8,
    ):
        super().__init__(chunk_dir=chunk_dir, chunk_store=chunk_store, max_chunks=max_chunks)
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"基线文件不是 JSON object: {self.path}")
        self.data = data
        self._raw_units: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._nodes_by_name: Dict[str, Dict[str, Any]] = {}
        self._nodes_by_lower: Dict[str, Dict[str, Any]] = {}
        for node in data.get("knowledge_nodes") or []:
            if not isinstance(node, dict):
                continue
            name = str(node.get("name") or "").strip()
            if not name:
                continue
            self._nodes_by_name.setdefault(name, node)
            self._nodes_by_lower.setdefault(name.lower(), node)

    def _node(self, name: str) -> Optional[Dict[str, Any]]:
        text = str(name or "").strip()
        if not text:
            return None
        return self._nodes_by_name.get(text) or self._nodes_by_lower.get(text.lower())

    def _node_context(self, name: str, type_hint: str = "") -> EntityContext:
        node = self._node(name)
        if node is None:
            return EntityContext(
                name=str(name or ""),
                type=str(type_hint or ""),
                notes=["entity record missing from this graph"],
            )
        typ = str(node.get("type") or type_hint or "")
        aliases = [str(a) for a in _as_list(node.get("original_names")) if str(a).strip()]
        description = str(node.get("description") or "").strip()
        descriptions = []
        description_kind = ""
        if description and self.context_level in (CONTEXT_FULL, CONTEXT_FULL_NO_ALIASES):
            descriptions = [description]
            description_kind = "observed"
        return EntityContext(
            name=str(node.get("name") or name),
            type=typ,
            aliases=aliases,
            descriptions=descriptions,
            description_kind=description_kind,
            entity_id=str(node.get("id") or ""),
        )

    def entity_context(self, unit: EvalUnit) -> List[EntityContext]:
        raw = self._raw_units.get((unit.kind, unit.unit_id))
        if raw is None:
            return []
        if unit.kind == KIND_BINARY:
            return [
                self._node_context(str(raw.get("head") or ""), str(raw.get("head_type") or "")),
                self._node_context(str(raw.get("tail") or ""), str(raw.get("tail_type") or "")),
            ]
        names = [str(x) for x in _as_list(raw.get("entities")) if str(x).strip()]
        types = [str(x) for x in _as_list(raw.get("entity_types"))]
        return [
            self._node_context(name, types[index] if index < len(types) else "")
            for index, name in enumerate(names)
        ]

    def _raw_id(self, raw: Dict[str, Any], kind: str) -> str:
        rid = str(raw.get("id") or "").strip()
        if rid:
            return rid
        if kind == KIND_BINARY:
            return f"binary::{raw.get('head')}::{raw.get('relation')}::{raw.get('tail')}"
        return f"hyperedge::{','.join(str(x) for x in _as_list(raw.get('entities')))}"

    def _load(self, kind: str) -> List[EvalUnit]:
        key = "binary_relations" if kind == KIND_BINARY else "hyperedges"
        units: List[EvalUnit] = []
        for raw in self.data.get(key) or []:
            if not isinstance(raw, dict):
                continue
            if raw.get("deleted"):
                continue
            unit_id = self._raw_id(raw, kind)
            self._raw_units[(kind, unit_id)] = raw
            source_files = raw.get("source_files") or []
            evidence = str(raw.get(self.evidence_field) or "").strip()
            if kind == KIND_BINARY:
                head = str(raw.get("head") or raw.get("head_name") or "").strip()
                tail = str(raw.get("tail") or raw.get("tail_name") or "").strip()
                if not head or not tail:
                    continue
                unit = EvalUnit(
                    graph=self.graph,
                    kind=KIND_BINARY,
                    unit_id=unit_id,
                    head=head,
                    tail=tail,
                    relation=str(raw.get("relation") or "").strip(),
                    evidence=evidence,
                    source_chunks=self.source_chunks(source_files),
                    context_level=self.context_level,
                )
            else:
                member_names: List[str] = []
                for member in _as_list(raw.get("entities") or raw.get("members")):
                    name = (
                        member.get("name")
                        if isinstance(member, dict)
                        else member
                    )
                    if str(name or "").strip():
                        member_names.append(str(name).strip())
                if len(member_names) < 2:
                    continue
                unit = EvalUnit(
                    graph=self.graph,
                    kind=KIND_HYPEREDGE,
                    unit_id=unit_id,
                    relation=str(raw.get("description") or "").strip(),
                    evidence=evidence,
                    source_chunks=self.source_chunks(source_files),
                    context_level=self.context_level,
                )
            unit.entities = self.entity_context(unit)
            self._finish(unit, source_files, extra_raw_ids=[unit_id])
            units.append(unit)
        units.sort(key=lambda u: u.unit_id)
        return units

class KarmaAdapter(JsonBaselineAdapter):
    """KARMA：知识节点有类型与 original_names 别名、无描述；无超边（0 条）。"""

    graph = GRAPH_KARMA
    chunk_suffix = CHUNK_SUFFIXES[GRAPH_KARMA]
    context_level = CONTEXT_TYPE_ALIAS_ONLY

class KgGenAdapter(JsonBaselineAdapter):
    """kg-gen：关系无 evidence_sentence、类型全为占位 Other、实体无描述无别名。

    来源块原文直接充当 passage（``evidence_origin="chunk_occurrence"``）。
    """

    graph = GRAPH_KGGEN
    chunk_suffix = CHUNK_SUFFIXES[GRAPH_KGGEN]
    context_level = CONTEXT_NAMES_TYPES_ONLY

class SingleAgentAdapter(JsonBaselineAdapter):
    """单智能体：实体有描述、无别名；关系有 evidence_sentence；有超边。"""

    graph = GRAPH_SINGLE_AGENT
    chunk_suffix = CHUNK_SUFFIXES[GRAPH_SINGLE_AGENT]
    context_level = CONTEXT_FULL_NO_ALIASES

class HyperGraphRAGAdapter(BaseAdapter):
    """HyperGraphRAG 索引：graphml（实体 + 超边 + 成员边）+ 原文分块。

    该索引只有超边、没有独立的二元边，因此 ``binary`` 单元为空。
    超边的 ``description`` 是原文中的一句 n 元陈述，members 为同句实体。
    """

    graph = GRAPH_HYPERGRAPHRAG
    chunk_suffix = "hypergraphrag"

    def __init__(self, index_dir, *, chunk_dir=None, chunk_store=None, max_chunks=8, **kwargs):
        super().__init__(chunk_dir=chunk_dir, chunk_store=chunk_store, max_chunks=max_chunks)
        self.index_dir = Path(index_dir)
        chunks_path = self.index_dir / "kv_store_text_chunks.json"
        self._chunks = json.loads(chunks_path.read_text(encoding="utf-8")) if chunks_path.exists() else {}
        self._nodes = {}
        self._members = {}
        self._parse_graph()

    def _parse_graph(self) -> None:
        import xml.etree.ElementTree as ET
        from collections import defaultdict

        graphml = self.index_dir / "graph_chunk_entity_relation.graphml"
        if not graphml.exists():
            return
        ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
        members = defaultdict(list)
        for event, elem in ET.iterparse(graphml, events=("end",)):
            tag = elem.tag.split("}")[-1]
            if tag == "node":
                rid = elem.get("id")
                role = desc = etype = src = None
                for d in elem.findall("g:data", ns):
                    key = d.get("key")
                    if key == "d0":
                        role = d.text
                    elif key == "d4":
                        desc = d.text
                    elif key == "d3":
                        etype = d.text
                    elif key == "d2":
                        src = d.text
                self._nodes[rid] = {"role": role, "desc": desc, "type": etype, "src": src}
                elem.clear()
            elif tag == "edge":
                s_, t_ = elem.get("source"), elem.get("target")
                rs = self._nodes.get(s_, {}).get("role")
                rt = self._nodes.get(t_, {}).get("role")
                if rs == "hyperedge" and rt != "hyperedge":
                    members[s_].append(t_)
                elif rt == "hyperedge" and rs != "hyperedge":
                    members[t_].append(s_)
                elem.clear()
        self._members = dict(members)

    @staticmethod
    def _clean(text: str) -> str:
        value = str(text or "")
        if value.startswith("<hyperedge>"):
            value = value[len("<hyperedge>"):]
        return value.strip().strip('"').strip()

    def _chunk_objects(self, src: str):
        out = []
        for cid in str(src or "").split("<SEP>"):
            cid = cid.strip()
            if not cid or cid not in self._chunks:
                continue
            row = self._chunks[cid]
            out.append(
                SourceChunk(
                    source_file=str(row.get("full_doc_id") or cid),
                    chunk_id=int(row.get("chunk_order_index") or 0),
                    text=str(row.get("content") or ""),
                    paper_id=str(row.get("full_doc_id") or ""),
                )
            )
        return out

    def _load(self, kind: str):
        if kind != KIND_HYPEREDGE:
            return []
        out = []
        for hid, info in self._nodes.items():
            if info.get("role") != "hyperedge":
                continue
            desc = self._clean(hid)
            member_ids = self._members.get(hid) or []
            entities = []
            for mid in member_ids:
                meta = self._nodes.get(mid, {})
                name = self._clean(mid)
                entities.append(
                    EntityContext(
                        name=name,
                        type=str(meta.get("type") or ""),
                        descriptions=[str(meta.get("desc"))] if meta.get("desc") else [],
                        description_kind="observed",
                        entity_id=name,
                    )
                )
            chunks = self._chunk_objects(str(info.get("src") or ""))
            papers = sorted({c.paper_id for c in chunks if c.paper_id})
            out.append(
                EvalUnit(
                    graph=self.graph,
                    kind=KIND_HYPEREDGE,
                    unit_id=hashlib.sha1(hid.encode("utf-8")).hexdigest()[:16],
                    relation=desc,
                    entities=entities,
                    evidence=desc,
                    source_chunks=chunks,
                    raw_ids=[str(info.get("src") or "")],
                    papers=papers,
                    context_level=CONTEXT_FULL,
                    evidence_origin=EVIDENCE_CHUNK_OCCURRENCE,
                )
            )
        return out

    def missing_summary_report(self):
        return {}

_ADAPTERS = {
    GRAPH_OURS: ResolvedAdapter,
    GRAPH_KARMA: KarmaAdapter,
    GRAPH_KGGEN: KgGenAdapter,
    GRAPH_SINGLE_AGENT: SingleAgentAdapter,
    GRAPH_HYPERGRAPHRAG: HyperGraphRAGAdapter,
}

def build_adapter(
    graph: str,
    path: Optional[str | Path] = None,
    *,
    chunk_dir: Optional[str | Path] = None,
    chunk_store: Any = None,
    max_chunks: int = 8,
    allow_missing_summary: bool = False,
) -> BaseAdapter:
    """按图名构造适配器；``path`` 为空时用默认路径。"""
    if graph not in _ADAPTERS:
        raise ValueError(f"未知图谱: {graph!r}（可选 {', '.join(_ADAPTERS)}）")
    target = Path(path) if path else DEFAULT_PATHS[graph]
    kwargs = dict(
        chunk_dir=chunk_dir,
        chunk_store=chunk_store,
        max_chunks=max_chunks,
    )
    if graph == GRAPH_OURS:
        return ResolvedAdapter(
            target, allow_missing_summary=allow_missing_summary, **kwargs
        )
    return _ADAPTERS[graph](target, **kwargs)

def build_all_adapters(
    paths: Optional[Dict[str, str | Path]] = None,
    graphs: Sequence[str] = GRAPHS,
    *,
    chunk_dir: Optional[str | Path] = None,
    chunk_store: Any = None,
    max_chunks: int = 8,
    allow_missing_summary: bool = False,
) -> Dict[str, BaseAdapter]:
    """构造选中的图适配器；``chunk_store`` 仅供测试注入。"""
    out: Dict[str, BaseAdapter] = {}
    for graph in graphs:
        out[graph] = build_adapter(
            graph,
            (paths or {}).get(graph),
            chunk_dir=chunk_dir,
            chunk_store=chunk_store,
            max_chunks=max_chunks,
            allow_missing_summary=allow_missing_summary,
        )
    return out

__all__ = [
    "BaseAdapter",
    "CHUNK_SUFFIXES",
    "DEFAULT_CHUNK_DIR",
    "DEFAULT_PATHS",
    "JsonBaselineAdapter",
    "HyperGraphRAGAdapter",
    "KarmaAdapter",
    "KgGenAdapter",
    "MissingSummaryError",
    "ResolvedAdapter",
    "SingleAgentAdapter",
    "build_adapter",
    "build_all_adapters",
    "chunk_refs",
    "file_stem",
    "provenance",
]