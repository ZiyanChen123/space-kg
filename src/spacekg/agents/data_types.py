from spacekg.paths import ROOT  # noqa: E402
"""知识图谱数据结构与来源规范化。定义实体、二元关系、超边、中间产物和进度对象，并统一 source_files 读写。"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Iterable
from uuid import uuid4

from .text_clean import sanitize_surface_name

MAX_SOURCE_ENTRIES = 64

MAX_CHUNK_IDS_PER_FILE = 256

PROVENANCE_SCHEMA_VERSION = "nested-v1"

PIPELINE_VERSION = "2.1.0"

_REVISION_CACHE: Optional[str] = None

def code_revision() -> str:
    """当前代码版本 = git 短 sha（工作区有改动则加 ``-dirty``），拿不到就 ``unknown``。

    只在写戳记时调用（有缓存），所以不需要担心 import 期开销。
    """
    global _REVISION_CACHE
    if _REVISION_CACHE is not None:
        return _REVISION_CACHE
    revision = "unknown"
    try:
        import subprocess
        from pathlib import Path

        repo = ROOT  # noqa: E402
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=str(repo),
        )
        if sha.returncode == 0 and sha.stdout.strip():
            revision = sha.stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=str(repo),
            )
            if status.returncode == 0 and status.stdout.strip():
                revision += "-dirty"
    except Exception:
        revision = "unknown"
    _REVISION_CACHE = revision
    return revision

def _coerce_chunk_ids(values: Any) -> List[int]:
    out: List[int] = []
    for v in values or []:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return sorted(set(out))[:MAX_CHUNK_IDS_PER_FILE]

def normalize_source_files(entries: Optional[Iterable[Any]]) -> List[Dict[str, Any]]:
    """规范化来源为 ``[{"file", "chunk_ids"}]``；只接受这一种嵌套形态。"""
    out: List[Dict[str, Any]] = []
    index: Dict[str, int] = {}

    def _add(f: str, ids: Any) -> None:
        f = str(f or "")
        cids = _coerce_chunk_ids(ids)
        if not f and not cids:
            return
        if f and f in index:
            slot = out[index[f]]
            slot["chunk_ids"] = _coerce_chunk_ids(slot["chunk_ids"] + cids)
            return
        if f:
            index[f] = len(out)
        out.append({"file": f, "chunk_ids": cids})

    for e in entries or []:
        if not isinstance(e, dict):
            continue
        _add(e.get("file"), e.get("chunk_ids"))
    return out[:MAX_SOURCE_ENTRIES]

def get_source_entries(item: Any) -> List[Dict[str, Any]]:
    """读取知识单元（对象或 dict）的 ``source_files`` 配对。"""
    if isinstance(item, dict):
        return normalize_source_files(item.get("source_files"))
    return normalize_source_files(getattr(item, "source_files", None))

def set_source_entries(item: Any, entries: Optional[Iterable[Any]]) -> None:
    """写回规范化的 ``source_files``；dict 和对象都只保留这一种来源字段。"""
    norm = normalize_source_files(entries)

    if isinstance(item, dict):
        item["source_files"] = norm
        return

    try:
        item.source_files = norm
    except Exception:
        return

def merge_source_entries(a: Any, b: Any) -> List[Dict[str, Any]]:
    """合并两个知识单元的来源，**保持 (文件, 分块索引) 配对**。"""
    return normalize_source_files(list(get_source_entries(a)) + list(get_source_entries(b)))

def merge_into(existing: Any, incoming: Any) -> None:
    """把 incoming 的来源并入 existing（原地修改）。"""
    set_source_entries(existing, merge_source_entries(existing, incoming))

EVIDENCE_MAX_ITEMS = 5

def merge_evidence_text(existing: Any, incoming: Any, max_items: int = EVIDENCE_MAX_ITEMS) -> str:
    """合并证据句：按 ``"; "`` 拆分、去重、保序，最多保留 ``max_items`` 条。"""
    parts: List[str] = []
    seen = set()
    for block in (existing, incoming):
        for part in str(block or "").split(";"):
            text = part.strip()
            if text and text not in seen:
                seen.add(text)
                parts.append(text)
    return "; ".join(parts[:max_items])

def source_file_names(item: Any) -> List[str]:
    """只取来源文件名列表（需要字符串列表的场景用这个）。"""
    return [e["file"] for e in get_source_entries(item) if e.get("file")]

def source_chunk_ids(item: Any) -> List[int]:
    """所有来源文件的 chunk 索引并集（仅用于统计；配对请用 get_source_entries）。"""
    out: List[int] = []
    for e in get_source_entries(item):
        out.extend(e.get("chunk_ids") or [])
    return sorted(set(out))

def keep_after_dropping_chunks(item: Any, chunk_ids: Iterable[int]) -> bool:
    """块级重抽取前，从条目的来源里剔除被重抽的 chunk。

    返回 ``True`` 表示条目仍有其它来源，应保留；``False`` 表示它只来自被重抽的
    块，应该随旧结果一起丢弃。来源无法归属到 chunk 的条目保守保留——宁可多留一次
    证据，也不在重抽时静默丢掉跨块实体。
    """
    drop = {int(x) for x in chunk_ids}
    entries = get_source_entries(item)
    if not entries:
        return True
    kept: List[Dict[str, Any]] = []
    for entry in entries:
        ids = list(entry.get("chunk_ids") or [])
        if not ids:
            kept.append(entry)
            continue
        remaining = [i for i in ids if int(i) not in drop]
        if remaining:
            kept.append({**entry, "chunk_ids": remaining})
    if not kept:
        return False
    set_source_entries(item, kept)
    return True

def _sync_sources(obj: Any) -> None:
    """dataclass 的 __post_init__ 钩子：把来源统一成新形态并同步内存字段。"""
    entries = get_source_entries(obj)
    set_source_entries(obj, entries)

@dataclass
class QualityScore:
    confidence: float = 0.0
    clarity: float = 0.0
    source: str = "unknown"
    has_confidence: bool = False
    has_clarity: bool = False

    def aggregated(self, weights: Dict[str, float] = None) -> float:
        """两维加权分：judgement（存为 confidence）与 clarity。"""
        w = weights or {}
        wj = float(w.get("confidence", w.get("judgement", 0.5)))
        wc = float(w.get("clarity", 0.5))
        total = wj + wc
        if total <= 0:
            wj = wc = 0.5
            total = 1.0
        return (wj * self.confidence + wc * self.clarity) / total

    def is_complete(self) -> bool:
        return self.has_confidence and self.has_clarity

    def to_dict(self) -> Dict:
        return {
            "confidence": self.confidence,
            "clarity": self.clarity,
            "source": self.source,
            "is_complete": self.is_complete(),
        }

def _canonical_entity_type(value: str) -> str:
    """把实体类型收敛到配置里的合法类型键（未知 → 兜底类别 ``Other``）。

    **这里是全流程唯一的类型出口**：``KGEntity`` / ``Hyperedge`` 无论由哪个 agent
    构造、还是从磁盘 ``from_dict`` 读回来，落到的都是这个函数，所以体系外的类型
    （``TIME_POINT``、``MeasurementMethod``、``organic_substrate`` …）不可能再漏进 KG。

    两条防御：
    - 惰性 import ``agent.config``：data_types 是纯数据模块，不该在导入期就去读
      pipeline.yaml（也避免 import 顺序上的纠缠）。
    - 配置里**一个类型都没加载出来**时原样返回：那种情况（例如从别的 CWD 跑脚本、
      pipeline.yaml 不在）下把 12 类全打成 ``Other`` 是灾难，宁可不动。
    """
    if not value:
        return value
    try:
        from .config import get_config

        cfg = get_config()
        if not cfg.entity_definitions:
            return value
        return cfg.canonical_entity_type(value)
    except Exception:
        return value

@dataclass
class KGEntity:
    entity_id: str = ""
    name: str = ""
    entity_type: str = "Unknown"
    description: str = ""
    normalized_id: str = "N/A"
    normalized_name: str = ""
    quality: QualityScore = field(default_factory=QualityScore)
    evidence_sentence: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    original_names: List[str] = field(default_factory=list)
    corrected: bool = False
    correction_attempts: int = 0
    source_files: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        _sync_sources(self)
        self.name = sanitize_surface_name(self.name)
        self.normalized_name = sanitize_surface_name(self.normalized_name)
        self.original_names = [sanitize_surface_name(n) for n in self.original_names]
        self.entity_type = _canonical_entity_type(self.entity_type)

    def to_dict(self) -> Dict:
        return {
            "id": self.entity_id,
            "name": self.name,
            "type": self.entity_type,
            "description": self.description,
            "normalized_id": self.normalized_id,
            "normalized_name": self.normalized_name,
            "quality": self.quality.to_dict(),
            "evidence_sentence": self.evidence_sentence,
            "source_files": self.source_files,
            "original_names": self.original_names,
            "properties": self.properties,
            "corrected": self.corrected,
            "correction_attempts": self.correction_attempts,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "KGEntity":
        _quality_fields = {"confidence", "clarity", "source", "has_confidence", "has_clarity"}
        q = {k: v for k, v in (data.get("quality") or {}).items() if k in _quality_fields}
        quality = QualityScore(**q)
        return cls(
            entity_id=data.get("id", ""),
            name=data.get("name", ""),
            entity_type=data.get("type", "Unknown"),
            description=data.get("description", ""),
            normalized_id=data.get("normalized_id", "N/A"),
            normalized_name=data.get("normalized_name", ""),
            quality=quality,
            evidence_sentence=data.get("evidence_sentence", ""),
            source_files=normalize_source_files(data.get("source_files")),
            properties=data.get("properties", {}),
            original_names=data.get("original_names", []),
            corrected=data.get("corrected", False),
            correction_attempts=data.get("correction_attempts", 0),
        )

@dataclass
class BinaryRelation:
    id: str = field(default_factory=lambda: uuid4().hex)
    head: str = ""
    relation: str = ""
    tail: str = ""
    confidence: float = 0.0
    clarity: float = 0.0
    source: str = "unknown"
    evidence_sentence: str = ""
    head_type: str = ""
    tail_type: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    has_confidence: bool = False
    has_clarity: bool = False
    corrected: bool = False
    correction_attempts: int = 0
    deleted: bool = False
    source_files: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        _sync_sources(self)
        self.head = sanitize_surface_name(self.head)
        self.tail = sanitize_surface_name(self.tail)
        self.relation = sanitize_surface_name(self.relation)

    def is_complete(self) -> bool:
        return self.has_confidence and self.has_clarity

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "head": self.head,
            "relation": self.relation,
            "tail": self.tail,
            "confidence": self.confidence,
            "clarity": self.clarity,
            "source": self.source,
            "evidence_sentence": self.evidence_sentence,
            "head_type": self.head_type,
            "tail_type": self.tail_type,
            "properties": self.properties,
            "type": "binary",
            "is_complete": self.is_complete(),
            "source_files": self.source_files,
            "corrected": self.corrected,
            "correction_attempts": self.correction_attempts,
            "deleted": self.deleted,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "BinaryRelation":
        return cls(
            id=data.get("id", uuid4().hex),
            head=data.get("head", ""),
            relation=data.get("relation", ""),
            tail=data.get("tail", ""),
            confidence=data.get("confidence", 0.0),
            clarity=data.get("clarity", 0.0),
            source=data.get("source", "unknown"),
            evidence_sentence=data.get("evidence_sentence", ""),
            head_type=data.get("head_type", ""),
            tail_type=data.get("tail_type", ""),
            properties=data.get("properties", {}),
            has_confidence=data.get("has_confidence", False),
            has_clarity=data.get("has_clarity", False),
            source_files=normalize_source_files(data.get("source_files")),
            corrected=data.get("corrected", False),
            correction_attempts=data.get("correction_attempts", 0),
            deleted=data.get("deleted", False),
        )

@dataclass
class Hyperedge:
    id: str = field(default_factory=lambda: uuid4().hex)
    entities: List[str] = field(default_factory=list)
    entity_types: List[str] = field(default_factory=list)
    description: str = ""
    confidence: float = 0.0
    clarity: float = 0.0
    source: str = "unknown"
    evidence_sentence: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    has_confidence: bool = False
    has_clarity: bool = False
    corrected: bool = False
    correction_attempts: int = 0
    deleted: bool = False
    source_files: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        _sync_sources(self)
        self.entities = [sanitize_surface_name(e) for e in self.entities]
        self.entity_types = [_canonical_entity_type(t) for t in self.entity_types]

    def is_complete(self) -> bool:
        return self.has_confidence and self.has_clarity

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "entities": self.entities,
            "entity_types": self.entity_types,
            "description": self.description,
            "confidence": self.confidence,
            "clarity": self.clarity,
            "source": self.source,
            "evidence_sentence": self.evidence_sentence,
            "properties": self.properties,
            "type": "hyperedge",
            "is_complete": self.is_complete(),
            "source_files": self.source_files,
            "corrected": self.corrected,
            "correction_attempts": self.correction_attempts,
            "deleted": self.deleted,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Hyperedge":
        return cls(
            id=data.get("id", uuid4().hex),
            entities=data.get("entities", []),
            entity_types=data.get("entity_types", []),
            description=data.get("description", ""),
            confidence=data.get("confidence", 0.0),
            clarity=data.get("clarity", 0.0),
            source=data.get("source", "unknown"),
            evidence_sentence=data.get("evidence_sentence", ""),
            properties=data.get("properties", {}),
            has_confidence=data.get("has_confidence", False),
            has_clarity=data.get("has_clarity", False),
            source_files=normalize_source_files(data.get("source_files")),
            corrected=data.get("corrected", False),
            correction_attempts=data.get("correction_attempts", 0),
            deleted=data.get("deleted", False),
        )

@dataclass
class ChunkProgress:
    chunk_index: int
    status: str
    entity_count: int = 0
    relation_count: int = 0
    hyperedge_count: int = 0
    error: Optional[str] = None
    retry_count: int = 0

    def to_dict(self) -> Dict:
        return {
            "chunk_index": self.chunk_index,
            "status": self.status,
            "entity_count": self.entity_count,
            "relation_count": self.relation_count,
            "hyperedge_count": self.hyperedge_count,
            "error": self.error,
            "retry_count": self.retry_count,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "ChunkProgress":
        return cls(**data)

@dataclass
class PaperProgress:
    paper_id: str
    source_file: str
    total_chunks: int = 0
    chunks: List[ChunkProgress] = field(default_factory=list)
    completed_at: Optional[str] = None
    failed_chunks: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "paper_id": self.paper_id,
            "source_file": self.source_file,
            "total_chunks": self.total_chunks,
            "chunks": [c.to_dict() for c in self.chunks],
            "completed_at": self.completed_at,
            "failed_chunks": self.failed_chunks,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "PaperProgress":
        chunks = [ChunkProgress.from_dict(c) for c in data.get("chunks", [])]
        return cls(
            paper_id=data.get("paper_id", ""),
            source_file=data.get("source_file", ""),
            total_chunks=data.get("total_chunks", 0),
            chunks=chunks,
            completed_at=data.get("completed_at"),
            failed_chunks=data.get("failed_chunks", []),
        )

    def get_success_count(self) -> int:
        return sum(1 for c in self.chunks if c.status == "success")

    def is_complete(self) -> bool:
        return self.get_success_count() == self.total_chunks and self.total_chunks > 0

@dataclass
class IntermediateOutput:
    raw_text: str = ""
    source_file: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    segments: List[Dict] = field(default_factory=list)
    relevant_segments: List[Dict] = field(default_factory=list)
    summaries: List[Dict] = field(default_factory=list)
    annotated_segments: List[Dict] = field(default_factory=list)
    entities: List[KGEntity] = field(default_factory=list)
    normalized_entities: List[KGEntity] = field(default_factory=list)
    binary_relations: List[BinaryRelation] = field(default_factory=list)
    hyperedges: List[Hyperedge] = field(default_factory=list)
    aligned_binary: List[BinaryRelation] = field(default_factory=list)
    aligned_hyperedges: List[Hyperedge] = field(default_factory=list)
    final_binary: Optional[List[BinaryRelation]] = None
    final_hyperedges: Optional[List[Hyperedge]] = None
    deduplication_map: Dict[str, str] = field(default_factory=dict)
    processing_time: float = 0.0
    agent_log: List[Dict] = field(default_factory=list)
    iteration_count: int = 0
    feedback_history: List[Dict] = field(default_factory=list)
    paper_progress: Optional[PaperProgress] = None
    total_tokens: int = 0
    chunk_quality: Dict[int, Dict[str, float]] = field(default_factory=dict)

    def add_agent_log(self, agent_name: str, status: str, elapsed: float, metrics: Dict = None):
        metrics = metrics or {}
        self.agent_log.append(
            {"agent": agent_name, "status": status, "elapsed_seconds": elapsed, "metrics": metrics}
        )

    @property
    def all_binary(self) -> List[BinaryRelation]:
        if self.final_binary is not None:
            return self.final_binary
        return self.aligned_binary or self.binary_relations

    @property
    def all_hyperedges(self) -> List[Hyperedge]:
        if self.final_hyperedges is not None:
            return self.final_hyperedges
        return self.aligned_hyperedges or self.hyperedges

    def get_text_sources(self, use_summary: bool = True) -> List[Dict]:
        if use_summary:
            if self.summaries:
                return self.summaries
            if self.annotated_segments:
                return self.annotated_segments
            if self.relevant_segments:
                return self.relevant_segments
            if self.segments:
                return self.segments
        else:
            if self.annotated_segments:
                return self.annotated_segments
            if self.summaries:
                return self.summaries
            if self.relevant_segments:
                return self.relevant_segments
            if self.segments:
                return self.segments
        return []

    def compute_quality_summary(self) -> Dict:
        summary = {
            "entity_count": len(self.entities),
            "binary_count": len(self.all_binary),
            "hyperedge_count": len(self.all_hyperedges),
            "entity_avg_quality": 0.0,
            "binary_avg_quality": 0.0,
            "hyperedge_avg_quality": 0.0,
            "binary_complete_count": 0,
            "hyperedge_complete_count": 0,
        }
        if self.entities:
            qs = [e.quality.aggregated() for e in self.entities if hasattr(e, "quality")]
            summary["entity_avg_quality"] = sum(qs) / len(qs) if qs else 0

        binary = self.all_binary
        if binary:
            qs = [QualityScore(b.confidence, b.clarity).aggregated() for b in binary]
            summary["binary_avg_quality"] = sum(qs) / len(qs) if qs else 0
            summary["binary_complete_count"] = sum(1 for b in binary if b.is_complete())

        hyperedges = self.all_hyperedges
        if hyperedges:
            qs = [QualityScore(h.confidence, h.clarity).aggregated() for h in hyperedges]
            summary["hyperedge_avg_quality"] = sum(qs) / len(qs) if qs else 0
            summary["hyperedge_complete_count"] = sum(1 for h in hyperedges if h.is_complete())

        return summary

    def to_dict(self) -> Dict:
        return {
            "source_file": self.source_file,
            "metadata": self.metadata,
            "segments_count": len(self.segments),
            "relevant_segments_count": len(self.relevant_segments),
            "summaries_count": len(self.summaries),
            "entities_count": len(self.entities),
            "normalized_entities_count": len(self.normalized_entities),
            "binary_count": len(self.all_binary),
            "hyperedge_count": len(self.all_hyperedges),
            "processing_time": self.processing_time,
            "agent_log": self.agent_log,
            "iteration_count": self.iteration_count,
            "feedback_count": len(self.feedback_history),
            "quality_summary": self.compute_quality_summary(),
            "total_tokens": self.total_tokens,
            "entities": [e.to_dict() for e in self.entities],
            "normalized_entities": [e.to_dict() for e in self.normalized_entities],
            "binary_relations": [b.to_dict() for b in self.all_binary],
            "hyperedges": [h.to_dict() for h in self.all_hyperedges],
            "paper_progress": self.paper_progress.to_dict() if self.paper_progress else None,
            "chunk_quality": self.chunk_quality,
        }
