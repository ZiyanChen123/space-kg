from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Iterable
from uuid import uuid4


# 来源信息（source_files）—— 规范化后的唯一来源字段。
# 知识单元来自哪个文献的哪个分块，本质是 (文件, 分块索引) 一组**配对**：
#
#     "source_files": [{"file": "data/raw/md/xxx.md", "chunk_ids": [1, 3]}, ...]
#
# 旧字段 source_file / source_chunk_ids / source_chunks / provenance 只读兼容，写出时
# 一律只写上面这一种。放在 data_types 而不是独立模块：agent 包导入子模块时会先执行
# 整包导入，独立模块会引入循环导入。

MAX_SOURCE_ENTRIES = 64

#: 单个条目里 chunk 索引的数量上限（防止跨文档合并后无界增长）
MAX_CHUNK_IDS_PER_FILE = 256

#: 来源字段的 schema 版本号：写进 KG 的 ``metadata.provenance_schema``。
#: 读取方（审计脚本 / 前端 / 导入器）用它判断文件是不是嵌套形态。
PROVENANCE_SCHEMA_VERSION = "nested-v1"

#: 流水线版本号：写进 KG 的 ``metadata.properties.pipeline_version``。
#: 只要影响"全局拼装"结果的实现变了就 +1，便于打开文件就知道是哪版代码产出的。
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

        repo = Path(__file__).resolve().parent.parent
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


def _as_file_list(value: Any) -> List[str]:
    """把任意形态的"文件列表"拍平成字符串列表（兼容嵌套条目）。"""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, dict):
        f = value.get("file") or value.get("path") or value.get("source_file")
        return [str(f)] if f else []
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        for v in value:
            out.extend(_as_file_list(v))
        # 去重保序
        seen = set()
        return [f for f in out if not (f in seen or seen.add(f))]
    return []


def normalize_source_files(entries: Optional[Iterable[Any]]) -> List[Dict[str, Any]]:
    """把**任意历史形态**的来源信息规范化为 ``[{"file", "chunk_ids"}]``。

    接受的输入：新形态 ``[{"file": f, "chunk_ids": [..]}]``；旧 ``provenance`` 形态
    ``[{"source_file": f, "source_chunk_ids": [..]}]``；旧扁平 ``source_files`` 字符串
    列表（此时 chunk_ids 需要靠单独字段补充）；单值字符串。
    """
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
        if isinstance(e, dict):
            f = (
                e.get("file")
                or e.get("path")
                or e.get("source_file")
                or e.get("source_files")
                or ""
            )
            if isinstance(f, (list, tuple)):
                f = f[0] if f else ""
            ids = e.get("chunk_ids") or e.get("chunks") or e.get("source_chunk_ids") or []
            _add(str(f), ids)
        elif isinstance(e, str):
            _add(e, [])
    return out[:MAX_SOURCE_ENTRIES]


def get_source_entries(item: Any) -> List[Dict[str, Any]]:
    """读取知识单元（对象或 dict）的来源配对。

    这是**所有读取方的统一入口**。优先新字段 ``source_files``（嵌套）；否则
    从旧字段尽力重建（``provenance`` → ``source_file`` + ``source_chunk_ids``）。
    """
    if isinstance(item, dict):
        entries = normalize_source_files(item.get("source_files"))
        if entries:
            if _has_nested_chunks(item.get("source_files")):
                return entries
            # 旧扁平 source_files：chunk_ids 只能归给唯一文件；多文件时无法配对，
            # 单独留一条无文件记录以免丢信息。
            legacy_ids = _coerce_chunk_ids(item.get("source_chunk_ids"))
            if legacy_ids:
                if len(entries) == 1:
                    entries[0]["chunk_ids"] = _coerce_chunk_ids(
                        entries[0]["chunk_ids"] + legacy_ids
                    )
                else:
                    entries.append({"file": "", "chunk_ids": legacy_ids})
            return entries
        prov = normalize_source_files(item.get("provenance"))
        if prov:
            return prov
        single = item.get("source_file")
        ids = _coerce_chunk_ids(item.get("source_chunk_ids"))
        if single:
            return [{"file": str(single), "chunk_ids": ids}]
        return [{"file": "", "chunk_ids": ids}] if ids else []

    entries = normalize_source_files(getattr(item, "source_files", None))
    if entries and _has_nested_chunks(getattr(item, "source_files", None)):
        return entries
    prov = normalize_source_files(getattr(item, "provenance", None))
    if prov:
        return prov
    single = getattr(item, "source_file", None)
    ids = _coerce_chunk_ids(getattr(item, "source_chunk_ids", None))
    if entries:
        if ids:
            if len(entries) == 1:
                entries[0]["chunk_ids"] = _coerce_chunk_ids(entries[0]["chunk_ids"] + ids)
            else:
                entries.append({"file": "", "chunk_ids": ids})
        return entries
    if single:
        return [{"file": str(single), "chunk_ids": ids}]
    return [{"file": "", "chunk_ids": ids}] if ids else []


def _has_nested_chunks(value: Any) -> bool:
    """输入是否已经是"条目里自带 chunk_ids"的新形态。"""
    if not isinstance(value, (list, tuple)) or not value:
        return False
    first = value[0]
    return isinstance(first, dict) and ("chunk_ids" in first or "chunks" in first)


def set_source_entries(item: Any, entries: Optional[Iterable[Any]]) -> None:
    """写回来源（对象或 dict）。

    - dict：只写规范化的 ``source_files``，并**删除**所有历史字段；
    - 对象：同步 ``source_files``(嵌套) 与内存字段 ``source_file``/``source_chunk_ids``。
    """
    norm = normalize_source_files(entries)

    if isinstance(item, dict):
        item["source_files"] = norm
        for legacy in ("source_file", "source_chunk_ids", "source_chunks", "provenance"):
            item.pop(legacy, None)
        return

    try:
        item.source_files = norm
    except Exception:
        return
    files = [e["file"] for e in norm if e.get("file")]
    all_ids: List[int] = []
    for e in norm:
        all_ids.extend(e.get("chunk_ids") or [])
    try:
        item.source_file = files[0] if files else None
        item.source_chunk_ids = sorted(set(all_ids))
    except Exception:
        pass


def merge_source_entries(a: Any, b: Any) -> List[Dict[str, Any]]:
    """合并两个知识单元的来源，**保持 (文件, 分块索引) 配对**。"""
    return normalize_source_files(list(get_source_entries(a)) + list(get_source_entries(b)))


def merge_into(existing: Any, incoming: Any) -> None:
    """把 incoming 的来源并入 existing（原地修改）。"""
    set_source_entries(existing, merge_source_entries(existing, incoming))


def source_file_names(item: Any) -> List[str]:
    """只取来源文件名列表（需要字符串列表的场景用这个）。"""
    return [e["file"] for e in get_source_entries(item) if e.get("file")]


def source_chunk_ids(item: Any) -> List[int]:
    """所有来源文件的 chunk 索引并集（仅用于统计；配对请用 get_source_entries）。"""
    out: List[int] = []
    for e in get_source_entries(item):
        out.extend(e.get("chunk_ids") or [])
    return sorted(set(out))


def source_is_ambiguous(item: Any) -> bool:
    """来源是否无法唯一配对（存在没有归属文件的 chunk 索引）。"""
    entries = get_source_entries(item)
    if any(not e.get("file") and e.get("chunk_ids") for e in entries):
        return True
    return len([e for e in entries if e.get("file")]) > 1 and any(
        not e.get("chunk_ids") for e in entries if e.get("file")
    )


def _sync_sources(obj: Any) -> None:
    """dataclass 的 __post_init__ 钩子：把来源统一成新形态并同步内存字段。"""
    entries = get_source_entries(obj)
    set_source_entries(obj, entries)


def _legacy_source_entries(data: Dict) -> List[Dict[str, Any]]:
    """从任意历史形态的 dict 中提取规范化的来源（委托 :func:`get_source_entries`）。"""
    return get_source_entries(data or {})


@dataclass
class QualityScore:
    confidence: float = 0.0
    clarity: float = 0.0
    relevance: float = 0.0
    source: str = "unknown"
    has_confidence: bool = False
    has_clarity: bool = False
    has_relevance: bool = False

    def aggregated(self, weights: Dict[str, float] = None) -> float:
        if weights is None:
            weights = {"confidence": 0.333, "clarity": 0.333, "relevance": 0.333}
        return (
            weights.get("confidence", 0.333) * self.confidence
            + weights.get("clarity", 0.333) * self.clarity
            + weights.get("relevance", 0.333) * self.relevance
        )

    def is_complete(self) -> bool:
        return self.has_confidence and self.has_clarity and self.has_relevance

    def to_dict(self) -> Dict:
        return {
            "confidence": self.confidence,
            "clarity": self.clarity,
            "relevance": self.relevance,
            "source": self.source,
            "has_confidence": self.has_confidence,
            "has_clarity": self.has_clarity,
            "has_relevance": self.has_relevance,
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
    except Exception:  # noqa: BLE001 - 类型收敛不该成为新的崩溃点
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
    source_file: Optional[str] = None
    source_chunk_ids: List[int] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)
    original_names: List[str] = field(default_factory=list)
    corrected: bool = False
    correction_attempts: int = 0
    #: 规范化来源：[{"file": ..., "chunk_ids": [...]}, ...]（唯一的来源字段）
    source_files: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        _sync_sources(self)
        # 类型出口：构造点（抽取 / 修正 / 去重 / 归一化 / from_dict）一律过一遍收敛，
        # 越界类型在进入内存对象时就变成 Other，不再依赖各个调用方自觉校验。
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
        _quality_fields = {
            "confidence",
            "clarity",
            "relevance",
            "source",
            "has_confidence",
            "has_clarity",
            "has_relevance",
        }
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
            source_files=_legacy_source_entries(data),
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
    relevance: float = 0.0
    source: str = "unknown"
    evidence_sentence: str = ""
    head_type: str = ""
    tail_type: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    has_confidence: bool = False
    has_clarity: bool = False
    has_relevance: bool = False
    source_file: Optional[str] = None
    source_chunk_ids: List[int] = field(default_factory=list)
    corrected: bool = False
    correction_attempts: int = 0
    deleted: bool = False
    source_files: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        _sync_sources(self)

    def is_complete(self) -> bool:
        return self.has_confidence and self.has_clarity and self.has_relevance

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "head": self.head,
            "relation": self.relation,
            "tail": self.tail,
            "confidence": self.confidence,
            "clarity": self.clarity,
            "relevance": self.relevance,
            "source": self.source,
            "evidence_sentence": self.evidence_sentence,
            "head_type": self.head_type,
            "tail_type": self.tail_type,
            "properties": self.properties,
            "type": "binary",
            "has_confidence": self.has_confidence,
            "has_clarity": self.has_clarity,
            "has_relevance": self.has_relevance,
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
            relevance=data.get("relevance", 0.0),
            source=data.get("source", "unknown"),
            evidence_sentence=data.get("evidence_sentence", ""),
            head_type=data.get("head_type", ""),
            tail_type=data.get("tail_type", ""),
            properties=data.get("properties", {}),
            has_confidence=data.get("has_confidence", False),
            has_clarity=data.get("has_clarity", False),
            has_relevance=data.get("has_relevance", False),
            source_files=_legacy_source_entries(data),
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
    relevance: float = 0.0
    source: str = "unknown"
    evidence_sentence: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    has_confidence: bool = False
    has_clarity: bool = False
    has_relevance: bool = False
    source_file: Optional[str] = None
    source_chunk_ids: List[int] = field(default_factory=list)
    corrected: bool = False
    correction_attempts: int = 0
    deleted: bool = False
    source_files: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        _sync_sources(self)
        # 超边的 entity_types 与 entities 一一对应，同样在这里收敛；
        # 列表长度保持不变（缺项由上游补，这里不做对齐猜测）。
        self.entity_types = [_canonical_entity_type(t) for t in self.entity_types]

    def is_complete(self) -> bool:
        return self.has_confidence and self.has_clarity and self.has_relevance

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "entities": self.entities,
            "entity_types": self.entity_types,
            "description": self.description,
            "confidence": self.confidence,
            "clarity": self.clarity,
            "relevance": self.relevance,
            "source": self.source,
            "evidence_sentence": self.evidence_sentence,
            "properties": self.properties,
            "type": "hyperedge",
            "has_confidence": self.has_confidence,
            "has_clarity": self.has_clarity,
            "has_relevance": self.has_relevance,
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
            relevance=data.get("relevance", 0.0),
            source=data.get("source", "unknown"),
            evidence_sentence=data.get("evidence_sentence", ""),
            properties=data.get("properties", {}),
            has_confidence=data.get("has_confidence", False),
            has_clarity=data.get("has_clarity", False),
            has_relevance=data.get("has_relevance", False),
            source_files=_legacy_source_entries(data),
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

    def get_failed_indices(self) -> List[int]:
        return [c.chunk_index for c in self.chunks if c.status == "failed"]

    def get_pending_indices(self) -> List[int]:
        return [c.chunk_index for c in self.chunks if c.status == "pending"]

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
    final_binary: List[BinaryRelation] = field(default_factory=list)
    final_hyperedges: List[Hyperedge] = field(default_factory=list)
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
        return self.final_binary or self.aligned_binary or self.binary_relations

    @property
    def all_hyperedges(self) -> List[Hyperedge]:
        return self.final_hyperedges or self.aligned_hyperedges or self.hyperedges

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

    def get_entities_by_chunk(self, chunk_index: int) -> List[KGEntity]:
        entities = self.normalized_entities or self.entities
        return [e for e in entities if chunk_index in source_chunk_ids(e)]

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
            qs = [(b.confidence + b.clarity + b.relevance) / 3 for b in binary]
            summary["binary_avg_quality"] = sum(qs) / len(qs) if qs else 0
            summary["binary_complete_count"] = sum(1 for b in binary if b.is_complete())

        hyperedges = self.all_hyperedges
        if hyperedges:
            qs = [(h.confidence + h.clarity + h.relevance) / 3 for h in hyperedges]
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
