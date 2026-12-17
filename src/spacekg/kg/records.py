"""逐篇 raw 记录模型与指纹工具。定义 PaperRecord、部分产物原因和文件哈希。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

SCHEMA_VERSION = "kgnext.paper/1"

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

@dataclass
class PaperRecord:
    source_file: str
    source_sha256: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    entities: List[Dict[str, Any]] = field(default_factory=list)
    binary_relations: List[Dict[str, Any]] = field(default_factory=list)
    hyperedges: List[Dict[str, Any]] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)
    quality_summary: Dict[str, Any] = field(default_factory=dict)
    stage_log: List[Dict[str, Any]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_io(cls, io: Any, source_file: str, source_sha256: str) -> "PaperRecord":
        entities = [e.to_dict() for e in (io.entities or [])]
        for e in entities:
            if not e.get("normalized_name"):
                e["normalized_name"] = e.get("name", "")
            if not e.get("normalized_id"):
                e["normalized_id"] = "N/A"
            props = e.setdefault("properties", {})
            props.setdefault("normalization_status", "pending")
        expansions = (io.metadata or {}).get("alias_expansions") or {}
        if expansions:
            by_full = {str(v).strip().lower(): k for k, v in expansions.items()}
            for e in entities:
                acronym = by_full.get(str(e.get("name") or "").strip().lower())
                if not acronym:
                    continue
                names = e.setdefault("original_names", [])
                if acronym not in names:
                    names.append(acronym)
                e.setdefault("properties", {}).setdefault("abbreviation", acronym)
        binary = [
            b.to_dict() for b in (io.aligned_binary or io.binary_relations or [])
        ]
        hyper = [
            h.to_dict() for h in (io.aligned_hyperedges or io.hyperedges or [])
        ]
        return cls(
            source_file=source_file,
            source_sha256=source_sha256,
            metadata=dict(io.metadata or {}),
            entities=entities,
            binary_relations=binary,
            hyperedges=hyper,
            statistics={
                "total_entities": len(entities),
                "total_binary_relations": len(binary),
                "total_hyperedges": len(hyper),
                "processing_time_seconds": round(float(getattr(io, "processing_time", 0.0)), 3),
                "iteration_count": int(getattr(io, "iteration_count", 0)),
                "mode": (io.metadata or {}).get("mode", "unknown"),
                "total_tokens": int(getattr(io, "total_tokens", 0)),
            },
            quality_summary=io.compute_quality_summary()
            if hasattr(io, "compute_quality_summary")
            else {},
            stage_log=list(getattr(io, "agent_log", []) or []),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PaperRecord":
        return cls(
            source_file=data["source_file"],
            source_sha256=data.get("source_sha256", ""),
            metadata=data.get("metadata") or {},
            entities=data.get("entities") or [],
            binary_relations=data.get("binary_relations") or [],
            hyperedges=data.get("hyperedges") or [],
            statistics=data.get("statistics") or {},
            quality_summary=data.get("quality_summary") or {},
            stage_log=data.get("stage_log") or [],
            schema_version=data.get("schema_version", SCHEMA_VERSION),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PaperRecord":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        tmp.replace(path)

def record_partial_reasons(record: "PaperRecord") -> List[str]:
    """一条"完成"的 raw 记录里是否仍有丢失的抽取内容。

    Resume decisions use both the input hash and the build fingerprint, so a paper that lost a chunk during a transient failure is not silently counted as complete.
    """
    meta = record.metadata or {}
    reasons: List[str] = []
    if meta.get("entity_extraction_failed_chunks"):
        reasons.append("entity_chunks")
    if (meta.get("relation_extraction_stats") or {}).get("failed_chunk_ids"):
        reasons.append("relation_chunks")
    if int(meta.get("summarizer_missing") or 0):
        reasons.append("summaries")
    if int(meta.get("chunker_failed_batches") or 0):
        reasons.append("chunker")
    if int(meta.get("chunker_truncated_segments") or 0):
        reasons.append("chunker_truncated")
    if int(meta.get("chunker_padded_scores") or 0):
        reasons.append("chunker_padded")
    if meta.get("chunk_truncated"):
        reasons.append("chunk_truncated")
    if meta.get("ingestion_clean_fallback"):
        reasons.append("clean_fallback")
    if meta.get("ingestion_abbrev_fallback"):
        reasons.append("abbrev_fallback")
    for reason in (record.statistics or {}).get("partial_reasons") or []:
        if reason not in reasons:
            reasons.append(str(reason))
    return reasons
