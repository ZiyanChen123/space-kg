"""resolved-graph 契约的纯函数与结构工具：稳定 ID、observation 构造、来源聚合与 JSONL/manifest。"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

from spacekg.agents.config import entity_compare_key, normalize_entity_type
from spacekg.agents.entity_identity import normalize_identity_text

SCHEMA_VERSION = "kgnext.resolved/2026-11"
CONTRACT = "resolved-graph"

STATUS_ACTIVE = "active"
STATUS_MERGED = "merged"
STATUS_REJECTED = "rejected_by_conflict"
STATUS_DEGENERATE = "degenerate"
STATUS_ARCHIVED = "archived"
STATUS_PRUNED = "pruned"

VERDICT_RANK = {
    "correct": 5,
    "partially_correct": 4,
    "partially-correct": 4,
    "uncertain": 3,
    "incorrect": 2,
    "unrated": 1,
    "": 1,
}
SOURCE_RANK = {
    "full_text": 4,
    "fulltext": 4,
    "abstract": 3,
    "summary": 2,
    "metadata": 1,
    "unknown": 0,
    "": 0,
}

QUALITY_WEIGHTS = {"confidence": 0.6, "clarity": 0.4}

MERGE_SIMILARITY_THRESHOLD = 0.75

def sha16(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]

def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def canonical_type(value: Any) -> str:
    return normalize_entity_type(str(value or "")) or "Other"

def name_key(name: Any) -> str:
    return entity_compare_key(str(name or ""))

def normalize_source_file(path: Any) -> str:
    """把集群绝对路径归一化为仓库相对路径，保留原值到 file_original。"""
    raw = str(path or "").replace("\\", "/")
    marker = "/data/raw/md/"
    if marker in raw:
        return "data/raw/md/" + raw.split(marker, 1)[1]
    if raw.startswith("data/raw/md/"):
        return raw
    return raw

def source_file_entries(raw_unit: Dict[str, Any]) -> List[Dict[str, Any]]:
    """读取 raw 单元的 source_files，返回 ``[{file, chunk_ids}]``（不丢任何 chunk）。"""
    out: List[Dict[str, Any]] = []
    for entry in raw_unit.get("source_files") or []:
        if not isinstance(entry, dict):
            continue
        file = normalize_source_file(entry.get("file"))
        ids = []
        for value in entry.get("chunk_ids") or []:
            try:
                ids.append(int(value))
            except (TypeError, ValueError):
                continue
        if file or ids:
            out.append({"file": file, "file_original": str(entry.get("file") or ""), "chunk_ids": sorted(set(ids))})
    if not out:
        out.append({"file": "", "file_original": "", "chunk_ids": []})
    return out

def chunk_ids_of(raw_unit: Dict[str, Any]) -> List[int]:
    ids: List[int] = []
    for entry in source_file_entries(raw_unit):
        ids.extend(entry["chunk_ids"])
    return sorted(set(ids))

def quality_view(raw_quality: Optional[Dict[str, Any]], properties: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """把 raw quality 与 properties 中的评估字段合成一个可排序视图（原始字段另存）。"""
    q = raw_quality or {}
    p = properties or {}
    try:
        confidence = float(q.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    try:
        clarity = float(q.get("clarity") or 0.0)
    except (TypeError, ValueError):
        clarity = 0.0
    verdict = str(p.get("verdict") or q.get("verdict") or "unrated").strip().lower()
    verdict_rank = VERDICT_RANK.get(verdict, 1)
    source = str(p.get("evidence_source") or q.get("source") or "unknown").strip().lower()
    source_rank = SOURCE_RANK.get(source, 0)
    score = round(
        QUALITY_WEIGHTS["confidence"] * confidence + QUALITY_WEIGHTS["clarity"] * clarity,
        4,
    )
    return {
        "confidence": confidence,
        "clarity": clarity,
        "verdict": verdict,
        "verdict_rank": verdict_rank,
        "score": score,
        "source": source,
        "source_rank": source_rank,
        "rating_samples": p.get("rating_samples"),
        "verdict_reason": p.get("verdict_reason"),
        "score_source": p.get("score_source"),
        "is_complete": q.get("is_complete"),
    }

def sort_key(
    quality: Dict[str, Any],
    file: str,
    chunk_id: Optional[int],
    raw_id: str,
) -> List[Any]:
    """quality 降序；file/chunk/raw_id 升序，保证确定性。"""
    return [
        -int(quality.get("verdict_rank") or 1),
        -float(quality.get("score") or 0.0),
        -float(quality.get("confidence") or 0.0),
        -float(quality.get("clarity") or 0.0),
        -int(quality.get("source_rank") or 0),
        str(file or ""),
        int(chunk_id) if chunk_id is not None else -1,
        str(raw_id or ""),
    ]

def observation_id(raw_kind: str, raw_id: str, file: str, chunk_id: Optional[int]) -> str:
    return "obs_" + sha16(f"{raw_kind}|{raw_id}|{file}|{chunk_id}")

def make_observation(
    *,
    raw_kind: str,
    raw_id: str,
    raw_path: str,
    paper_id: str,
    paper_sha256: str,
    raw_unit: Dict[str, Any],
    name: str,
    description: str,
    evidence: str,
    properties: Optional[Dict[str, Any]] = None,
    normalization: Optional[Dict[str, Any]] = None,
    extraction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    entries = source_file_entries(raw_unit)
    primary = entries[0]
    chunk_ids = sorted({cid for e in entries for cid in e["chunk_ids"]})
    primary_chunk = primary["chunk_ids"][0] if primary["chunk_ids"] else None
    props = dict(properties or {})
    quality = quality_view(raw_unit.get("quality") or {}, props)
    obs = {
        "observation_id": observation_id(raw_kind, raw_id, primary["file"], primary_chunk),
        "raw_kind": raw_kind,
        "raw_id": raw_id,
        "raw_path": raw_path,
        "paper_id": paper_id,
        "paper_sha256": paper_sha256,
        "file": primary["file"],
        "file_original": primary["file_original"],
        "chunk_ids": chunk_ids,
        "primary_chunk_id": primary_chunk,
        "extra_sources": entries[1:] if len(entries) > 1 else [],
        "name": str(name or "").strip(),
        "description": str(description or "").strip(),
        "evidence": str(evidence or "").strip(),
        "quality": quality,
        "quality_raw": dict(raw_unit.get("quality") or {}),
        "properties": props,
        "normalization": normalization or {},
        "extraction": extraction or {},
        "sort_key": sort_key(quality, primary["file"], primary_chunk, raw_id),
    }
    return obs

def make_entity_observation(
    *,
    raw: Dict[str, Any],
    raw_path: str,
    paper_id: str,
    paper_sha256: str,
    normalization: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return make_observation(
        raw_kind="entity",
        raw_id=str(raw.get("id") or ""),
        raw_path=raw_path,
        paper_id=paper_id,
        paper_sha256=paper_sha256,
        raw_unit=raw,
        name=raw.get("name", ""),
        description=raw.get("description", ""),
        evidence=raw.get("evidence_sentence", ""),
        properties=raw.get("properties") or {},
        normalization=normalization,
        extraction={
            "entity_type": raw.get("type", "Other"),
            "corrected": bool(raw.get("corrected")),
            "correction_attempts": int(raw.get("correction_attempts") or 0),
            "original_names": list(raw.get("original_names") or []),
        },
    )

def make_relation_observation(
    *,
    raw: Dict[str, Any],
    raw_path: str,
    paper_id: str,
    paper_sha256: str,
    head_raw_id: str,
    tail_raw_id: str,
) -> Dict[str, Any]:
    return make_observation(
        raw_kind="relation",
        raw_id=str(raw.get("id") or ""),
        raw_path=raw_path,
        paper_id=paper_id,
        paper_sha256=paper_sha256,
        raw_unit=raw,
        name=str(raw.get("relation") or ""),
        description="",
        evidence=raw.get("evidence_sentence", ""),
        properties=raw.get("properties") or {},
        extraction={
            "head": raw.get("head", ""),
            "tail": raw.get("tail", ""),
            "head_raw_id": head_raw_id,
            "tail_raw_id": tail_raw_id,
            "head_type": raw.get("head_type", ""),
            "tail_type": raw.get("tail_type", ""),
            "relation": raw.get("relation", ""),
            "source": raw.get("source", ""),
        },
    )

def make_hyperedge_observation(
    *,
    raw: Dict[str, Any],
    raw_path: str,
    paper_id: str,
    paper_sha256: str,
    member_raw_ids: Sequence[str],
) -> Dict[str, Any]:
    return make_observation(
        raw_kind="hyperedge",
        raw_id=str(raw.get("id") or ""),
        raw_path=raw_path,
        paper_id=paper_id,
        paper_sha256=paper_sha256,
        raw_unit=raw,
        name=str(raw.get("description") or ""),
        description=str(raw.get("description") or ""),
        evidence=raw.get("evidence_sentence", ""),
        properties=raw.get("properties") or {},
        extraction={
            "entities": list(raw.get("entities") or []),
            "entity_types": list(raw.get("entity_types") or []),
            "member_raw_ids": list(member_raw_ids),
            "source": raw.get("source", ""),
        },
    )

def entity_identity(
    *,
    name: str,
    entity_type: str,
    normalized_id: str = "",
    normalized_name: str = "",
) -> Dict[str, Any]:
    """返回 entity 的 identity + 稳定 id。

    身份基数固定为 ``name|归一化 name|type``：同一桶在不同批次、不同描述下都得到
    同一个 id。本体标识只作为属性随 identity 落账，不参与 id 生成——同一本体标识的
    合并由去重层完成（``dedup.merge_ontology_groups``）。
    """
    etype = canonical_type(entity_type)
    nid = str(normalized_id or "").strip()
    return {
        "name_key": name_key(name),
        "type": etype,
        "normalized_id": "" if nid == "N/A" else nid,
        "normalized_name": str(normalized_name or ""),
        "basis": "name_type_exact",
        "identity_key": f"name|{name_key(name)}|{etype}",
    }

def entity_id_from_identity(identity: Dict[str, Any]) -> str:
    return "ent_" + sha16(str(identity.get("identity_key") or ""))

def relation_identity(
    *,
    head_id: str,
    tail_id: str,
    relation: str,
    qualifiers: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rel_key = normalize_identity_text(relation)
    q = qualifiers or {}
    qualifier_key = "|".join(f"{k}={q[k]}" for k in sorted(q) if q[k] not in (None, "", [], {}))
    key = f"rel|{head_id}|{rel_key}|{tail_id}"
    if qualifier_key:
        key += f"|{qualifier_key}"
    return {"relation_key": rel_key, "qualifier_key": qualifier_key, "identity_key": key}

def relation_id_from_identity(identity: Dict[str, Any]) -> str:
    return "rel_" + sha16(str(identity.get("identity_key") or ""))

def hyperedge_identity(
    *,
    member_ids: Sequence[str],
    description: str,
    roles: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    desc_key = sha16(normalize_identity_text(description))
    role_key = "|".join(str(r or "") for r in (roles or []))
    key = f"hyp|{'|'.join(sorted(str(m) for m in member_ids))}|{desc_key}"
    if role_key.strip("|"):
        key += f"|roles|{sha16(role_key)}"
    return {"description_key": desc_key, "role_key": role_key, "identity_key": key}

def hyperedge_id_from_identity(identity: Dict[str, Any]) -> str:
    return "hyp_" + sha16(str(identity.get("identity_key") or ""))

def content_version(payload: Dict[str, Any]) -> str:
    """内容版本：只对语义内容哈希，排除日志/时间/版本字段。"""
    semantic = {
        "identity": payload.get("identity"),
        "canonical": payload.get("canonical"),
        "source_files": payload.get("source_files"),
        "observations": payload.get("observations"),
        "merged_from": payload.get("merged_from"),
        "members": payload.get("members"),
        "arity_before": payload.get("arity_before"),
        "arity_after": payload.get("arity_after"),
    }
    return sha16(canonical_json(semantic))

def merge_id(kind: str, target_id: str, member_ids: Sequence[str], policy: str) -> str:
    return "mrg_" + sha16(f"{kind}|{target_id}|{'|'.join(sorted(str(m) for m in member_ids))}|{policy}")

def candidate_id(kind: str, left: str, right: str, method: str) -> str:
    return "mcd_" + sha16(f"{kind}|{left}|{right}|{method}")

def build_source_files(observations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按 file -> chunk 聚合 observation；每个 chunk 下保留 observation_id 引用。

    document form 导出时把引用替换为完整 observation；index form 保留引用。
    """
    by_file: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for obs in observations:
        file = str(obs.get("file") or "")
        cid = obs.get("primary_chunk_id")
        by_file[file][int(cid) if cid is not None else -1].append(obs)

    out: List[Tuple[float, Dict[str, Any]]] = []
    for file, chunks in by_file.items():
        chunk_rows = []
        for cid, rows in chunks.items():
            rows = sorted(rows, key=lambda o: tuple(o.get("sort_key") or [0]))
            chunk_rows.append(
                {
                    "chunk_id": cid if cid >= 0 else None,
                    "observations": [o["observation_id"] for o in rows],
                }
            )
        chunk_rows.sort(
            key=lambda c: (
                -max(
                    float(o.get("quality", {}).get("score") or 0)
                    for o in chunks.get(c["chunk_id"] if c["chunk_id"] is not None else -1, [])
                ),
                c["chunk_id"] if c["chunk_id"] is not None else -1,
            )
        )
        sample = next(iter(chunks.values()))[0] if chunks else {}
        best_score = max(
            float(o.get("quality", {}).get("score") or 0)
            for rows in chunks.values()
            for o in rows
        )
        out.append(
            (
                best_score,
                {
                    "file": file,
                    "file_original": sample.get("file_original", ""),
                    "paper_id": sample.get("paper_id", ""),
                    "paper_sha256": sample.get("paper_sha256", ""),
                    "chunks": chunk_rows,
                },
            )
        )
    out.sort(key=lambda pair: (-pair[0], pair[1]["file"]))
    return [entry for _, entry in out]

def flatten_source_files(source_files: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """给旧读取方：``[{file, chunk_ids}]``。"""
    out = []
    for entry in source_files or []:
        ids = []
        for chunk in entry.get("chunks") or []:
            cid = chunk.get("chunk_id")
            if cid is not None:
                ids.append(int(cid))
        out.append({"file": entry.get("file", ""), "chunk_ids": sorted(set(ids))})
    return out

def embed_observations(
    source_files: Sequence[Dict[str, Any]],
    observations: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """把 source_files 里的 observation_id 引用替换为完整 observation 对象（document form）。"""
    by_id = {o["observation_id"]: o for o in observations}
    out = []
    for entry in source_files or []:
        new_entry = dict(entry)
        new_chunks = []
        for chunk in entry.get("chunks") or []:
            observations_out = []
            for oid in chunk.get("observations") or []:
                obs = by_id.get(oid)
                if obs:
                    observations_out.append(obs)
            new_chunk = dict(chunk)
            new_chunk["observations"] = observations_out
            new_chunks.append(new_chunk)
        new_entry["chunks"] = new_chunks
        out.append(new_entry)
    return out

def unembed_observations(source_files: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """index form：把完整 observation 对象替换为 observation_id。"""
    out = []
    for entry in source_files or []:
        new_entry = dict(entry)
        new_chunks = []
        for chunk in entry.get("chunks") or []:
            ids = []
            for obs in chunk.get("observations") or []:
                if isinstance(obs, dict):
                    ids.append(obs.get("observation_id"))
                elif isinstance(obs, str):
                    ids.append(obs)
            new_chunk = dict(chunk)
            new_chunk["observations"] = [x for x in ids if x]
            new_chunks.append(new_chunk)
        new_entry["chunks"] = new_chunks
        out.append(new_entry)
    return out

def collect_observations(unit: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for entry in unit.get("source_files") or []:
        for chunk in entry.get("chunks") or []:
            for obs in chunk.get("observations") or []:
                if isinstance(obs, dict):
                    rows.append(obs)
    return rows

def unit_to_legacy_entity(unit: Dict[str, Any]) -> Dict[str, Any]:
    canonical = unit.get("canonical") or {}
    identity = unit.get("identity") or {}
    source_files = flatten_source_files(unit.get("source_files") or [])
    aliases = list(identity.get("aliases") or [])
    return {
        "id": unit.get("id"),
        "name": canonical.get("name") or identity.get("name_key") or "",
        "type": canonical.get("type") or identity.get("type") or "Other",
        "description": canonical.get("description") or "",
        "summary": canonical.get("summary") or "",
        "evidence": canonical.get("evidence") or "",
        "normalized_name": identity.get("normalized_name") or canonical.get("name") or "",
        "normalized_id": identity.get("normalized_id") or "N/A",
        "aliases": aliases,
        "source_files": source_files,
        "quality": canonical.get("quality") or {},
        "properties": unit.get("properties") or {},
        "observations": unit.get("observations") or [],
        "merged_from": unit.get("merged_from") or [],
        "merge_candidates": unit.get("merge_candidates") or [],
        "status": unit.get("status", STATUS_ACTIVE),
        "version": unit.get("version"),
        "cui": (unit.get("normalization") or {}).get("cui", ""),
    }

def unit_to_legacy_relation(unit: Dict[str, Any]) -> Dict[str, Any]:
    canonical = unit.get("canonical") or {}
    return {
        "id": unit.get("id"),
        "head": unit.get("head_name", ""),
        "relation": unit.get("relation", ""),
        "tail": unit.get("tail_name", ""),
        "head_id": unit.get("head_id", ""),
        "tail_id": unit.get("tail_id", ""),
        "head_type": unit.get("head_type", ""),
        "tail_type": unit.get("tail_type", ""),
        "evidence": canonical.get("evidence") or "",
        "confidence": (canonical.get("quality") or {}).get("confidence"),
        "clarity": (canonical.get("quality") or {}).get("clarity"),
        "source_files": flatten_source_files(unit.get("source_files") or []),
        "properties": unit.get("properties") or {},
        "quality": canonical.get("quality") or {},
        "observations": unit.get("observations") or [],
        "merged_from": unit.get("merged_from") or [],
        "status": unit.get("status", STATUS_ACTIVE),
        "version": unit.get("version"),
    }

def unit_to_legacy_hyperedge(unit: Dict[str, Any]) -> Dict[str, Any]:
    canonical = unit.get("canonical") or {}
    members = unit.get("members") or []
    return {
        "id": unit.get("id"),
        "entities": [m.get("entity_name", "") for m in members],
        "entity_ids": [m.get("entity_id", "") for m in members],
        "description": canonical.get("description") or unit.get("description") or "",
        "evidence": canonical.get("evidence") or "",
        "confidence": (canonical.get("quality") or {}).get("confidence"),
        "clarity": (canonical.get("quality") or {}).get("clarity"),
        "source_files": flatten_source_files(unit.get("source_files") or []),
        "properties": unit.get("properties") or {},
        "quality": canonical.get("quality") or {},
        "observations": unit.get("observations") or [],
        "merged_from": unit.get("merged_from") or [],
        "status": unit.get("status", STATUS_ACTIVE),
        "version": unit.get("version"),
        "arity_before": unit.get("arity_before"),
        "arity_after": unit.get("arity_after"),
    }

def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")

__all__ = [
    "SCHEMA_VERSION",
    "CONTRACT",
    "STATUS_ACTIVE",
    "STATUS_MERGED",
    "STATUS_REJECTED",
    "STATUS_DEGENERATE",
    "STATUS_ARCHIVED",
    "STATUS_PRUNED",
    "QUALITY_WEIGHTS",
    "MERGE_SIMILARITY_THRESHOLD",
    "sha16",
    "canonical_json",
    "canonical_type",
    "name_key",
    "normalize_source_file",
    "source_file_entries",
    "chunk_ids_of",
    "quality_view",
    "sort_key",
    "observation_id",
    "make_observation",
    "make_entity_observation",
    "make_relation_observation",
    "make_hyperedge_observation",
    "entity_identity",
    "entity_id_from_identity",
    "relation_identity",
    "relation_id_from_identity",
    "hyperedge_identity",
    "hyperedge_id_from_identity",
    "content_version",
    "merge_id",
    "candidate_id",
    "build_source_files",
    "flatten_source_files",
    "embed_observations",
    "unembed_observations",
    "collect_observations",
    "unit_to_legacy_entity",
    "unit_to_legacy_relation",
    "unit_to_legacy_hyperedge",
    "now_iso",
]
