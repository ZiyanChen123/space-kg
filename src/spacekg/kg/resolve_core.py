"""resolved-graph 构建：raw 单元 → observation → canonical 单元，合并全部留痕、可回滚。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from spacekg.agents.config import normalize_entity_type

from . import contracts as C
from .records import PaperRecord
from .storage import RawStore, get_llm_factory, resolve_path, write_json
from .resolved_store import ResolvedBundleStore

logger = logging.getLogger("kgnext.resolve_core")

def _key(value: Any) -> str:
    return str(value or "").strip().lower()

ANCHOR_DEGREE = 16

def neighbour_index(
    edges: Iterable[Tuple[str, str]],
    *,
    anchor_degree: int = ANCHOR_DEGREE,
) -> Tuple[Dict[str, set], set]:
    """由 ``(head_id, tail_id)`` 边构造一跳邻居表与锚点集合。"""
    neighbours: Dict[str, set] = defaultdict(set)
    degree: Dict[str, int] = defaultdict(int)
    for head, tail in edges:
        if not head or not tail or head == tail:
            continue
        neighbours[head].add(tail)
        neighbours[tail].add(head)
        degree[head] += 1
        degree[tail] += 1
    anchors = {node for node, value in degree.items() if value >= anchor_degree}
    return dict(neighbours), anchors

def _rel_path(path: Any) -> str:
    p = Path(str(path or ""))
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return p.as_posix()

def _paper_info(record: PaperRecord) -> Dict[str, str]:
    metadata = record.metadata or {}
    stem = Path(str(record.source_file or "")).stem
    paper_id = str(metadata.get("doi") or metadata.get("llm_doi") or metadata.get("paper_id") or stem)
    return {
        "paper_id": paper_id,
        "paper_stem": stem,
        "paper_sha256": str(record.source_sha256 or ""),
        "source_file": str(record.source_file or ""),
    }

def _unique_id(raw_id: str, used: set, kind: str) -> str:
    raw_id = str(raw_id or "").strip()
    if raw_id and raw_id not in used:
        used.add(raw_id)
        return raw_id
    base = raw_id or f"{kind}_missing"
    index = 2
    while f"{base}#{index}" in used:
        index += 1
    out = f"{base}#{index}"
    used.add(out)
    return out

def _entity_type(value: Any) -> str:
    return normalize_entity_type(str(value or "")) or "Other"

def _best_observation(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(rows)
    rows.sort(key=lambda o: tuple(o.get("sort_key") or [0]))
    if not rows:
        raise ValueError("empty observation cluster")
    for index, row in enumerate(rows):
        if str(row.get("description") or "").strip() or str(row.get("evidence") or "").strip():
            return {**row, "_selection_rank": index}
    return {**rows[0], "_selection_rank": 0}

def _quality_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    qualities = [o.get("quality") or {} for o in rows]
    if not qualities:
        return {"observations": 0}
    scores = [float(q.get("score") or 0.0) for q in qualities]
    confs = [float(q.get("confidence") or 0.0) for q in qualities]
    clars = [float(q.get("clarity") or 0.0) for q in qualities]
    verdicts = Counter(str(q.get("verdict") or "unrated") for q in qualities)
    best = min(rows, key=lambda o: tuple(o.get("sort_key") or [0]))
    return {
        "observations": len(rows),
        "best": best.get("quality") or {},
        "mean": {
            "confidence": round(sum(confs) / len(confs), 4),
            "clarity": round(sum(clars) / len(clars), 4),
            "score": round(sum(scores) / len(scores), 4),
        },
        "verdict_counts": dict(verdicts),
        "sort_key": ["verdict_rank", "score", "confidence", "clarity", "source_rank", "file", "chunk_id", "raw_id"],
    }

def _provenance(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    papers = sorted({str(o.get("paper_id") or "") for o in rows if o.get("paper_id")})
    files = sorted({str(o.get("file") or "") for o in rows if o.get("file")})
    chunk_ids = sorted({int(c) for o in rows for c in (o.get("chunk_ids") or [])})
    return {"papers": papers, "files": files, "chunk_ids": chunk_ids}

class _UnionFind:
    def __init__(self):
        self.parent: Dict[str, str] = {}

    def add(self, value: str) -> None:
        self.parent.setdefault(value, value)

    def find(self, value: str) -> str:
        self.add(value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            nxt = self.parent[value]
            self.parent[value] = root
            value = nxt
        return root

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[rb] = ra
        return True

    def groups(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = defaultdict(list)
        for value in list(self.parent):
            out[self.find(value)].append(value)
        return dict(out)

def _load_raw(raw_dir: str | Path, only_papers: Optional[set] = None) -> Dict[str, Any]:
    raw_store = RawStore(raw_dir)
    records = list(raw_store.iter_records())
    if only_papers is not None:
        records = [
            record
            for record in records
            if Path(str(record.source_file or "")).stem in only_papers
        ]
    if not records:
        raise RuntimeError(f"no raw records in {raw_dir}")

    raw_entities: List[Dict[str, Any]] = []
    raw_relations: List[Dict[str, Any]] = []
    raw_hyperedges: List[Dict[str, Any]] = []
    raw_units: List[Dict[str, Any]] = []
    paper_entity_by_name: Dict[Tuple[str, str, str], str] = {}
    paper_entity_unique_by_name: Dict[Tuple[str, str], str] = {}
    used = {"entity": set(), "relation": set(), "hyperedge": set()}
    raw_rel = _rel_path(raw_dir)

    for record in records:
        info = _paper_info(record)
        stem = info["paper_stem"]
        paper_id_map: Dict[str, str] = {}
        paper_entities = []
        for index, entity in enumerate(record.entities or []):
            original_id = str(entity.get("id") or "").strip()
            raw_id = _unique_id(original_id, used["entity"], "ent")
            if original_id:
                paper_id_map[original_id] = raw_id
            raw_path = f"{raw_rel}/{stem}.json#/entities/{index}"
            obs = C.make_entity_observation(
                raw={**entity, "id": raw_id},
                raw_path=raw_path,
                paper_id=info["paper_id"],
                paper_sha256=info["paper_sha256"],
                normalization=None,
            )
            row = {
                "raw": {**entity, "id": raw_id},
                "raw_id": raw_id,
                "raw_path": raw_path,
                **info,
                "paper_stem": stem,
                "obs": obs,
            }
            paper_entities.append(row)
            raw_entities.append(row)
            raw_units.append(
                {
                    "raw_kind": "entity",
                    "raw_id": raw_id,
                    "paper_id": info["paper_id"],
                    "paper_file": stem,
                    "raw_path": raw_path,
                    "sha256": C.sha16(C.canonical_json(entity)),
                    "name": entity.get("name", ""),
                    "type": _entity_type(entity.get("type")),
                }
            )
        for row in paper_entities:
            entity = row["raw"]
            paper_entity_by_name[(stem, C.name_key(entity.get("name")), _entity_type(entity.get("type")))] = row["raw_id"]
        name_rows: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for row in paper_entities:
            name_rows[C.name_key(row["raw"].get("name"))].append(
                (_entity_type(row["raw"].get("type")), row["raw_id"])
            )
        for name_key, values in name_rows.items():
            unique = {rid for _, rid in values}
            if len(unique) == 1:
                paper_entity_unique_by_name[(stem, name_key)] = next(iter(unique))

        def _entity_id_for_name(name: Any, etype: Any) -> str:
            key = C.name_key(name)
            typed = _entity_type(etype)
            rid = paper_entity_by_name.get((stem, key, typed), "")
            if not rid and typed in ("", "Other"):
                rid = paper_entity_unique_by_name.get((stem, key), "")
            return rid

        for index, rel in enumerate(record.binary_relations or []):
            raw_id = _unique_id(str(rel.get("id") or ""), used["relation"], "rel")
            props = rel.get("properties") or {}
            head_raw_id = paper_id_map.get(str(props.get("head_id") or "").strip(), "")
            tail_raw_id = paper_id_map.get(str(props.get("tail_id") or "").strip(), "")
            if not head_raw_id:
                head_raw_id = _entity_id_for_name(rel.get("head"), rel.get("head_type"))
            if not tail_raw_id:
                tail_raw_id = _entity_id_for_name(rel.get("tail"), rel.get("tail_type"))
            raw_path = f"{raw_rel}/{stem}.json#/binary_relations/{index}"
            obs = C.make_relation_observation(
                raw={**rel, "id": raw_id},
                raw_path=raw_path,
                paper_id=info["paper_id"],
                paper_sha256=info["paper_sha256"],
                head_raw_id=head_raw_id,
                tail_raw_id=tail_raw_id,
            )
            raw_relations.append(
                {
                    "raw": {**rel, "id": raw_id},
                    "raw_id": raw_id,
                    "raw_path": raw_path,
                    **info,
                    "paper_stem": stem,
                    "obs": obs,
                    "head_raw_id": head_raw_id,
                    "tail_raw_id": tail_raw_id,
                }
            )
            raw_units.append(
                {
                    "raw_kind": "relation",
                    "raw_id": raw_id,
                    "paper_id": info["paper_id"],
                    "paper_file": stem,
                    "raw_path": raw_path,
                    "sha256": C.sha16(C.canonical_json(rel)),
                    "head": rel.get("head", ""),
                    "tail": rel.get("tail", ""),
                    "relation": rel.get("relation", ""),
                }
            )

        for index, hyper in enumerate(record.hyperedges or []):
            raw_id = _unique_id(str(hyper.get("id") or ""), used["hyperedge"], "hyp")
            props = hyper.get("properties") or {}
            entity_ids = [
                paper_id_map.get(str(x or "").strip(), "")
                for x in (props.get("entity_ids") or [])
            ]
            names = [str(x or "") for x in (hyper.get("entities") or [])]
            types = [str(x or "") for x in (hyper.get("entity_types") or [])]
            member_raw_ids = []
            for pos, name in enumerate(names):
                rid = entity_ids[pos] if pos < len(entity_ids) else ""
                if not rid:
                    rid = _entity_id_for_name(
                        name, types[pos] if pos < len(types) else "Other"
                    )
                member_raw_ids.append(rid)
            raw_path = f"{raw_rel}/{stem}.json#/hyperedges/{index}"
            obs = C.make_hyperedge_observation(
                raw={**hyper, "id": raw_id},
                raw_path=raw_path,
                paper_id=info["paper_id"],
                paper_sha256=info["paper_sha256"],
                member_raw_ids=member_raw_ids,
            )
            raw_hyperedges.append(
                {
                    "raw": {**hyper, "id": raw_id},
                    "raw_id": raw_id,
                    "raw_path": raw_path,
                    **info,
                    "paper_stem": stem,
                    "obs": obs,
                    "member_raw_ids": member_raw_ids,
                }
            )
            raw_units.append(
                {
                    "raw_kind": "hyperedge",
                    "raw_id": raw_id,
                    "paper_id": info["paper_id"],
                    "paper_file": stem,
                    "raw_path": raw_path,
                    "sha256": C.sha16(C.canonical_json(hyper)),
                    "description": hyper.get("description", ""),
                }
            )

    return {
        "papers": len(records),
        "raw_entities": raw_entities,
        "raw_relations": raw_relations,
        "raw_hyperedges": raw_hyperedges,
        "raw_units": raw_units,
        "paper_entity_by_name": paper_entity_by_name,
    }

def _load_decision_cache(
    path: str | Path,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, str], List[Dict[str, Any]]]]:
    """Load cached decisions matching the current prompt version and model identity."""
    from spacekg.agents.core.cache_identity import model_tag
    from spacekg.agents.core.normalization import DECISION_SIGNATURE

    by_key: Dict[str, Dict[str, Any]] = {}
    by_base: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    blocked_bases: set = set()
    suffix = f"|{DECISION_SIGNATURE}|{model_tag()}"
    p = Path(path)
    if not p.is_file():
        return by_key, by_base
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):  # 坏行（合法 JSON 但不是对象）直接跳过
            continue
        key = str(row.get("k") or "")
        value = row.get("v") or {}
        if not key or not isinstance(value, dict) or not key.endswith(suffix):
            continue
        parts = key.split("|")
        if len(parts) < 3:
            continue
        base = (parts[0].lower().strip(), parts[1].upper().strip())
        if (
            str(value.get("status") or "") == "unmapped"
            and str(value.get("verification_reasoning") or "") == "No search results"
        ):
            blocked_bases.add(base)
            continue
        by_key[key] = value
        by_base[base].append(value)
    for base, values in list(by_base.items()):
        if base in blocked_bases:
            continue
        unique = []
        seen = set()
        for value in values:
            marker = json.dumps(value, ensure_ascii=False, sort_keys=True)
            if marker not in seen:
                seen.add(marker)
                unique.append(value)
        by_base[base] = unique
    for base in blocked_bases:
        by_base.pop(base, None)
    return by_key, by_base

def _sanitize_cui(value: Any) -> str:
    text = str(value or "")
    matches = re.findall(r"C\d+", text)
    if matches:
        return matches[0]
    return text.strip()

def _normalization_payload(value: Optional[Dict[str, Any]], min_confidence: float) -> Dict[str, Any]:
    if not value:
        return {
            "status": "pending",
            "source": "",
            "ontology_id": "",
            "cui": "",
            "normalized_name": "",
            "confidence": 0.0,
            "reasoning": "",
            "match_type": "",
            "expansion": "",
        }
    status = str(value.get("status") or "unmapped")
    try:
        confidence = float(value.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    mapped = status == "mapped" and confidence >= float(min_confidence)
    if status == "mapped" and not mapped:
        status_out = "unmapped_below_threshold"
    else:
        status_out = status or "unmapped"
    return {
        "status": status_out,
        "source": str(value.get("source") or ""),
        "ontology_id": str(value.get("ontology_id") or ""),
        "cui": _sanitize_cui(value.get("cui")),
        "normalized_name": str(value.get("normalized_name") or ""),
        "confidence": confidence,
        "reasoning": str(value.get("verification_reasoning") or value.get("reasoning") or ""),
        "match_type": str(value.get("match_type") or ""),
        "expansion": str(value.get("expansion") or ""),
    }

def _cache_normalization(
    raw_entities: Sequence[Dict[str, Any]],
    decisions_path: str | Path,
    min_confidence: float,
) -> Dict[str, Dict[str, Any]]:
    from spacekg.agents.core.normalization import CACHE_BY_DESCRIPTION, decision_key

    by_key, by_base = _load_decision_cache(decisions_path)
    # ``CACHE_BY_DESCRIPTION=True`` 时缓存键已包含 sense 签名（描述/证据），
    # 同名同类型只说明表面形式相同，不代表同一义项。此时只接受 exact 命中；
    # 否则会把一个义项的判定套到另一个义项上（P0：Doppler ultrasound 串味）。
    # 关闭该配置时键退化为 (name,type)，保留原有唯一 base 兜底语义。
    allow_base_fallback = not CACHE_BY_DESCRIPTION
    out: Dict[str, Dict[str, Any]] = {}
    for row in raw_entities:
        raw = row["raw"]
        name = str(raw.get("name") or "")
        etype = _entity_type(raw.get("type"))
        desc = str(raw.get("description") or "")
        evidence = str(raw.get("evidence_sentence") or "")
        key = decision_key(name, etype, desc, evidence)
        value = by_key.get(key)
        if value is None and allow_base_fallback:
            base_values = by_base.get((name.lower().strip(), etype.upper())) or []
            if len(base_values) == 1:
                value = base_values[0]
        out[row["raw_id"]] = _normalization_payload(value, min_confidence)
    return out

async def _live_normalization(
    raw_entities: Sequence[Dict[str, Any]],
    candidates_path: str | Path,
    decision_cache_path: str | Path | None,
    min_confidence: float,
    concurrency: int | None,
    relations_for: Any = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    from spacekg.agents.core.normalization import AsyncEntityNormalizer
    from .resolve import CandidateTable
    from .storage import get_llm_factory

    table = CandidateTable(candidates_path)
    normalizer = AsyncEntityNormalizer(
        bioportal_client=table,
        llm_factory=get_llm_factory(),
        decision_cache_path=decision_cache_path,
    )
    items = [
        {
            "name": str(row["raw"].get("name") or ""),
            "type": _entity_type(row["raw"].get("type")),
            "description": str(row["raw"].get("description") or ""),
            "evidence_sentence": str(row["raw"].get("evidence_sentence") or ""),
        }
        for row in raw_entities
    ]
    results = await normalizer.normalize_entities_concurrent(
        items,
        relations_for=relations_for,
        concurrency=concurrency,
    )
    failures = normalizer.decision_failures
    attempted = normalizer.decision_attempted
    search_errors = normalizer.search_errors
    misses = normalizer.search_misses
    await normalizer.close()
    if search_errors:
        raise RuntimeError(f"normalization candidate lookup failed for {search_errors} terms")
    if misses:
        raise RuntimeError(
            f"normalization candidate lookup missing for {misses} terms; "
            "refusing to write them as unmapped"
        )
    if failures:
        raise RuntimeError(
            f"normalization judge failed for {failures}/{attempted} entities; "
            "拒绝把未判定实体写成 unmapped"
        )
    out: Dict[str, Dict[str, Any]] = {}
    token_total = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
    counted: set[int] = set()
    for row, result in zip(raw_entities, results):
        if result is None:
            out[row["raw_id"]] = _normalization_payload(None, min_confidence)
            continue
        payload = _normalization_payload(
            {
                "status": getattr(result, "status", "unmapped"),
                "source": getattr(result, "source", ""),
                "ontology_id": getattr(result, "ontology_id", ""),
                "cui": getattr(result, "cui", ""),
                "normalized_name": getattr(result, "normalized_name", ""),
                "confidence": getattr(result, "confidence", 0.0),
                "verification_reasoning": getattr(result, "verification_reasoning", ""),
                "match_type": getattr(result, "match_type", ""),
                "expansion": getattr(result, "expansion", ""),
            },
            min_confidence,
        )
        if id(result) not in counted:
            counted.add(id(result))
            tokens = getattr(result, "tokens", None)
            if isinstance(tokens, dict):
                for key in token_total:
                    token_total[key] += int(tokens.get(key, 0) or 0)
        out[row["raw_id"]] = payload
    return out, {
        "mode": "live",
        "decision_failures": failures,
        "decision_attempted": attempted,
        "search_errors": search_errors,
        "search_misses": misses,
        "tokens": token_total,
    }

def _relation_context(
    raw_entities: Sequence[Dict[str, Any]],
    raw_relations: Sequence[Dict[str, Any]],
):
    """构造 (name,type) -> 该实体参与的关系列表，供 live 归一化使用。

    cache 模式不需要；live/auto 的补判必须和 `kgnext normalize` 一样带关系
    上下文，否则同一实体在两条路径下会得到不同判定。
    """
    by_raw_id = {str(row.get("raw_id") or ""): row for row in raw_entities}
    out: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in raw_relations:
        rel = row.get("raw") or {}
        head_row = by_raw_id.get(str(row.get("head_raw_id") or ""))
        tail_row = by_raw_id.get(str(row.get("tail_raw_id") or ""))
        head = str((head_row or {}).get("raw", {}).get("name") or rel.get("head") or "")
        tail = str((tail_row or {}).get("raw", {}).get("name") or rel.get("tail") or "")
        htype = _entity_type((head_row or {}).get("raw", {}).get("type") or rel.get("head_type"))
        ttype = _entity_type((tail_row or {}).get("raw", {}).get("type") or rel.get("tail_type"))
        if not (head and tail):
            continue
        item = {
            "head": head,
            "relation": str(rel.get("relation") or ""),
            "tail": tail,
            "evidence_sentence": str(rel.get("evidence_sentence") or ""),
        }
        out[(C.name_key(head), htype)].append(item)
        out[(C.name_key(tail), ttype)].append(item)

    def relations_for(name: str, etype: str) -> List[Dict[str, Any]]:
        return out.get((C.name_key(name), _entity_type(etype)), [])

    return relations_for

async def _normalize(
    raw_entities: Sequence[Dict[str, Any]],
    *,
    raw_relations: Sequence[Dict[str, Any]] = (),
    candidates_path: str | Path | None,
    decision_cache_path: str | Path | None,
    min_confidence: float,
    mode: str,
    concurrency: int | None,
    require_cache_hits: bool = False,
    miss_max_ratio: float = 0.5,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    decisions = Path(decision_cache_path or resolve_path("cache/normalization/decisions.jsonl"))
    context = _relation_context(raw_entities, raw_relations)
    cache = _cache_normalization(raw_entities, decisions, min_confidence)
    pending_rows = [
        row for row in raw_entities if cache.get(row["raw_id"], {}).get("status") == "pending"
    ]
    pending_ratio = len(pending_rows) / max(len(raw_entities), 1)
    stats: Dict[str, Any] = {
        "mode": mode,
        "cache_file": str(decisions),
        "cache_file_exists": decisions.is_file(),
        "cache_hits": sum(1 for v in cache.values() if v.get("status") != "pending"),
        "pending": len(pending_rows),
        "pending_ratio": round(pending_ratio, 4),
        "miss_max_ratio": float(miss_max_ratio),
    }
    if pending_rows and require_cache_hits and pending_ratio > float(miss_max_ratio):
        #: Cache keys depend on content, prompt signature and model_tag(); a changed
        #: model path or endpoint invalidates the cache. Small miss ratios are expected
        #: when source text changes; only a large miss ratio fails fast.
        from spacekg.agents.core.cache_identity import model_tag

        sample = [str(row["raw"].get("name") or "") for row in pending_rows[:5]]
        raise RuntimeError(
            "normalization decision cache mostly invalid: "
            f"{len(pending_rows)}/{len(raw_entities)} ({pending_ratio:.1%}) entities have no "
            f"cached decision，超过阈值 {float(miss_max_ratio):.0%} "
            f"(cache={decisions}, exists={decisions.is_file()}, rows_hit={stats['cache_hits']}, "
            f"model_tag={model_tag()}, LLM_MODEL={os.getenv('LLM_MODEL', '')!r}, "
            f"GEN_MODEL_PATH={os.getenv('GEN_MODEL_PATH', '')!r}; examples={sample}). "
            "这通常说明解压位置/服务名与建缓存时不一致（model_tag 变了）；"
            f"例如把包解到 dirname(WORKDIR)/MyModels 不是原路径。"
            f"确认只需要补判这些缺口时，可放宽 --decision-cache-miss-max（当前 {miss_max_ratio}）。"
        )
    if pending_rows:
        logger.warning(
            "[normalize] %s/%s entities（%.1f%%）没有缓存判定（mode=%s, cache=%s）；"
            "%s",
            len(pending_rows),
            len(raw_entities),
            pending_ratio * 100.0,
            mode,
            decisions,
            "auto 模式会 live 补判这一小批（每次一个 LLM 判定）"
            if pending_ratio <= float(miss_max_ratio)
            else "比例偏高，注意成本",
        )
    if mode == "cache":
        return cache, stats
    if not candidates_path:
        raise RuntimeError(
            f"normalize-mode={mode} 需要候选表：请提供 --candidates 或 --normalize-cache"
        )
    missing = pending_rows
    if mode == "auto" and not missing:
        return cache, stats
    targets = missing if mode == "auto" else list(raw_entities)
    if not targets:
        return cache, stats
    live, live_stats = await _live_normalization(
        targets,
        candidates_path,
        decisions,
        min_confidence,
        concurrency,
        relations_for=context,
    )
    cache.update(live)
    stats.update(live_stats)
    stats["live_targets"] = len(targets)
    return cache, stats

def _attach_normalization(raw_entities: Sequence[Dict[str, Any]], normalization: Dict[str, Dict[str, Any]]) -> None:
    for row in raw_entities:
        payload = normalization.get(row["raw_id"]) or _normalization_payload(None, 0.0)
        row["obs"]["normalization"] = payload

def _sync_unit_candidates(units: Sequence[Dict[str, Any]], candidates: Sequence[Dict[str, Any]]) -> None:
    by_unit: Dict[str, List[str]] = defaultdict(list)
    for candidate in candidates:
        for side in ("left_id", "right_id"):
            uid = str(candidate.get(side) or "")
            if uid:
                by_unit[uid].append(str(candidate.get("candidate_id")))
    for unit in units:
        unit["merge_candidates"] = list(dict.fromkeys(by_unit.get(str(unit.get("id")), [])))

def _validate_graph_invariants(
    *,
    units: Sequence[Dict[str, Any]],
    id_map: Sequence[Dict[str, Any]],
    raw_units: Sequence[Dict[str, Any]],
    merge_log: Optional[Sequence[Dict[str, Any]]] = None,
) -> None:
    """写库前校验契约 §7.1/§10.2 的完整性约束。

    这些约束被破坏时，下游 reason 只会静默丢弃对应单元（dangling 端点、找不到
    成员），图看起来"正常"但实际少了事实。宁可在 resolve 阶段失败并打印明细，
    也不要把一份不自洽的图写进 bundle/DB。
    """
    problems: List[str] = []

    keys = [(str(u.get("kind") or ""), str(u.get("id") or "")) for u in units]
    dup_units = sorted(k for k, n in Counter(keys).items() if n > 1)
    if dup_units:
        problems.append(f"重复的 unit 主键 {len(dup_units)} 个: {dup_units[:5]}")

    unit_keys = set(keys)
    raw_keys = {(str(r.get("raw_kind") or ""), str(r.get("raw_id") or "")) for r in raw_units}
    map_keys = [(str(r.get("raw_kind") or ""), str(r.get("raw_id") or "")) for r in id_map]
    dup_maps = sorted(k for k, n in Counter(map_keys).items() if n > 1)
    if dup_maps:
        problems.append(f"重复的 id_map 行 {len(dup_maps)} 个: {dup_maps[:5]}")
    missing_map = sorted(raw_keys - set(map_keys))
    extra_map = sorted(set(map_keys) - raw_keys)
    if missing_map:
        problems.append(f"{len(missing_map)} 个 raw 单元没有 id_map（例: {missing_map[:3]}）")
    if extra_map:
        problems.append(f"{len(extra_map)} 条 id_map 指向不存在的 raw 单元（例: {extra_map[:3]}）")

    dangling_map = sorted({
        (str(r.get("raw_kind") or ""), str(r.get("canonical_id") or ""))
        for r in id_map
        if (str(r.get("raw_kind") or ""), str(r.get("canonical_id") or "")) not in unit_keys
    })
    if dangling_map:
        problems.append(f"{len(dangling_map)} 条 id_map 的 canonical_id 不存在（例: {dangling_map[:3]}）")

    stranded = sorted({
        (str(u.get("kind") or ""), str(m.get("raw_id") or ""))
        for u in units
        for m in (u.get("merged_from") or [])
        if (str(u.get("kind") or ""), str(m.get("raw_id") or "")) not in raw_keys
    })
    if stranded:
        problems.append(f"{len(stranded)} 条 merged_from 引用了不存在的 raw 单元（例: {stranded[:3]}）")

    active_entities = {
        str(u.get("id")) for u in units
        if u.get("kind") == "entity" and u.get("status") == "active"
    }
    bad_relations = [
        str(u.get("id")) for u in units
        if u.get("kind") == "relation"
        and u.get("status") == "active"
        and (str(u.get("head_id") or "") not in active_entities
             or str(u.get("tail_id") or "") not in active_entities)
    ]
    if bad_relations:
        problems.append(f"{len(bad_relations)} 条 active 关系端点不是 active 实体（例: {bad_relations[:3]}）")

    bad_hyperedges = [
        str(u.get("id")) for u in units
        if u.get("kind") == "hyperedge"
        and u.get("status") == "active"
        and any(str(m.get("entity_id") or "") not in active_entities for m in (u.get("members") or []))
    ]
    if bad_hyperedges:
        problems.append(f"{len(bad_hyperedges)} 条 active 超边成员不是 active 实体（例: {bad_hyperedges[:3]}）")

    if merge_log is not None:
        known = {str(h.get("merge_id") or "") for h in merge_log}
        unknown = sorted({
            str(r.get("merge_id") or "") for r in id_map
            if r.get("merge_id") and str(r.get("merge_id")) not in known
        })
        if unknown:
            problems.append(f"{len(unknown)} 条 id_map 的 merge_id 不在 merge_log（例: {unknown[:3]}）")

    if problems:
        detail = "\n".join(f"  - {p}" for p in problems)
        raise RuntimeError(f"resolve 输出未通过完整性校验，拒绝写入：\n{detail}")

def _cluster_entities(
    raw_entities: Sequence[Dict[str, Any]],
    *,
    min_confidence: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """按（归一化名称，类型）建桶，桶内全部观测合成一个实体。

    身份只有一种基数：``name|name_key|type``。**本体标识不参与本函数的合并**——
    同一本体标识的合并在去重层完成（``dedup.merge_ontology_groups``，见
    ``dedupe_entity_buckets``）。本函数只负责落账（把本体标识写进 identity）并统计
    桶内出现多个本体标识的冲突数。
    """
    obs_by_raw = {row["raw_id"]: row["obs"] for row in raw_entities}
    uf = _UnionFind()
    for row in raw_entities:
        uf.add(row["raw_id"])

    merge_edges: List[Tuple[str, str, str, float, str]] = []
    exact_groups: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for row in raw_entities:
        obs = row["obs"]
        etype = _entity_type((obs.get("extraction") or {}).get("entity_type"))
        exact_groups[(C.name_key(obs.get("name")), etype)].append(row["raw_id"])

    for (_name, _etype), members in exact_groups.items():
        for member in members[1:]:
            if uf.union(members[0], member):
                merge_edges.append(
                    (members[0], member, "exact_name_type", 1.0, "same normalized name/type")
                )

    edge_by_pair = {}
    for a, b, method, score, reason in merge_edges:
        edge_by_pair.setdefault(uf.find(a), []).append((a, b, method, score, reason))
    groups = uf.groups()
    units: List[Dict[str, Any]] = []
    raw_to_canonical: Dict[str, str] = {}
    ontology_conflicts = 0
    for root, members in groups.items():
        rows = [obs_by_raw[m] for m in members if m in obs_by_raw]
        if not rows:
            continue
        rows.sort(key=lambda o: tuple(o.get("sort_key") or [0]))
        best = _best_observation(rows)
        etype = _entity_type((best.get("extraction") or {}).get("entity_type"))
        mapped = [
            (o.get("normalization") or {})
            for o in rows
            if (o.get("normalization") or {}).get("status") == "mapped"
            and (o.get("normalization") or {}).get("ontology_id")
        ]
        normalized_id = ""
        normalized_name = ""
        if mapped:
            normalized_id = str(mapped[0].get("ontology_id") or "")
            normalized_name = str(mapped[0].get("normalized_name") or "")
        mapped_ids = {
            str((o.get("normalization") or {}).get("ontology_id") or "")
            for o in rows
            if (o.get("normalization") or {}).get("status") == "mapped"
            and (o.get("normalization") or {}).get("ontology_id")
        }
        if len(mapped_ids) > 1:
            ontology_conflicts += 1
        identity = C.entity_identity(
            name=best.get("name", ""),
            entity_type=etype,
            normalized_id=normalized_id,
            normalized_name=normalized_name,
        )
        eid = C.entity_id_from_identity(identity)
        for member in members:
            raw_to_canonical[member] = eid

        names = []
        for obs in rows:
            for value in [obs.get("name"), (obs.get("normalization") or {}).get("normalized_name")]:
                if value and str(value).strip() and str(value).strip() not in names:
                    names.append(str(value).strip())
            for value in (obs.get("extraction") or {}).get("original_names") or []:
                if value and str(value).strip() and str(value).strip() not in names:
                    names.append(str(value).strip())
        if best.get("name") and best["name"] not in names:
            names.insert(0, best["name"])
        identity["aliases"] = names

        policy = "exact_name_type"
        merge_reason = "same normalized name/type"
        mid = C.merge_id("entity", eid, members, policy)
        merged_from = []
        for obs in rows:
            if obs["raw_id"] == best["raw_id"]:
                continue
            merged_from.append(
                {
                    "raw_id": obs["raw_id"],
                    "raw_kind": "entity",
                    "member_name": obs.get("name", ""),
                    "member_type": etype,
                    "method": policy,
                    "reason": merge_reason,
                    "score": 1.0,
                    "merge_id": mid,
                    "observation_ids": [obs["observation_id"]],
                }
            )
        norm = dict(best.get("normalization") or {})
        unit_properties = dict(best.get("properties") or {})
        unit_properties["identity_basis"] = "name_type_exact"
        if len({
            str((o.get("normalization") or {}).get("ontology_id") or "")
            for o in rows
            if (o.get("normalization") or {}).get("status") == "mapped"
            and (o.get("normalization") or {}).get("ontology_id")
        }) > 1:
            unit_properties["ontology_conflict"] = True
        if norm:
            unit_properties.update(
                {
                    "normalization_status": norm.get("status", ""),
                    "normalization_source": norm.get("source", ""),
                    "normalization_ontology_id": norm.get("ontology_id", ""),
                    "normalization_confidence": norm.get("confidence", 0.0),
                    "normalization_reasoning": norm.get("reasoning", ""),
                    "normalization_match_type": norm.get("match_type", ""),
                    "cui": norm.get("cui", ""),
                    "normalized_name": norm.get("normalized_name", ""),
                }
            )
        unit = {
            "kind": "entity",
            "id": eid,
            "status": C.STATUS_ACTIVE,
            "merged_into": None,
            "identity": identity,
            "canonical": {
                "name": best.get("name", ""),
                "type": etype,
                "description": best.get("description", ""),
                "evidence": best.get("evidence", ""),
                "observation_id": best["observation_id"],
                "quality": best.get("quality") or {},
                "selection": {
                    "policy": "quality_desc",
                    "rank": best.get("_selection_rank", 0),
                    "reason": "highest verdict/score",
                },
            },
            "quality_summary": _quality_summary(rows),
            "source_files": C.build_source_files(rows),
            "observations": [o["observation_id"] for o in rows],
            "merged_from": merged_from,
            "merge_history": [
                {
                    "merge_id": mid,
                    "kind": "entity",
                    "policy": policy,
                    "target_id": eid,
                    "member_raw_ids": list(members),
                    "reason": merge_reason,
                    "decided_by": "rules",
                    "model": "",
                    "prompt_version": "",
                    "created_at": C.now_iso(),
                }
            ]
            if len(members) > 1
            else [],
            "merge_candidates": [],
            "conflicts": [],
            "normalization": norm,
            "quality": best.get("quality") or {},
            "properties": unit_properties,
            "provenance": _provenance(rows),
            "sort_key": best.get("sort_key") or [],
        }
        unit["version"] = C.content_version(unit)
        units.append(unit)

    id_map = []
    best_by_cluster = {u["id"]: None for u in units}
    for root, members in groups.items():
        rows = [obs_by_raw[m] for m in members if m in obs_by_raw]
        if not rows:
            continue
        best = _best_observation(rows)
        eid = raw_to_canonical.get(members[0], "")
        best_by_cluster[eid] = best["raw_id"]
    for root, members in groups.items():
        rows = [obs_by_raw[m] for m in members if m in obs_by_raw]
        if not rows:
            continue
        eid = raw_to_canonical.get(members[0], "")
        best_raw = best_by_cluster.get(eid)
        policy = "exact_name_type"
        mid = C.merge_id("entity", eid, members, policy)
        for member in members:
            obs = obs_by_raw[member]
            canonical = raw_to_canonical.get(member, eid)
            if member == best_raw:
                id_map.append(
                    {
                        "raw_kind": "entity",
                        "raw_id": member,
                        "canonical_id": canonical,
                        "status": C.STATUS_ACTIVE,
                        "method": "identity" if len(members) == 1 else "merge_representative",
                        "merge_id": None if len(members) == 1 else mid,
                        "conflict_id": None,
                        "reason": "single raw unit" if len(members) == 1 else "best-quality representative",
                    }
                )
            else:
                id_map.append(
                    {
                        "raw_kind": "entity",
                        "raw_id": member,
                        "canonical_id": canonical,
                        "status": C.STATUS_MERGED,
                        "method": policy,
                        "merge_id": mid,
                        "conflict_id": None,
                        "reason": f"merged into {canonical}",
                    }
                )
    return units, {
        "raw_to_canonical": raw_to_canonical,
        "id_map": id_map,
        "ontology_conflicts": ontology_conflicts,
    }

def _entity_adjacency(
    raw_relations: Sequence[Dict[str, Any]],
    raw_to_canonical: Dict[str, str],
) -> Tuple[Dict[str, set], set]:
    """用 raw 关系构造 canonical 实体的一跳邻接表，供结构证据使用。

    先建邻接再判去重：结构信号只能用来给候选加分，不能反过来影响端点解析，
    否则合并顺序会改变图的拓扑。
    """
    edges: List[Tuple[str, str]] = []
    for row in raw_relations:
        head = raw_to_canonical.get(str(row.get("head_raw_id") or ""))
        tail = raw_to_canonical.get(str(row.get("tail_raw_id") or ""))
        if head and tail and head != tail:
            edges.append((head, tail))
    return neighbour_index(edges)

def _canonical_entity_index(units: Sequence[Dict[str, Any]]) -> Tuple[Dict[Tuple[str, str], str], Dict[str, str], Dict[str, Dict[str, Any]]]:
    by_name_type: Dict[Tuple[str, str], str] = {}
    by_name: Dict[str, str] = {}
    by_id: Dict[str, Dict[str, Any]] = {}
    name_candidates: Dict[str, set] = defaultdict(set)
    for unit in units:
        if unit.get("kind") != "entity":
            continue
        identity = unit.get("identity") or {}
        canonical = unit.get("canonical") or {}
        key = (C.name_key(canonical.get("name")), identity.get("type") or "Other")
        by_name_type.setdefault(key, unit["id"])
        by_name.setdefault(key[0], unit["id"])
        name_candidates[key[0]].add(unit["id"])
        by_id[unit["id"]] = unit
    for name_key, ids in name_candidates.items():
        if len(ids) > 1:
            by_name.pop(name_key, None)
    return by_name_type, by_name, by_id

def _resolve_entity_ref(
    raw_id: str,
    name: str,
    entity_type: str,
    *,
    paper_stem: str,
    raw_to_canonical: Dict[str, str],
    paper_entity_by_name: Dict[Tuple[str, str, str], str],
    by_name_type: Dict[Tuple[str, str], str],
    by_name: Dict[str, str],
) -> Tuple[str, str]:
    if raw_id and raw_id in raw_to_canonical:
        return raw_to_canonical[raw_id], "raw_id"
    etype = _entity_type(entity_type)
    paper_raw = paper_entity_by_name.get((paper_stem, C.name_key(name), etype))
    if paper_raw and paper_raw in raw_to_canonical:
        return raw_to_canonical[paper_raw], "paper_name"
    cid = by_name_type.get((C.name_key(name), etype))
    if cid:
        return cid, "canonical_name_type"
    cid = by_name.get(C.name_key(name))
    if cid:
        return cid, "canonical_name"
    return "", "unresolved"

def _relation_units(
    raw_relations: Sequence[Dict[str, Any]],
    *,
    raw_to_canonical: Dict[str, str],
    paper_entity_by_name: Dict[Tuple[str, str, str], str],
    entity_units: Sequence[Dict[str, Any]],
    allow_rule_merge: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_name_type, by_name, by_id = _canonical_entity_index(entity_units)
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    resolved_meta: Dict[str, Dict[str, Any]] = {}
    for row in raw_relations:
        obs = row["obs"]
        extraction = obs.get("extraction") or {}
        head_name = str(extraction.get("head") or "")
        tail_name = str(extraction.get("tail") or "")
        head_type = str(extraction.get("head_type") or "Other")
        tail_type = str(extraction.get("tail_type") or "Other")
        head_id, head_method = _resolve_entity_ref(
            row.get("head_raw_id", ""), head_name, head_type,
            paper_stem=row["paper_stem"], raw_to_canonical=raw_to_canonical,
            paper_entity_by_name=paper_entity_by_name, by_name_type=by_name_type, by_name=by_name,
        )
        tail_id, tail_method = _resolve_entity_ref(
            row.get("tail_raw_id", ""), tail_name, tail_type,
            paper_stem=row["paper_stem"], raw_to_canonical=raw_to_canonical,
            paper_entity_by_name=paper_entity_by_name, by_name_type=by_name_type, by_name=by_name,
        )
        relation = str(extraction.get("relation") or obs.get("name") or "")
        props = obs.get("properties") or {}
        qualifiers = {}
        for key in ("polarity", "negation", "negated", "temporal", "condition", "context", "modality"):
            value = props.get(key)
            if value not in (None, "", [], {}):
                qualifiers[key] = value
        identity = C.relation_identity(
            head_id=head_id or f"name:{C.name_key(head_name)}",
            tail_id=tail_id or f"name:{C.name_key(tail_name)}",
            relation=relation,
            qualifiers=qualifiers,
        )
        key = (
            head_id or f"name:{C.name_key(head_name)}",
            identity["relation_key"],
            tail_id or f"name:{C.name_key(tail_name)}",
            identity["qualifier_key"],
        )
        if not allow_rule_merge:
            key = (*key, str(row["raw_id"]))
        groups[key].append(row)
        resolved_meta[row["raw_id"]] = {
            "head_id": head_id,
            "tail_id": tail_id,
            "head_name": (by_id.get(head_id, {}).get("canonical") or {}).get("name") or head_name,
            "tail_name": (by_id.get(tail_id, {}).get("canonical") or {}).get("name") or tail_name,
            "head_type": (by_id.get(head_id, {}).get("identity") or {}).get("type") or _entity_type(head_type),
            "tail_type": (by_id.get(tail_id, {}).get("identity") or {}).get("type") or _entity_type(tail_type),
            "head_method": head_method,
            "tail_method": tail_method,
            "qualifiers": qualifiers,
        }

    units: List[Dict[str, Any]] = []
    id_map: List[Dict[str, Any]] = []
    merge_candidates: List[Dict[str, Any]] = []
    group_units: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for key, rows in groups.items():
        rows = sorted(rows, key=lambda r: tuple(r["obs"].get("sort_key") or [0]))
        best = _best_observation([r["obs"] for r in rows])
        meta = resolved_meta[best["raw_id"]]
        head_id, tail_id = meta["head_id"], meta["tail_id"]
        relation = str((best.get("extraction") or {}).get("relation") or best.get("name") or "")
        identity = C.relation_identity(head_id=head_id or f"name:{C.name_key(meta['head_name'])}",
                                       tail_id=tail_id or f"name:{C.name_key(meta['tail_name'])}",
                                       relation=relation, qualifiers=meta["qualifiers"])
        rid = C.relation_id_from_identity(identity)
        if not allow_rule_merge:
            rid = f"{rid}::{best['raw_id']}"
        aliases = []
        for row in rows:
            label = str((row["obs"].get("extraction") or {}).get("relation") or "")
            if label and label not in aliases:
                aliases.append(label)
        policy = "exact_triple"
        member_ids = [r["raw_id"] for r in rows]
        mid = C.merge_id("relation", rid, member_ids, policy)
        merged_from = []
        for row in rows:
            obs = row["obs"]
            if obs["raw_id"] == best["raw_id"]:
                continue
            merged_from.append(
                {
                    "raw_id": obs["raw_id"],
                    "raw_kind": "relation",
                    "member_name": (obs.get("extraction") or {}).get("relation", ""),
                    "method": policy,
                    "reason": "same canonical head/relation/tail",
                    "score": 1.0,
                    "merge_id": mid,
                    "observation_ids": [obs["observation_id"]],
                }
            )
        quality = best.get("quality") or {}
        status = C.STATUS_ACTIVE
        if not head_id or not tail_id:
            status = "dangling"
        elif head_id == tail_id:
            status = "degenerate_self"
        unit = {
            "kind": "relation",
            "id": rid,
            "status": status,
            "merged_into": None,
            "head_id": head_id,
            "tail_id": tail_id,
            "head_name": meta["head_name"],
            "tail_name": meta["tail_name"],
            "head_type": meta["head_type"],
            "tail_type": meta["tail_type"],
            "relation": relation,
            "relation_key": identity["relation_key"],
            "relation_aliases": aliases,
            "qualifiers": meta["qualifiers"],
            "canonical": {
                "evidence": best.get("evidence", ""),
                "observation_id": best["observation_id"],
                "quality": quality,
            },
            "source_files": C.build_source_files([r["obs"] for r in rows]),
            "observations": [r["obs"]["observation_id"] for r in rows],
            "merged_from": merged_from,
            "merge_history": [
                {
                    "merge_id": mid,
                    "kind": "relation",
                    "policy": policy,
                    "target_id": rid,
                    "member_raw_ids": member_ids,
                    "reason": "same canonical head/relation/tail",
                    "decided_by": "rules",
                    "model": "",
                    "prompt_version": "",
                    "created_at": C.now_iso(),
                }
            ] if len(rows) > 1 else [],
            "merge_candidates": [],
            "conflicts": [],
            "quality": quality,
            "properties": {
                **dict(best.get("properties") or {}),
                "head_id": head_id,
                "tail_id": tail_id,
                "observation_count": len(rows),
            },
            "provenance": _provenance([r["obs"] for r in rows]),
            "sort_key": best.get("sort_key") or [],
        }
        unit["version"] = C.content_version(unit)
        units.append(unit)
        group_units[(head_id, tail_id)].append(unit)

        for row in rows:
            obs = row["obs"]
            member_status = C.STATUS_ACTIVE if obs["raw_id"] == best["raw_id"] else C.STATUS_MERGED
            id_map.append(
                {
                    "raw_kind": "relation",
                    "raw_id": obs["raw_id"],
                    "canonical_id": rid,
                    "status": member_status,
                    "method": "identity" if member_status == C.STATUS_ACTIVE else policy,
                    "merge_id": None if member_status == C.STATUS_ACTIVE else mid,
                    "conflict_id": None,
                    "reason": "exact triple" if member_status == C.STATUS_MERGED else "canonical relation",
                }
            )

    for (head_id, tail_id), items in group_units.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                left, right = items[i], items[j]
                cid = C.candidate_id("relation", left["id"], right["id"], "same_endpoints_diff_relation")
                merge_candidates.append(
                    {
                        "candidate_id": cid,
                        "kind": "relation",
                        "left_id": left["id"],
                        "right_id": right["id"],
                        "left_name": left.get("relation", ""),
                        "right_name": right.get("relation", ""),
                        "method": "same_endpoints_diff_relation",
                        "score": 0.0,
                        "reason": "same head/tail, different relation label; keep both by default",
                        "status": "unmerged",
                    }
                )
    for unit in units:
        unit["merge_candidates"] = [
            c["candidate_id"]
            for c in merge_candidates
            if c.get("left_id") == unit["id"] or c.get("right_id") == unit["id"]
        ]
    return units, id_map, merge_candidates, []

def _hyperedge_units(
    raw_hyperedges: Sequence[Dict[str, Any]],
    *,
    raw_to_canonical: Dict[str, str],
    paper_entity_by_name: Dict[Tuple[str, str, str], str],
    entity_units: Sequence[Dict[str, Any]],
    allow_rule_merge: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_name_type, by_name, by_id = _canonical_entity_index(entity_units)
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    prepared: Dict[str, Dict[str, Any]] = {}
    for row in raw_hyperedges:
        obs = row["obs"]
        extraction = obs.get("extraction") or {}
        names = list(extraction.get("entities") or [])
        types = list(extraction.get("entity_types") or [])
        raw_ids = list(extraction.get("member_raw_ids") or [])
        members = []
        collapses = []
        seen = set()
        for pos, name in enumerate(names):
            rid = raw_ids[pos] if pos < len(raw_ids) else ""
            etype = types[pos] if pos < len(types) else "Other"
            cid, method = _resolve_entity_ref(
                rid, name, etype,
                paper_stem=row["paper_stem"], raw_to_canonical=raw_to_canonical,
                paper_entity_by_name=paper_entity_by_name, by_name_type=by_name_type, by_name=by_name,
            )
            member_key = cid or f"name:{C.name_key(name)}"
            if member_key in seen:
                collapses.append({"raw_member": name, "raw_id": rid, "canonical_id": cid})
                continue
            seen.add(member_key)
            canonical_name = (by_id.get(cid, {}).get("canonical") or {}).get("name") or name
            canonical_etype = (by_id.get(cid, {}).get("identity") or {}).get("type") or _entity_type(etype)
            members.append(
                {
                    "entity_id": cid,
                    "entity_name": canonical_name,
                    "type": canonical_etype,
                    "position": pos,
                    "role": None,
                }
            )
        description = str(obs.get("description") or "")
        identity = C.hyperedge_identity(
            member_ids=[m["entity_id"] or f"name:{C.name_key(m['entity_name'])}" for m in members],
            description=description,
            roles=[m.get("role") for m in members],
        )
        key = (identity["identity_key"],)
        if not allow_rule_merge:
            key = (*key, str(row["raw_id"]))
        groups[key].append(row)
        prepared[row["raw_id"]] = {
            "members": members,
            "collapses": collapses,
            "identity": identity,
            "arity_before": len(names),
            "arity_after": len(members),
            "description": description,
            "description_key": identity["description_key"],
        }

    units: List[Dict[str, Any]] = []
    id_map: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    conflicts: List[Dict[str, Any]] = []
    for key, rows in groups.items():
        rows = sorted(rows, key=lambda r: tuple(r["obs"].get("sort_key") or [0]))
        best = _best_observation([r["obs"] for r in rows])
        meta = prepared[best["raw_id"]]
        identity = meta["identity"]
        hid = C.hyperedge_id_from_identity(identity)
        if not allow_rule_merge:
            hid = f"{hid}::{best['raw_id']}"
        members = meta["members"]
        arity_before = max(prepared[r["raw_id"]]["arity_before"] for r in rows)
        arity_after = len(members)
        status = C.STATUS_ACTIVE
        if arity_after < 3:
            status = C.STATUS_DEGENERATE
        if any(not m.get("entity_id") for m in members):
            status = "dangling"
        member_ids = [r["raw_id"] for r in rows]
        mid = C.merge_id("hyperedge", hid, member_ids, "same_members_description")
        merged_from = []
        for row in rows:
            obs = row["obs"]
            if obs["raw_id"] == best["raw_id"]:
                continue
            merged_from.append(
                {
                    "raw_id": obs["raw_id"],
                    "raw_kind": "hyperedge",
                    "member_name": (row["raw"].get("description") or "")[:80],
                    "method": "same_members_description",
                    "reason": "same member set + description",
                    "score": 1.0,
                    "merge_id": mid,
                    "observation_ids": [obs["observation_id"]],
                }
            )
        unit = {
            "kind": "hyperedge",
            "id": hid,
            "status": status,
            "merged_into": None,
            "description": meta["description"],
            "description_key": meta["description_key"],
            "member_key": "|".join(sorted(m["entity_id"] or f"name:{C.name_key(m['entity_name'])}" for m in members)),
            "members": members,
            "arity_before": arity_before,
            "arity_after": arity_after,
            "member_collapses": meta["collapses"],
            "canonical": {
                "description": meta["description"],
                "evidence": best.get("evidence", ""),
                "observation_id": best["observation_id"],
                "quality": best.get("quality") or {},
            },
            "source_files": C.build_source_files([r["obs"] for r in rows]),
            "observations": [r["obs"]["observation_id"] for r in rows],
            "merged_from": merged_from,
            "merge_history": [
                {
                    "merge_id": mid,
                    "kind": "hyperedge",
                    "policy": "same_members_description",
                    "target_id": hid,
                    "member_raw_ids": member_ids,
                    "reason": "same member set + description",
                    "decided_by": "rules",
                    "model": "",
                    "prompt_version": "",
                    "created_at": C.now_iso(),
                }
            ] if len(rows) > 1 else [],
            "merge_candidates": [],
            "conflicts": [],
            "quality": best.get("quality") or {},
            "properties": {
                **dict(best.get("properties") or {}),
                "entity_ids": [m.get("entity_id") for m in members],
                "member_roles": [m.get("role") for m in members],
                "observation_count": len(rows),
            },
            "provenance": _provenance([r["obs"] for r in rows]),
            "sort_key": best.get("sort_key") or [],
        }
        unit["version"] = C.content_version(unit)
        units.append(unit)
        for row in rows:
            obs = row["obs"]
            member_status = C.STATUS_ACTIVE if obs["raw_id"] == best["raw_id"] else C.STATUS_MERGED
            id_map.append(
                {
                    "raw_kind": "hyperedge",
                    "raw_id": obs["raw_id"],
                    "canonical_id": hid,
                    "status": member_status,
                    "method": "identity" if member_status == C.STATUS_ACTIVE else "same_members_description",
                    "merge_id": None if member_status == C.STATUS_ACTIVE else mid,
                    "conflict_id": None,
                    "reason": "exact member set/description" if member_status == C.STATUS_MERGED else "canonical hyperedge",
                }
            )

    by_member: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for unit in units:
        by_member[unit["member_key"]].append(unit)
    for member_key, items in by_member.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                left, right = items[i], items[j]
                cid = C.candidate_id("hyperedge", left["id"], right["id"], "same_members_diff_description")
                candidates.append(
                    {
                        "candidate_id": cid,
                        "kind": "hyperedge",
                        "left_id": left["id"],
                        "right_id": right["id"],
                        "left_name": left.get("description", ""),
                        "right_name": right.get("description", ""),
                        "method": "same_members_diff_description",
                        "score": 0.0,
                        "reason": "same member set, different description; keep separate by default",
                        "status": "unmerged",
                    }
                )
    for unit in units:
        unit["merge_candidates"] = [
            c["candidate_id"]
            for c in candidates
            if c.get("left_id") == unit["id"] or c.get("right_id") == unit["id"]
        ]
    return units, id_map, candidates, conflicts

DEFAULT_MAX_ITEMS = 20
DEFAULT_OVERLAP = 1
DEFAULT_ROUNDS = 2
DEFAULT_MAX_LLM_GROUPS = 2000

async def dedupe_units(
    units: List[Dict[str, Any]],
    *,
    kind: str,
    mode: str = "off",
    llm_factory: Any = None,
    concurrency: int = 8,
    max_items: int = DEFAULT_MAX_ITEMS,
    overlap: int = DEFAULT_OVERLAP,
    rounds: int = DEFAULT_ROUNDS,
    max_llm_groups: int = DEFAULT_MAX_LLM_GROUPS,
    id_map: Optional[List[Dict[str, Any]]] = None,
    obs_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    neighbours: Optional[Dict[str, set]] = None,
    anchors: Optional[set] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """``off`` 原样返回；``bucket`` 只处理 entity，其余 kind 原样返回。"""
    if mode not in ("bucket", "off"):
        raise ValueError(f"unsupported dedup mode: {mode}")
    if mode == "bucket":
        if kind != "entity":
            stats = {
                "mode": "bucket",
                "applies_to": "entity",
                "kind": kind,
                "candidates": 0,
            }
            return list(units), list(id_map or []), [], stats
        from ..dedup import dedupe_entity_buckets

        return await dedupe_entity_buckets(
            units,
            id_map=list(id_map or []),
            obs_by_id=obs_by_id or {},
            llm_factory=llm_factory,
            neighbours=neighbours,
            concurrency=concurrency,
            batch_size=max(1, int(max_items or DEFAULT_MAX_ITEMS)),
        )
    stats: Dict[str, Any] = {
        "mode": "off",
        "archived": True,
        "rounds": 0,
        "candidates": 0,
        "tier1_merges": 0,
        "llm_groups": 0,
        "llm_batches": 0,
        "llm_applied": 0,
        "llm_errors": 0,
        "llm_budget_skipped": 0,
        "split_groups": 0,
        "embedding": {"model": ""},
        "blocking": {},
    }
    return list(units), list(id_map or []), [], stats

async def resolve_core(
    raw_dir: str | Path,
    out_path: str | Path,
    candidates_path: str | Path | None = None,
    *,
    normalize_cache_dir: str | Path | None = None,
    require_normalize_cache: bool = False,
    min_confidence: float = 0.6,
    relation_dedup: bool = True,
    no_entity_normalization: bool = False,
    dry_run: bool = False,
    decision_cache_path: str | Path | None = None,
    normalization_mode: str = "auto",
    concurrency: int | None = None,
    dedup_mode: str = "off",
    llm_concurrency: int = 8,
    llm_max_group: int = 20,
    only_papers: Optional[set] = None,
    require_decision_cache: bool = False,
    decision_cache_miss_max: float = 0.5,
    **extra: Any,
) -> Dict[str, Any]:
    if extra:
        #: Reject unknown arguments instead of silently ignoring misspelled keys.
        raise TypeError(
            "resolve_core() got unexpected keyword argument(s): "
            f"{sorted(extra)}; 可用参数见函数签名"
        )
    if dedup_mode not in ("bucket", "off"):
        raise ValueError(f"unknown dedup_mode: {dedup_mode}")
    relation_dedup_mode = "off" if not relation_dedup else dedup_mode
    t_start = time.time()
    loaded = _load_raw(raw_dir, only_papers=only_papers)
    raw_entities = loaded["raw_entities"]
    raw_relations = loaded["raw_relations"]
    raw_hyperedges = loaded["raw_hyperedges"]
    raw_units = loaded["raw_units"]

    candidates = Path(candidates_path or normalize_cache_dir) if (candidates_path or normalize_cache_dir) else None
    candidate_terms_hit = 0
    missing_cache: List[str] = []
    missing_terms: List[str] = []
    if candidates and not no_entity_normalization:
        from .resolve import CandidateTable

        if normalize_cache_dir and not Path(normalize_cache_dir).is_dir():
            raise RuntimeError(f"normalization cache dir does not exist: {normalize_cache_dir}")
        table = CandidateTable(candidates)
        stems = sorted({str(r["paper_file"]) for r in raw_units if r.get("raw_kind") == "entity"})
        if normalize_cache_dir:
            missing_cache = table.missing_for(stems)
        missing_terms = table.missing_terms_for([str(row["raw"].get("name") or "") for row in raw_entities])
        candidate_terms_hit = sum(1 for row in raw_entities if table.has(str(row["raw"].get("name") or "")))
        if require_normalize_cache and missing_cache:
            raise RuntimeError(
                f"normalization checkpoint: {len(missing_cache)}/{len(stems)} papers "
                f"have no candidate cache yet (e.g. {missing_cache[:5]})"
            )
        if require_normalize_cache and missing_terms:
            raise RuntimeError(
                f"normalization checkpoint: {len(missing_terms)} entity terms have no candidate row "
                f"(e.g. {missing_terms[:5]})"
            )
    if normalize_cache_dir and require_normalize_cache and not Path(normalize_cache_dir).is_dir():
        raise RuntimeError(f"normalization cache dir does not exist: {normalize_cache_dir}")
    if dry_run:
        report = {
            "raw_dir": str(raw_dir),
            "out": str(out_path),
            "papers": loaded["papers"],
            "entities_raw": len(raw_entities),
            "relations_raw": len(raw_relations),
            "hyperedges_raw": len(raw_hyperedges),
            "observations": len(raw_entities) + len(raw_relations) + len(raw_hyperedges),
            "normalization_mode": normalization_mode,
            "dry_run": True,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report

    if no_entity_normalization:
        normalization = {
            row["raw_id"]: _normalization_payload(None, min_confidence) | {"status": "disabled", "reasoning": "disabled by flag"}
            for row in raw_entities
        }
        norm_stats = {"mode": "disabled"}
    else:
        normalization, norm_stats = await _normalize(
            raw_entities,
            raw_relations=raw_relations,
            candidates_path=candidates,
            decision_cache_path=decision_cache_path,
            min_confidence=min_confidence,
            mode=normalization_mode,
            concurrency=concurrency,
            require_cache_hits=require_decision_cache,
            miss_max_ratio=decision_cache_miss_max,
        )
    _attach_normalization(raw_entities, normalization)

    observations = [row["obs"] for row in raw_entities + raw_relations + raw_hyperedges]
    obs_by_id = {o["observation_id"]: o for o in observations}
    llm_factory = get_llm_factory() if dedup_mode in ("llm", "bucket") else None

    entity_units, entity_meta = _cluster_entities(
        raw_entities,
        min_confidence=min_confidence,
    )
    raw_to_canonical = entity_meta["raw_to_canonical"]
    id_map = list(entity_meta["id_map"])
    neighbours, anchors = _entity_adjacency(raw_relations, raw_to_canonical)

    dedup_stats: Dict[str, Any] = {}
    entity_units, id_map, entity_candidates, dedup_stats["entity"] = await dedupe_units(
        entity_units,
        kind="entity",
        mode=dedup_mode,
        llm_factory=llm_factory,
        concurrency=llm_concurrency,
        max_items=llm_max_group,
        id_map=id_map,
        obs_by_id=obs_by_id,
        neighbours=neighbours,
        anchors=anchors,
    )
    entity_errors = int((dedup_stats.get("entity") or {}).get("errors", 0) or 0)
    if entity_errors:
        raise RuntimeError(
            f"bucket dedup had {entity_errors} LLM failure(s); refusing to publish "
            "a graph with silently unmerged entities. Re-run after fixing the endpoint."
        )
    raw_to_canonical = {
        str(r["raw_id"]): str(r["canonical_id"])
        for r in id_map
        if r.get("raw_kind") == "entity"
    }

    relation_units, relation_id_map, _, _ = _relation_units(
        raw_relations,
        raw_to_canonical=raw_to_canonical,
        paper_entity_by_name=loaded["paper_entity_by_name"],
        entity_units=entity_units,
        allow_rule_merge=relation_dedup,
    )
    id_map.extend(relation_id_map)
    relation_units, id_map, relation_candidates, dedup_stats["relation"] = await dedupe_units(
        relation_units,
        kind="relation",
        mode=relation_dedup_mode,
        llm_factory=llm_factory,
        concurrency=llm_concurrency,
        max_items=llm_max_group,
        id_map=id_map,
        obs_by_id=obs_by_id,
    )

    hyperedge_units, hyperedge_id_map, _, _ = _hyperedge_units(
        raw_hyperedges,
        raw_to_canonical=raw_to_canonical,
        paper_entity_by_name=loaded["paper_entity_by_name"],
        entity_units=entity_units,
        allow_rule_merge=True,
    )
    id_map.extend(hyperedge_id_map)
    hyperedge_units, id_map, hyperedge_candidates, dedup_stats["hyperedge"] = await dedupe_units(
        hyperedge_units,
        kind="hyperedge",
        mode=dedup_mode,
        llm_factory=llm_factory,
        concurrency=llm_concurrency,
        max_items=llm_max_group,
        id_map=id_map,
        obs_by_id=obs_by_id,
    )

    llm_stats: Dict[str, Any] = {
        "dedup": dedup_stats,
        "routing": {
            "dedup_mode": dedup_mode,
            "relation_dedup_mode": relation_dedup_mode,
            "max_items": llm_max_group,
        },
    }

    merge_candidates = entity_candidates + relation_candidates + hyperedge_candidates
    candidate_by_id: Dict[str, Dict[str, Any]] = {}
    for item in merge_candidates:
        cid = str(item.get("candidate_id") or "")
        if not cid:
            continue
        if cid in candidate_by_id:
            candidate_by_id[cid]["occurrences"] = int(candidate_by_id[cid].get("occurrences") or 1) + 1
            continue
        item["occurrences"] = 1
        candidate_by_id[cid] = item
    merge_candidates = sorted(
        candidate_by_id.values(),
        key=lambda c: (str(c.get("kind") or ""), str(c.get("left_id") or ""), str(c.get("right_id") or "")),
    )
    units = entity_units + relation_units + hyperedge_units
    _sync_unit_candidates(units, merge_candidates)
    merge_log = [h for unit in units for h in (unit.get("merge_history") or [])]

    raw_keys = {(r["raw_kind"], r["raw_id"]) for r in raw_units}
    map_keys = {(r["raw_kind"], r["raw_id"]) for r in id_map}
    missing_id_map = sorted(raw_keys - map_keys)
    extra_id_map = sorted(map_keys - raw_keys)
    _validate_graph_invariants(
        units=units,
        id_map=id_map,
        raw_units=raw_units,
        merge_log=merge_log,
    )

    store = ResolvedBundleStore(out_path)
    manifest = store.write(
        units=units,
        observations=observations,
        id_map=id_map,
        merge_log=merge_log,
        conflict_log=[],
        merge_candidates=merge_candidates,
        raw_units=raw_units,
        meta={
            "generator": {
                "code_revision": "unknown",
                "normalization_mode": normalization_mode,
                "normalization": norm_stats,
                "dedup_mode": dedup_mode,
                "llm_merge": llm_stats,
            },
            "source": {
                "raw_dir": _rel_path(raw_dir),
                "papers": loaded["papers"],
                "raw_units": {
                    "entities": len(raw_entities),
                    "relations": len(raw_relations),
                    "hyperedges": len(raw_hyperedges),
                },
            },
            "quality_weights": C.QUALITY_WEIGHTS,
        },
    )

    raw_evidence = [str(row["obs"].get("evidence") or "") for row in raw_entities + raw_relations + raw_hyperedges]
    kept_evidence = [str(o.get("evidence") or "") for o in observations]
    evidence_kept = sum(1 for text in raw_evidence if text and text in kept_evidence)
    evidence_nonempty = sum(1 for text in raw_evidence if text)

    norm_counts = Counter((v or {}).get("status", "unknown") for v in normalization.values())
    final_norm_counts = Counter(
        str((u.get("properties") or {}).get("normalization_status") or "unknown")
        for u in entity_units
    )
    merged_count = sum(1 for r in id_map if r.get("status") == C.STATUS_MERGED)
    entities_after = len(entity_units)
    relations_after = len(relation_units)
    hyperedges_after = len(hyperedge_units)
    active_entities = sum(1 for u in entity_units if u.get("status") == C.STATUS_ACTIVE)
    active_relations = sum(1 for u in relation_units if u.get("status") == C.STATUS_ACTIVE)
    active_hyperedges = sum(1 for u in hyperedge_units if u.get("status") == C.STATUS_ACTIVE)
    report = {
        "raw_dir": str(raw_dir),
        "out": str(out_path),
        "papers": loaded["papers"],
        "entities_raw": len(raw_entities),
        "entities_before": len(raw_entities),
        "entities_after": entities_after,
        "entities": entities_after,
        "active_entities": active_entities,
        "relations_raw": len(raw_relations),
        "relations_before": len(raw_relations),
        "relations_after": relations_after,
        "relations": relations_after,
        "active_relations": active_relations,
        "hyperedges_raw": len(raw_hyperedges),
        "hyperedges_before": len(raw_hyperedges),
        "hyperedges_after": hyperedges_after,
        "hyperedges": hyperedges_after,
        "active_hyperedges": active_hyperedges,
        "observations": len(observations),
        "merge_log": len(merge_log),
        "merge_map_size": merged_count,
        "id_map_size": len(id_map),
        "merge_candidates": len(merge_candidates),
        "id_map": len(id_map),
        "missing_id_map": len(missing_id_map),
        "extra_id_map": len(extra_id_map),
        "candidate_terms_hit": candidate_terms_hit,
        "missing_normalization_cache": missing_cache,
        "missing_candidate_terms": len(missing_terms),
        "dangling_relations": sum(1 for u in relation_units if u.get("status") == "dangling"),
        "degenerate_relations": sum(1 for u in relation_units if u.get("status") == "degenerate_self"),
        "degenerate_hyperedges": sum(1 for u in hyperedge_units if u.get("status") == C.STATUS_DEGENERATE),
        "dangling_hyperedges": sum(1 for u in hyperedge_units if u.get("status") == "dangling"),
        "evidence_nonempty": evidence_nonempty,
        "evidence_kept": evidence_kept,
        "normalization": norm_stats,
        "normalization_run": norm_stats,
        "normalization_status": dict(final_norm_counts),
        "normalization_status_raw": dict(norm_counts),
        "normalization_low_confidence_demoted": norm_counts.get("unmapped_below_threshold", 0),
        "dedup_mode": dedup_mode,
        "identity_basis": "name_type_exact",
        "ontology_conflicts": entity_meta.get("ontology_conflicts", 0),
        "llm": llm_stats,
        "dedup": {
            "mode": dedup_mode,
            "entity_merged_members": sum(len(u.get("merged_from") or []) for u in entity_units),
            "relation_merged_members": sum(len(u.get("merged_from") or []) for u in relation_units),
            "hyperedge_merged_members": sum(len(u.get("merged_from") or []) for u in hyperedge_units),
            "merge_log": len(merge_log),
            "candidates": dict(Counter(str(c.get("status") or "") for c in merge_candidates)),
            "by_kind": dedup_stats,
        },
        "counts": store.counts(),
        "db_counts": store.counts(),
        "bundle_dir": str(store.bundle_dir),
        "db_path": str(store.db_path),
        "schema_version": C.SCHEMA_VERSION,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "manifest_counts": manifest.get("counts") or {},
    }
    write_json(Path(out_path).with_suffix(".report.json"), report)
    return report

__all__ = ["resolve_core"]
