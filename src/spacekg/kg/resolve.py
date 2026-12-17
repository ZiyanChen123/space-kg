"""resolve 阶段的共享件：候选表、归一化步骤与逐篇聚合；合并/冲突编排在 resolve_core。"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from spacekg.evalkit.json_utils import iter_jsonl

from .records import PaperRecord
from .storage import RawStore, get_llm_factory

logger = logging.getLogger("kgnext.resolve")

def _key(name: str) -> str:
    return str(name or "").strip().lower()

def _result_token_totals(results: List[Any]) -> Tuple[Dict[str, int], Dict[str, int], int, Dict[str, int]]:
    """Sum per-result token ledgers, split by cache hit; dedupe shared objects."""
    new_tokens = {"prompt": 0, "completion": 0, "total": 0, "calls": 0,
                  "estimated_calls": 0}
    cached_tokens = dict(new_tokens)
    cached_missing = 0
    seen = set()
    for r in results:
        if r is None or id(r) in seen:
            continue
        seen.add(id(r))
        token_row = getattr(r, "tokens", None)
        if not isinstance(token_row, dict):
            if getattr(r, "from_cache", False):
                cached_missing += 1
            continue
        target = cached_tokens if getattr(r, "from_cache", False) else new_tokens
        for key in target:
            target[key] += int(token_row.get(key, 0) or 0)
    total = {
        key: int(new_tokens.get(key, 0) or 0) + int(cached_tokens.get(key, 0) or 0)
        for key in new_tokens
    }
    return new_tokens, cached_tokens, cached_missing, total

def _source_entries(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    from spacekg.agents.data_types import get_source_entries

    try:
        return list(get_source_entries(item) or [])
    except Exception:
        return list(item.get("source_files") or [])

def _merge_sources(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    from spacekg.agents.data_types import set_source_entries

    try:
        set_source_entries(dst, list(_source_entries(dst)) + list(_source_entries(src)))
    except Exception as exc:
        logger.warning("merge_sources failed (%s); dst=%r src=%r", exc, dst.get("name"), src.get("name"))
    dst.setdefault("original_names", [])
    for n in src.get("original_names") or []:
        if n and n not in dst["original_names"]:
            dst["original_names"].append(n)
    if src.get("name") and src["name"] != dst.get("name"):
        if src["name"] not in dst["original_names"]:
            dst["original_names"].append(src["name"])

class CandidateTable:
    """BioPortal candidates keyed by term; returns BioPortal-shaped matches."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.by_term: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.known_terms: set[str] = set()
        self._ids: Dict[str, set[str]] = defaultdict(set)
        self.loaded = 0
        if self.path.is_dir():
            self.paths = sorted(self.path.glob("*.jsonl"))
        elif self.path.is_file():
            self.paths = [self.path]
        else:
            self.paths = []
        for cache_path in self.paths:
            for line in iter_jsonl(cache_path.read_text(encoding="utf-8")):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                term = _key(row.get("name") or row.get("term") or "")
                if not term:
                    continue
                if str(row.get("status") or "ok").lower() != "ok" or row.get("error"):
                    continue
                self.known_terms.add(term)
                for c in row.get("candidates") or []:
                    cid = c.get("id") or c.get("@id") or ""
                    label = c.get("label") or c.get("prefLabel") or ""
                    if not cid or not label or cid in self._ids[term]:
                        continue
                    self._ids[term].add(cid)
                    definition = c.get("definition") or []
                    if isinstance(definition, str):
                        definition = [definition]
                    synonyms = c.get("synonyms") or c.get("synonym") or []
                    if isinstance(synonyms, str):
                        synonyms = [synonyms]
                    self.by_term[term].append(
                        {
                            "@id": cid,
                            "prefLabel": label,
                            "definition": definition,
                            "synonym": synonyms,
                            "cui": c.get("cui") or "",
                            "ontology": c.get("ontology") or "",
                            "score": c.get("score"),
                        }
                    )
                self.loaded += 1

    def missing_for(self, stems: List[str]) -> List[str]:
        present = {p.stem for p in self.paths}
        return [s for s in stems if s not in present]

    def is_known(self, term: str) -> bool:
        return _key(term) in self.known_terms

    def missing_terms_for(self, names: List[str]) -> List[str]:
        out: List[str] = []
        seen = set()
        for name in names:
            key = _key(name)
            if key and key not in seen and key not in self.known_terms:
                seen.add(key)
                out.append(str(name))
        return out

    async def search_term(self, term: str, max_results: int = 20) -> List[Dict[str, Any]]:
        return list(self.by_term.get(_key(term), []))[:max_results]

    async def close(self) -> None:
        return None

    def has(self, term: str) -> bool:
        return bool(self.by_term.get(_key(term)))

def _merge_entity_into(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    _merge_sources(dst, src)
    if len(src.get("description") or "") > len(dst.get("description") or ""):
        dst["description"] = src.get("description", "")
    if len(src.get("evidence_sentence") or "") > len(dst.get("evidence_sentence") or ""):
        dst["evidence_sentence"] = src.get("evidence_sentence", "")
    dst["occurrences"] = int(dst.get("occurrences", 1) or 1) + int(src.get("occurrences", 1) or 1)
    q1 = dst.get("quality") or {}
    q2 = src.get("quality") or {}
    if float(q2.get("confidence", 0.0) or 0.0) > float(q1.get("confidence", 0.0) or 0.0):
        dst["quality"] = q2
    sp = src.get("properties") or {}
    dp = dst.setdefault("properties", {})
    if sp.get("normalization_status") == "mapped" and dp.get("normalization_status") != "mapped":
        for k in (
            "normalization_status",
            "normalization_source",
            "normalization_ontology_id",
            "normalization_confidence",
        ):
            if k in sp:
                dp[k] = sp[k]
        dst["normalized_id"] = src.get("normalized_id")
        dst["normalized_name"] = src.get("normalized_name") or dst.get("name")

def aggregate_records(
    records: List[PaperRecord],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """把逐篇记录合成一张（按实体 id 去重的）全局表 + 全部边。"""
    entities_by_id: Dict[str, Dict[str, Any]] = {}
    binary: List[Dict[str, Any]] = []
    hyper: List[Dict[str, Any]] = []
    for rec in records:
        for e in rec.entities:
            eid = e.get("id") or f"{_key(e.get('name'))}|{e.get('type')}"
            if eid in entities_by_id:
                _merge_entity_into(entities_by_id[eid], e)
            else:
                entities_by_id[eid] = dict(e)
        binary.extend(dict(r) for r in rec.binary_relations)
        hyper.extend(dict(h) for h in rec.hyperedges)
    return list(entities_by_id.values()), binary, hyper

def _relation_index(
    binary: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """实体 (name, type) -> 该实体参与的边；同时保留 name-only 视图作回退。

    规范化时按 (name, type) 查，优先取类型一致的关系做上下文，减少把
    另一个同形实体（如 EGFR 基因 vs 受体）的边错当自证证据。
    """
    index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in binary:
        head, tail = _key(r.get("head")), _key(r.get("tail"))
        ht = _key(r.get("head_type"))
        tt = _key(r.get("tail_type"))
        if head:
            index[f"{head}|{ht}"].append(r)
            by_name[head].append(r)
        if tail and tail != head:
            index[f"{tail}|{tt}"].append(r)
            if _key(r.get("tail")) != head:
                by_name[tail].append(r)
    return index, by_name

def select_relations(
    index: Dict[str, List[Dict[str, Any]]],
    by_name: Dict[str, List[Dict[str, Any]]],
    name: str,
    etype: str = "",
    limit: int = 8,
    min_confidence: float = 0.5,
) -> List[Dict[str, Any]]:
    """给一个实体挑最多 ``limit`` 条边当上下文。

    取边策略：它是主语的边优先（能说明"这东西在句子里干什么"），其次按置信度排；
    置信度低于阈值的直接丢掉——关系是同一个模型抽的，用它自证容易放大错误。
    优先用 (name, type) 精确匹配；匹配不到再退回纯名字，避免丢失关系上下文。
    """
    key = _key(name)
    rows = index.get(f"{key}|{_key(etype)}") or by_name.get(key) or []

    def confidence_of(r: Dict[str, Any]) -> float:
        try:
            return float(r.get("confidence") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def rank(r: Dict[str, Any]) -> Tuple[int, float]:
        return (1 if _key(r.get("head")) == key else 0, confidence_of(r))

    seen = set()
    out: List[Dict[str, Any]] = []
    for r in sorted(rows, key=rank, reverse=True):
        conf = confidence_of(r)
        if conf < min_confidence:
            continue
        signature = (_key(r.get("head")), _key(r.get("relation")), _key(r.get("tail")))
        if signature in seen:
            continue
        seen.add(signature)
        out.append(r)
        if len(out) >= limit:
            break
    return out

def _write_normalization_snapshot(
    snapshot_dir: str | Path,
    *,
    records: List[PaperRecord],
    entities: List[Dict[str, Any]],
    results: List[Any],
    raw_dir: str | Path,
    candidates_path: str | Path,
) -> Dict[str, Any]:
    """把“每个实体一行”的规范化结果落盘，供 resolve 直接读取与人工核对。"""
    out = Path(snapshot_dir)
    out.mkdir(parents=True, exist_ok=True)
    paper_of: Dict[str, str] = {}
    for rec in records:
        stem = Path(rec.source_file).stem
        for entity in rec.entities:
            rid = str(entity.get("id") or "")
            if rid:
                paper_of.setdefault(rid, stem)

    rows: List[Dict[str, Any]] = []
    status_counts: Dict[str, int] = defaultdict(int)
    for entity, result in zip(entities, results):
        rid = str(entity.get("id") or "")
        row = {
            "paper": paper_of.get(rid, ""),
            "raw_id": rid,
            "name": str(entity.get("name") or ""),
            "type": str(entity.get("type") or ""),
            "normalized_name": getattr(result, "normalized_name", None) or "",
            "ontology_id": getattr(result, "ontology_id", "") or "",
            "cui": getattr(result, "cui", "") or "",
            "status": getattr(result, "status", "unmapped") or "unmapped",
            "source": getattr(result, "source", "none") or "none",
            "confidence": float(getattr(result, "confidence", 0.0) or 0.0),
            "matched_term": getattr(result, "matched_term", "") or "",
            "match_type": getattr(result, "match_type", "none") or "none",
            "expansion": getattr(result, "expansion", "") or "",
        }
        status_counts[row["status"]] += 1
        rows.append(row)
    rows.sort(key=lambda r: (r["paper"], r["raw_id"]))
    path = out / "normalized.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    manifest = {
        "raw_dir": str(raw_dir),
        "candidates": str(candidates_path),
        "entities": len(rows),
        "papers": len({r["paper"] for r in rows if r["paper"]}),
        "status": dict(sorted(status_counts.items())),
        "with_ontology_id": sum(1 for r in rows if r["ontology_id"]),
        "normalized": str(path),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info(
        "[normalize] 快照写入 %s：%d 实体，有本体 id %d 条",
        path, manifest["entities"], manifest["with_ontology_id"],
    )
    return manifest

async def run_normalization_step(
    raw_dir: str | Path,
    candidates_path: str | Path,
    *,
    concurrency: int | None = None,
    relation_limit: int = 8,
    decision_cache_path: str | Path | None = None,
    snapshot_dir: str | Path | None = None,
    shard: int = 0,
    shards: int = 1,
) -> Dict[str, Any]:
    """只跑规范化，不碰合并 / 去重 / 冲突。

    产物三份：``decisions.jsonl``（按内容键的判定缓存）、可选的
    ``normalized.jsonl`` 快照（每个 raw 实体一行）与 ``manifest.json``。
    之后 resolve 读 decisions 缓存；快照供人工核对与覆盖校验。
    """
    from collections import Counter

    from spacekg.agents.core.normalization import AsyncEntityNormalizer

    raw_store = RawStore(raw_dir)
    records = list(raw_store.iter_records())
    if not records:
        raise RuntimeError(f"no raw records in {raw_dir}")
    if shards > 1:
        if not 0 <= shard < shards:
            raise ValueError(f"invalid shard {shard}/{shards}")
        records.sort(key=lambda r: Path(r.source_file).stem)
        records = [r for i, r in enumerate(records) if i % shards == shard]
        if not records:
            raise RuntimeError(f"shard {shard}/{shards} 分不到任何论文")
    entities, binary, _hyper = aggregate_records(records)
    index, by_name = _relation_index(binary)

    table = CandidateTable(candidates_path)
    missing_papers = table.missing_for(
        [Path(r.source_file).stem for r in records if r.entities]
    )
    missing_terms = table.missing_terms_for([str(e.get("name") or "") for e in entities])
    if missing_papers or missing_terms:
        raise RuntimeError(
            "candidate cache incomplete: "
            f"missing_papers={len(missing_papers)} (e.g. {missing_papers[:3]}), "
            f"missing_terms={len(missing_terms)} (e.g. {missing_terms[:3]})"
        )
    normalizer = AsyncEntityNormalizer(
        bioportal_client=table,
        llm_factory=get_llm_factory(),
        decision_cache_path=decision_cache_path,
    )
    t0 = time.time()
    from spacekg.agents.llm_factory import usage_scope

    with usage_scope():
        results = await normalizer.normalize_entities_concurrent(
            entities,
            relations_for=lambda name, etype: select_relations(
                index, by_name, name, etype=etype, limit=relation_limit
            ),
            concurrency=concurrency,
        )
    decision_failures = normalizer.decision_failures
    decision_attempted = normalizer.decision_attempted
    await normalizer.close()
    if decision_failures:
        reason = getattr(normalizer, "abort_reason", "") or ""
        raise RuntimeError(
            "normalization judge failed for "
            f"{decision_failures}/{decision_attempted} entities; "
            + (f"提前中止：{reason}; " if reason else "")
            + "refusing to write a decision cache with silently unmapped entities"
        )
    if normalizer.search_errors or normalizer.search_misses:
        raise RuntimeError(
            f"candidate cache incomplete: misses={normalizer.search_misses}, "
            f"errors={normalizer.search_errors}; top up the cache before writing decisions"
        )

    counts = Counter()
    for r in results:
        if r is None:
            counts["skipped"] += 1
        else:
            counts[getattr(r, "status", "unmapped") or "unmapped"] += 1

    snapshot_info: Dict[str, Any] = {}
    if snapshot_dir:
        snapshot_info = _write_normalization_snapshot(
            snapshot_dir,
            records=records,
            entities=entities,
            results=results,
            raw_dir=raw_dir,
            candidates_path=candidates_path,
        )

    new_tokens, cached_tokens, cached_missing, tokens_total = _result_token_totals(results)
    report = {
        "raw_dir": str(raw_dir),
        "candidates": str(candidates_path),
        "papers": len(records),
        "entities": len(entities),
        "relations": len(binary),
        "normalization_status": dict(counts),
        "decision_cache": normalizer.decision_cache_size,
        "decision_attempted": decision_attempted,
        "decision_failures": decision_failures,
        "abort_reason": getattr(normalizer, "abort_reason", "") or "",
        "search_misses": normalizer.search_misses,
        "search_errors": normalizer.search_errors,
        "elapsed_seconds": round(time.time() - t0, 1),
        "tokens": new_tokens,
        "tokens_cached": cached_tokens,
        "cached_without_tokens": cached_missing,
        "tokens_total": tokens_total,
        "snapshot": snapshot_info,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report

async def resolve(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """resolve 入口：直接委托 ``resolve_core``，保持单一实现。"""
    from .resolve_core import resolve_core

    return await resolve_core(*args, **kwargs)

