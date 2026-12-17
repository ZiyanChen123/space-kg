"""resolved-graph 增量更新基础设施。"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import contracts as C
from .resolved_store import ResolvedBundleStore
from .storage import load_resolved_kg

@dataclass
class UpdateConfig:
    base: str | Path
    raw_dir: str | Path
    out: str | Path
    candidates: Optional[str | Path] = None
    normalize_cache: Optional[str | Path] = None
    decision_cache: Optional[str | Path] = None
    normalize_mode: str = "auto"
    min_confidence: float = 0.6
    dedup_mode: str = "off"
    require_normalize_cache: bool = True
    no_entity_normalization: bool = False
    concurrency: Optional[int] = None
    prune_deleted: bool = False
    keep_delta: bool = False
    dry_run: bool = False

def _unit_key(unit: Dict[str, Any]) -> Tuple[str, str]:
    return str(unit.get("kind") or ""), str(unit.get("id") or "")

def _raw_paper_stems(raw_dir: str | Path) -> Set[str]:
    root = Path(raw_dir)
    out = set()
    for path in root.glob("*.json"):
        if path.name in {"build_summary.json", "manifest.json"}:
            continue
        if path.name.endswith(".error.json"):
            continue
        out.add(path.stem)
    return out

def _paper_index(raw_units: Sequence[Dict[str, Any]]) -> Tuple[Set[str], Dict[str, str]]:
    stems: Set[str] = set()
    paper_id_by_stem: Dict[str, str] = {}
    for row in raw_units or []:
        stem = str(row.get("paper_file") or "")
        if not stem:
            continue
        stems.add(stem)
        paper_id = str(row.get("paper_id") or "")
        if paper_id:
            paper_id_by_stem.setdefault(stem, paper_id)
    return stems, paper_id_by_stem

def _quality_summary(observations: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows = [o for o in observations if isinstance(o, dict)]
    if not rows:
        return {"observations": 0}
    qualities = [o.get("quality") or {} for o in rows]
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
        "sort_key": [
            "verdict_rank",
            "score",
            "confidence",
            "clarity",
            "source_rank",
            "file",
            "chunk_id",
            "raw_id",
        ],
    }

def _provenance(observations: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    papers = sorted({str(o.get("paper_id") or "") for o in observations if o.get("paper_id")})
    files = sorted({str(o.get("file") or "") for o in observations if o.get("file")})
    chunk_ids = sorted({int(c) for o in observations for c in (o.get("chunk_ids") or [])})
    return {"papers": papers, "files": files, "chunk_ids": chunk_ids}

def _merge_observations(
    old: Dict[str, Any], new: Dict[str, Any]
) -> Tuple[Dict[str, Dict[str, Any]], bool]:
    merged: Dict[str, Dict[str, Any]] = {}
    for unit in (old, new):
        for obs in C.collect_observations(unit):
            oid = str(obs.get("observation_id") or "")
            if oid:
                merged[oid] = obs
    old_ids = {str(o.get("observation_id") or "") for o in C.collect_observations(old)}
    return merged, any(oid not in old_ids for oid in merged)

def _merge_unit(old: Dict[str, Any], new: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    observations, obs_changed = _merge_observations(old, new)

    audit_fields = ("merged_from", "merge_history", "properties", "source_files", "merge_candidates")
    field_changed = False
    if not obs_changed:
        for field in audit_fields:
            if json.dumps(old.get(field), ensure_ascii=False, sort_keys=True, default=str) != json.dumps(
                new.get(field), ensure_ascii=False, sort_keys=True, default=str
            ):
                field_changed = True
                break
    if not obs_changed and not field_changed:
        return old, False

    merged = dict(old)
    rows = list(observations.values())
    merged["source_files"] = C.build_source_files(rows)
    merged["observations"] = sorted(observations)
    merged["quality_summary"] = _quality_summary(rows)
    best = min(rows, key=lambda o: tuple(o.get("sort_key") or [0])) if rows else {}
    if best:
        merged["quality"] = best.get("quality") or {}
    merged["provenance"] = _provenance(rows)

    merged_from: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for item in list(old.get("merged_from") or []) + list(new.get("merged_from") or []):
        key = (str(item.get("raw_id") or ""), str(item.get("merge_id") or ""))
        merged_from[key] = item
    merged["merged_from"] = list(merged_from.values())

    history: Dict[str, Dict[str, Any]] = {}
    for item in list(old.get("merge_history") or []) + list(new.get("merge_history") or []):
        key = str(item.get("merge_id") or "")
        if key:
            history[key] = item
    merged["merge_history"] = list(history.values())

    candidates = list(dict.fromkeys(
        list(old.get("merge_candidates") or []) + list(new.get("merge_candidates") or [])
    ))
    merged["merge_candidates"] = candidates

    conflicts: Dict[str, Dict[str, Any]] = {}
    for item in list(old.get("conflicts") or []) + list(new.get("conflicts") or []):
        key = str(item.get("conflict_id") or "")
        if key:
            conflicts[key] = item
    merged["conflicts"] = list(conflicts.values())

    properties = dict(old.get("properties") or {})
    properties.update(new.get("properties") or {})
    properties["observation_count"] = len(rows)
    merged["properties"] = properties

    old_status = old.get("status") or C.STATUS_ACTIVE
    new_status = new.get("status") or C.STATUS_ACTIVE
    if old_status in (C.STATUS_PRUNED, C.STATUS_ARCHIVED):
        merged["status"] = old_status
    elif new_status == C.STATUS_ACTIVE or old_status == C.STATUS_ACTIVE:
        merged["status"] = C.STATUS_ACTIVE
    else:
        merged["status"] = old_status
    merged["version"] = C.content_version(merged)
    return merged, True

def _upsert_rows(
    base_rows: Sequence[Dict[str, Any]],
    delta_rows: Sequence[Dict[str, Any]],
    key_fn,
) -> Tuple[List[Dict[str, Any]], int, int, int]:
    """按 key 合并；返回 (rows, added, updated, unchanged)。"""
    rows: Dict[Any, Dict[str, Any]] = {}
    order: List[Any] = []
    for row in base_rows:
        key = key_fn(row)
        if key not in rows:
            order.append(key)
        rows[key] = row
    added = updated = unchanged = 0
    for row in delta_rows:
        key = key_fn(row)
        if key not in rows:
            added += 1
            order.append(key)
            rows[key] = row
        else:
            old = rows[key]
            marker_old = json.dumps(old, ensure_ascii=False, sort_keys=True)
            marker_new = json.dumps(row, ensure_ascii=False, sort_keys=True)
            if marker_old != marker_new:
                updated += 1
                rows[key] = {**old, **row}
            else:
                unchanged += 1
    return [rows[key] for key in order], added, updated, unchanged

def _merge_candidates(
    base_rows: Sequence[Dict[str, Any]], delta_rows: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for row in base_rows:
        cid = str(row.get("candidate_id") or "")
        if not cid:
            continue
        if cid not in rows:
            order.append(cid)
        rows[cid] = dict(row)
    for row in delta_rows:
        cid = str(row.get("candidate_id") or "")
        if not cid:
            continue
        if cid not in rows:
            order.append(cid)
            rows[cid] = dict(row)
        else:
            rows[cid]["occurrences"] = int(rows[cid].get("occurrences") or 1) + int(
                row.get("occurrences") or 1
            )
    return [rows[cid] for cid in order]

def _archive_missing_units(
    units: List[Dict[str, Any]],
    current_paper_ids: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """把所有来源论文都已消失的 active 单元标 archived，并向关系/超边级联。"""
    archived: List[Dict[str, Any]] = []
    archived_entities: Set[str] = set()

    for unit in units:
        if unit.get("kind") != "entity" or (unit.get("status") or C.STATUS_ACTIVE) != C.STATUS_ACTIVE:
            continue
        papers = set((unit.get("provenance") or {}).get("papers") or [])
        if papers and papers.isdisjoint(current_paper_ids):
            unit["status"] = C.STATUS_ARCHIVED
            unit["archived_reason"] = "all_source_papers_missing"
            archived_entities.add(str(unit.get("id")))
            archived.append({"kind": "entity", "id": str(unit.get("id")), "change": "archived"})

    def cascade(kind: str) -> None:
        for unit in units:
            if unit.get("kind") != kind or (unit.get("status") or C.STATUS_ACTIVE) != C.STATUS_ACTIVE:
                continue
            if kind == "relation":
                hit = (
                    str(unit.get("head_id") or "") in archived_entities
                    or str(unit.get("tail_id") or "") in archived_entities
                )
            else:
                hit = any(
                    str(m.get("entity_id") or "") in archived_entities
                    for m in (unit.get("members") or [])
                )
            if hit:
                unit["status"] = C.STATUS_ARCHIVED
                unit["archived_reason"] = "endpoint_or_member_archived"
                archived.append(
                    {"kind": kind, "id": str(unit.get("id")), "change": "archived"}
                )

    cascade("relation")
    cascade("hyperedge")
    return units, archived

def plan_update(
    base: Dict[str, Any],
    raw_dir: str | Path,
    *,
    prune_deleted: bool = False,
) -> Dict[str, Any]:
    known_stems, paper_id_by_stem = _paper_index(base.get("raw_units") or [])
    current_stems = _raw_paper_stems(raw_dir)
    delta_stems = sorted(current_stems - known_stems)
    deleted_stems = sorted(known_stems - current_stems) if prune_deleted else []
    current_paper_ids = {
        paper_id_by_stem[stem] for stem in current_stems if stem in paper_id_by_stem
    }
    return {
        "known_stems": known_stems,
        "paper_id_by_stem": paper_id_by_stem,
        "current_stems": current_stems,
        "delta_stems": delta_stems,
        "deleted_stems": deleted_stems,
        "current_paper_ids": current_paper_ids,
    }

def _empty_delta() -> Dict[str, Any]:
    return {
        "entity_units": [],
        "relation_units": [],
        "hyperedge_units": [],
        "raw_units": [],
        "id_map": [],
        "merge_log": [],
        "conflict_log": [],
        "merge_candidates": [],
    }

async def update_bundle(config: UpdateConfig) -> Dict[str, Any]:
    base_path = Path(config.base)
    raw_dir = Path(config.raw_dir)
    out_path = Path(config.out)
    if config.dedup_mode != "off":
        raise ValueError(
            "增量更新当前只支持 dedup_mode=off；跨批次实体链接属于去重策略，尚未接入"
        )

    base = load_resolved_kg(
        base_path,
        include_raw=True,
        include_merged=True,
        include_rejected=True,
    )
    plan = plan_update(base, raw_dir, prune_deleted=config.prune_deleted)
    delta_stems: List[str] = plan["delta_stems"]
    deleted_stems: List[str] = plan["deleted_stems"]

    delta = _empty_delta()
    delta_report: Dict[str, Any] = {}
    temp_root: Optional[Path] = None
    changed: List[Dict[str, Any]] = []

    if delta_stems:
        from .resolve_core import resolve_core

        temp_root = Path(tempfile.mkdtemp(prefix="spacekg_incremental_"))
        delta_out = temp_root / "delta.db"
        try:
            delta_report = await resolve_core(
                raw_dir,
                delta_out,
                config.candidates,
                normalize_cache_dir=config.normalize_cache,
                require_normalize_cache=config.require_normalize_cache and bool(config.normalize_cache),
                min_confidence=config.min_confidence,
                no_entity_normalization=config.no_entity_normalization,
                decision_cache_path=config.decision_cache,
                normalization_mode=config.normalize_mode,
                concurrency=config.concurrency,
                dedup_mode="off",
                only_papers=set(delta_stems),
            )
            delta = load_resolved_kg(
                delta_out,
                include_raw=True,
                include_merged=True,
                include_rejected=True,
            )
        except Exception:
            if not config.keep_delta:
                shutil.rmtree(temp_root, ignore_errors=True)
            raise

    base_units = base["entity_units"] + base["relation_units"] + base["hyperedge_units"]
    delta_units = delta["entity_units"] + delta["relation_units"] + delta["hyperedge_units"]

    units_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    order: List[Tuple[str, str]] = []
    for unit in base_units:
        key = _unit_key(unit)
        if key not in units_by_key:
            order.append(key)
        units_by_key[key] = unit

    added = updated = unchanged = 0
    for unit in delta_units:
        key = _unit_key(unit)
        if key not in units_by_key:
            added += 1
            order.append(key)
            units_by_key[key] = unit
            changed.append({"kind": key[0], "id": key[1], "change": "added"})
        else:
            merged_unit, did_change = _merge_unit(units_by_key[key], unit)
            if did_change:
                updated += 1
                changed.append({"kind": key[0], "id": key[1], "change": "updated"})
            else:
                unchanged += 1
            units_by_key[key] = merged_unit

    units = [units_by_key[key] for key in order]
    archived: List[Dict[str, Any]] = []
    if config.prune_deleted and deleted_stems:
        current_paper_ids = set(plan["current_paper_ids"])
        for stem in delta_stems:
            paper_id = plan["paper_id_by_stem"].get(stem)
            if paper_id:
                current_paper_ids.add(paper_id)
        units, archived = _archive_missing_units(units, current_paper_ids)
        changed.extend(archived)

    id_map, id_added, id_updated, id_unchanged = _upsert_rows(
        base.get("id_map") or [],
        delta.get("id_map") or [],
        key_fn=lambda row: (str(row.get("raw_kind") or ""), str(row.get("raw_id") or "")),
    )
    merge_log, log_added, log_updated, _ = _upsert_rows(
        base.get("merge_log") or [],
        delta.get("merge_log") or [],
        key_fn=lambda row: str(row.get("merge_id") or ""),
    )
    conflict_log, conflict_added, conflict_updated, _ = _upsert_rows(
        base.get("conflict_log") or [],
        delta.get("conflict_log") or [],
        key_fn=lambda row: str(row.get("conflict_id") or ""),
    )
    raw_units, raw_added, raw_updated, _ = _upsert_rows(
        base.get("raw_units") or [],
        delta.get("raw_units") or [],
        key_fn=lambda row: (str(row.get("raw_kind") or ""), str(row.get("raw_id") or "")),
    )
    merge_candidates = _merge_candidates(
        base.get("merge_candidates") or [],
        delta.get("merge_candidates") or [],
    )

    obs_by_id: Dict[str, Dict[str, Any]] = {}
    for unit in base_units + delta_units:
        for obs in C.collect_observations(unit):
            oid = str(obs.get("observation_id") or "")
            if oid:
                obs_by_id[oid] = obs

    observations: List[Dict[str, Any]] = []
    seen_obs = set()
    missing_obs: List[str] = []
    for unit in units:
        ids = [str(x) for x in (unit.get("observations") or []) if x]
        if not ids:
            ids = [
                str(obs.get("observation_id") or "")
                for obs in C.collect_observations(unit)
                if obs.get("observation_id")
            ]
        for oid in ids:
            obs = obs_by_id.get(oid)
            if not obs:
                missing_obs.append(oid)
                continue
            if oid not in seen_obs:
                seen_obs.add(oid)
                observations.append(obs)

    counts = Counter()
    for unit in units:
        if (unit.get("status") or C.STATUS_ACTIVE) == C.STATUS_ACTIVE:
            counts[unit.get("kind")] += 1

    report: Dict[str, Any] = {
        "base": str(base_path),
        "raw_dir": str(raw_dir),
        "out": str(out_path),
        "papers": {
            "base": len(plan["known_stems"]),
            "current": len(plan["current_stems"]),
            "delta": len(delta_stems),
            "deleted": len(deleted_stems),
            "delta_sample": delta_stems[:10],
            "deleted_sample": deleted_stems[:10],
        },
        "changes": {
            "added": added,
            "updated": updated,
            "unchanged": unchanged,
            "archived": len(archived),
        },
        "id_map": {"added": id_added, "updated": id_updated, "unchanged": id_unchanged},
        "merge_log": {"added": log_added, "updated": log_updated},
        "conflict_log": {"added": conflict_added, "updated": conflict_updated},
        "raw_units": {"added": raw_added, "updated": raw_updated},
        "merge_candidates": len(merge_candidates),
        "missing_observations": len(missing_obs),
        "active_counts": dict(counts),
        "delta_resolve": {
            key: delta_report.get(key)
            for key in ("papers", "entities_raw", "relations_raw", "hyperedges_raw", "elapsed_seconds")
            if key in delta_report
        },
        "cross_batch_linking": "exact_name_type",
        "dry_run": bool(config.dry_run),
    }

    if config.dry_run:
        report["no_changes"] = not delta_stems and not archived
        return report

    if not delta_stems and not archived:
        report["no_changes"] = True
        return report

    meta = dict(base.get("meta") or {})
    generator = dict(meta.get("generator") or {})
    generator["incremental"] = {
        "base": str(base_path),
        "raw_dir": str(raw_dir),
        "delta_papers": len(delta_stems),
        "deleted_papers": len(deleted_stems),
        "cross_batch_linking": "exact_name_type",
        "dedup_mode": "off",
    }
    meta["generator"] = generator
    meta["incremental"] = generator["incremental"]

    source = dict(meta.get("source") or {})
    source["raw_dir"] = str(raw_dir)
    source["papers"] = len(plan["current_stems"])
    source["delta_papers"] = len(delta_stems)
    source["raw_units"] = {
        "entities": sum(1 for r in raw_units if r.get("raw_kind") == "entity"),
        "relations": sum(1 for r in raw_units if r.get("raw_kind") == "relation"),
        "hyperedges": sum(1 for r in raw_units if r.get("raw_kind") == "hyperedge"),
    }
    meta["source"] = source

    with ResolvedBundleStore(out_path) as store:
        write_units = []
        for unit in units:
            item = dict(unit)
            item["source_files"] = C.unembed_observations(unit.get("source_files") or [])
            write_units.append(item)
        manifest = store.write(
            units=write_units,
            observations=observations,
            id_map=id_map,
            merge_log=merge_log,
            conflict_log=conflict_log,
            merge_candidates=merge_candidates,
            raw_units=raw_units,
            meta=meta,
        )
        report["counts"] = manifest.get("counts") or {}
        report["bundle_dir"] = str(store.bundle_dir)
        report["db_path"] = str(store.db_path)
        report_path = store.bundle_dir.with_name(store.bundle_dir.name + ".update.json")
        changed_path = store.bundle_dir.with_name(
            store.bundle_dir.name + ".update.changed_units.jsonl"
        )
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with changed_path.open("w", encoding="utf-8") as handle:
            for row in changed:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["update_report"] = str(report_path)
    report["changed_units"] = str(changed_path)
    report["no_changes"] = False

    if temp_root is not None and not config.keep_delta:
        shutil.rmtree(temp_root, ignore_errors=True)
    return report

__all__ = ["UpdateConfig", "plan_update", "update_bundle"]

