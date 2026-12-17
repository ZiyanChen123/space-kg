"""resolved 图裁剪：按频次/度数/边权/LCC 标记 pruned，不物理删除。"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import contracts as C
from .resolved_store import ResolvedBundleStore
from .storage import load_resolved_kg

@dataclass
class PruneConfig:
    min_node_freq: int = 1
    max_node_freq_std: Optional[float] = None
    min_node_degree: int = 0
    max_node_degree_std: Optional[float] = None
    min_edge_weight_pct: float = 0.0
    remove_ego_nodes: bool = False
    lcc_only: bool = False
    count_hyperedges: bool = True
    filter_hyperedge_weight: bool = False

def _is_active(unit: Dict[str, Any]) -> bool:
    return (unit.get("status") or C.STATUS_ACTIVE) == C.STATUS_ACTIVE

def _entity_frequency(unit: Dict[str, Any]) -> int:
    summary = unit.get("quality_summary") or {}
    value = summary.get("observations")
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    return len(unit.get("observations") or [])

def _quality_score(unit: Dict[str, Any]) -> float:
    quality = unit.get("quality") or {}
    try:
        score = float(quality.get("score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    if score <= 0:
        try:
            confidence = float(quality.get("confidence") or 0.0)
            clarity = float(quality.get("clarity") or 0.0)
            score = 0.6 * confidence + 0.4 * clarity
        except (TypeError, ValueError):
            score = 0.0
    return score

def _unit_weight(unit: Dict[str, Any]) -> float:
    props = unit.get("properties") or {}
    try:
        support = max(int(props.get("observation_count") or 1), 1)
    except (TypeError, ValueError):
        support = 1
    score = _quality_score(unit)
    return support * max(score, 0.01)

def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    rows = sorted(float(v) for v in values)
    if len(rows) == 1:
        return rows[0]
    position = (len(rows) - 1) * max(0.0, min(float(pct), 100.0)) / 100.0
    lower = int(position)
    upper = min(lower + 1, len(rows) - 1)
    weight = position - lower
    return rows[lower] * (1 - weight) + rows[upper] * weight

def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, var ** 0.5

def _upper_threshold(values: Sequence[float], trim: Optional[float]) -> Optional[float]:
    if trim is None or not values:
        return None
    mean, std = _mean_std(values)
    return mean + float(trim) * std

class _UnionFind:
    def __init__(self) -> None:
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

    def union(self, left: str, right: str) -> None:
        rl, rr = self.find(left), self.find(right)
        if rl != rr:
            self.parent[rr] = rl

    def components(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for value in list(self.parent):
            out.setdefault(self.find(value), []).append(value)
        return out

def _largest_component(entity_ids: Sequence[str], relations: Sequence[Dict[str, Any]]) -> Optional[set]:
    edges = [
        (str(r.get("head_id") or ""), str(r.get("tail_id") or ""))
        for r in relations
        if r.get("head_id") and r.get("tail_id")
    ]
    if not edges:
        return None
    uf = _UnionFind()
    for eid in entity_ids:
        uf.add(eid)
    for head, tail in edges:
        uf.union(head, tail)
    groups = uf.components()
    if not groups:
        return None
    return set(max(groups.values(), key=len))

def compute_stats(units: Sequence[Dict[str, Any]], config: PruneConfig) -> Dict[str, Any]:
    """计算实体度数/频次，以及关系/超边边权，供裁剪决策和报告使用。"""
    entities = {str(u.get("id")): u for u in units if u.get("kind") == "entity" and _is_active(u)}
    relations = [u for u in units if u.get("kind") == "relation" and _is_active(u)]
    hyperedges = [u for u in units if u.get("kind") == "hyperedge" and _is_active(u)]

    degree: Dict[str, int] = {eid: 0 for eid in entities}
    for rel in relations:
        head, tail = str(rel.get("head_id") or ""), str(rel.get("tail_id") or "")
        if head in entities and tail in entities:
            if head != tail:
                degree[head] = degree.get(head, 0) + 1
                degree[tail] = degree.get(tail, 0) + 1
    if config.count_hyperedges:
        for hyper in hyperedges:
            seen = set()
            for member in hyper.get("members") or []:
                eid = str(member.get("entity_id") or "")
                if eid in entities and eid not in seen:
                    seen.add(eid)
                    degree[eid] = degree.get(eid, 0) + 1

    frequency = {eid: _entity_frequency(unit) for eid, unit in entities.items()}
    relation_weight = {str(r.get("id")): _unit_weight(r) for r in relations}
    hyperedge_weight = {str(h.get("id")): _unit_weight(h) for h in hyperedges}
    return {
        "entities": entities,
        "relations": relations,
        "hyperedges": hyperedges,
        "degree": degree,
        "frequency": frequency,
        "relation_weight": relation_weight,
        "hyperedge_weight": hyperedge_weight,
    }

def prune_units(
    units: Sequence[Dict[str, Any]],
    config: PruneConfig,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """返回 (units, prune_log, report)；不删除任何单元，只改 status。"""
    rows = [dict(u) for u in units]
    stats = compute_stats(rows, config)
    entities: Dict[str, Dict[str, Any]] = stats["entities"]
    relations: List[Dict[str, Any]] = stats["relations"]
    hyperedges: List[Dict[str, Any]] = stats["hyperedges"]
    degree: Dict[str, int] = stats["degree"]
    frequency: Dict[str, int] = stats["frequency"]

    decisions: Dict[str, List[Dict[str, Any]]] = {}
    warnings: List[str] = []

    def mark(eid: str, reason: str, value: Any, threshold: Any, details: Optional[Dict[str, Any]] = None) -> None:
        decisions.setdefault(eid, []).append(
            {
                "reason": reason,
                "metric": value,
                "threshold": threshold,
                "details": details or {},
            }
        )

    if config.remove_ego_nodes and degree:
        ego = max(sorted(degree), key=lambda eid: degree.get(eid, 0))
        mark(ego, "ego_node", degree.get(ego, 0), "max_degree")

    for eid in sorted(entities):
        deg = degree.get(eid, 0)
        if deg < config.min_node_degree:
            mark(eid, "low_degree", deg, config.min_node_degree)
    upper_degree = _upper_threshold(list(degree.values()), config.max_node_degree_std)
    if upper_degree is not None:
        for eid in sorted(entities):
            deg = degree.get(eid, 0)
            if deg > upper_degree:
                mark(eid, "high_degree", deg, round(upper_degree, 4))

    for eid in sorted(entities):
        freq = frequency.get(eid, 0)
        if freq < config.min_node_freq:
            mark(eid, "low_frequency", freq, config.min_node_freq)
    upper_freq = _upper_threshold(list(frequency.values()), config.max_node_freq_std)
    if upper_freq is not None:
        for eid in sorted(entities):
            freq = frequency.get(eid, 0)
            if freq > upper_freq:
                mark(eid, "high_frequency", freq, round(upper_freq, 4))

    entity_pruned = set(decisions)

    relation_decisions: Dict[str, List[Dict[str, Any]]] = {}

    def mark_relation(rid: str, reason: str, value: Any, threshold: Any, details: Optional[Dict[str, Any]] = None) -> None:
        relation_decisions.setdefault(rid, []).append(
            {"reason": reason, "metric": value, "threshold": threshold, "details": details or {}}
        )

    surviving_relations = []
    for rel in relations:
        rid = str(rel.get("id"))
        head, tail = str(rel.get("head_id") or ""), str(rel.get("tail_id") or "")
        pruned_endpoint = next((eid for eid in (head, tail) if eid in entity_pruned), "")
        if pruned_endpoint:
            mark_relation(rid, "endpoint_pruned", pruned_endpoint, "")
        else:
            surviving_relations.append(rel)

    if config.min_edge_weight_pct > 0 and surviving_relations:
        weights = [stats["relation_weight"].get(str(r.get("id")), 0.0) for r in surviving_relations]
        threshold = _percentile(weights, config.min_edge_weight_pct)
        for rel in surviving_relations:
            rid = str(rel.get("id"))
            weight = stats["relation_weight"].get(rid, 0.0)
            if weight < threshold:
                mark_relation(rid, "low_edge_weight", round(weight, 4), round(threshold, 4))
        surviving_relations = [
            r for r in surviving_relations if str(r.get("id")) not in relation_decisions
        ]

    if config.lcc_only:
        lcc = _largest_component(sorted(entities), surviving_relations)
        if lcc is None:
            warnings.append("lcc_only 已请求，但 active 二元关系为空，跳过 LCC 裁剪")
        else:
            for eid in sorted(entities):
                if eid not in lcc and eid not in entity_pruned:
                    mark(eid, "not_in_lcc", eid, "largest_component")
                    entity_pruned.add(eid)
            for rel in surviving_relations:
                rid = str(rel.get("id"))
                head, tail = str(rel.get("head_id") or ""), str(rel.get("tail_id") or "")
                endpoint = next((eid for eid in (head, tail) if eid in entity_pruned), "")
                if endpoint:
                    mark_relation(rid, "endpoint_pruned", endpoint, "")

    hyperedge_decisions: Dict[str, List[Dict[str, Any]]] = {}

    def mark_hyperedge(hid: str, reason: str, value: Any, threshold: Any, details: Optional[Dict[str, Any]] = None) -> None:
        hyperedge_decisions.setdefault(hid, []).append(
            {"reason": reason, "metric": value, "threshold": threshold, "details": details or {}}
        )

    surviving_hyperedges = []
    for hyper in hyperedges:
        hid = str(hyper.get("id"))
        pruned_member = next(
            (
                str(m.get("entity_id") or "")
                for m in (hyper.get("members") or [])
                if str(m.get("entity_id") or "") in entity_pruned
            ),
            "",
        )
        if pruned_member:
            mark_hyperedge(hid, "member_pruned", pruned_member, "")
        else:
            surviving_hyperedges.append(hyper)

    if config.filter_hyperedge_weight and config.min_edge_weight_pct > 0 and surviving_hyperedges:
        weights = [stats["hyperedge_weight"].get(str(h.get("id")), 0.0) for h in surviving_hyperedges]
        threshold = _percentile(weights, config.min_edge_weight_pct)
        for hyper in surviving_hyperedges:
            hid = str(hyper.get("id"))
            weight = stats["hyperedge_weight"].get(hid, 0.0)
            if weight < threshold:
                mark_hyperedge(hid, "low_edge_weight", round(weight, 4), round(threshold, 4))

    now = C.now_iso()
    prune_log: List[Dict[str, Any]] = []
    by_id = {str(u.get("id")): u for u in rows}

    def apply(unit_id: str, kind: str, reasons: List[Dict[str, Any]]) -> None:
        unit = by_id.get(unit_id)
        if not unit or not _is_active(unit):
            return
        unit["status"] = C.STATUS_PRUNED
        unit["pruning"] = {
            "pruned_at": now,
            "config": asdict(config),
            "reasons": reasons,
        }
        for item in reasons:
            prune_log.append(
                {
                    "kind": kind,
                    "id": unit_id,
                    "reason": item["reason"],
                    "metric": item["metric"],
                    "threshold": item["threshold"],
                    "details": item.get("details") or {},
                    "pruned_at": now,
                }
            )

    for eid in sorted(decisions):
        apply(eid, "entity", decisions[eid])
    for rid in sorted(relation_decisions):
        apply(rid, "relation", relation_decisions[rid])
    for hid in sorted(hyperedge_decisions):
        apply(hid, "hyperedge", hyperedge_decisions[hid])

    def active_counts() -> Dict[str, int]:
        return dict(Counter(u.get("kind") for u in rows if _is_active(u)))

    report = {
        "config": asdict(config),
        "counts_before": dict(
            Counter(u.get("kind") for u in units if _is_active(u))
        ),
        "counts_after": active_counts(),
        "pruned": {
            "entities": len(decisions),
            "relations": len(relation_decisions),
            "hyperedges": len(hyperedge_decisions),
        },
        "reasons": dict(
            Counter(item["reason"] for item in prune_log)
        ),
        "warnings": warnings,
    }
    return rows, prune_log, report

def prune_bundle(
    bundle: str | Path,
    out: str | Path,
    config: Optional[PruneConfig] = None,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """读取 resolved bundle/DB，裁剪后写到 ``out``；报告与日志写在 bundle 旁边。"""
    cfg = config or PruneConfig()
    kg = load_resolved_kg(
        bundle,
        include_raw=True,
        include_merged=True,
        include_rejected=True,
    )
    units = kg["entity_units"] + kg["relation_units"] + kg["hyperedge_units"]
    observations = []
    seen = set()
    for unit in units:
        for obs in C.collect_observations(unit):
            oid = obs.get("observation_id")
            if oid and oid not in seen:
                seen.add(oid)
                observations.append(obs)

    pruned_units, prune_log, report = prune_units(units, cfg)
    report.update({"bundle": str(bundle), "out": str(out), "dry_run": bool(dry_run)})
    if dry_run:
        return report

    meta = dict(kg.get("meta") or {})
    generator = dict(meta.get("generator") or {})
    generator["pruning"] = report["config"]
    meta["generator"] = generator
    meta["pruning"] = {
        "config": report["config"],
        "counts_before": report["counts_before"],
        "counts_after": report["counts_after"],
        "pruned": report["pruned"],
        "reasons": report["reasons"],
    }

    with ResolvedBundleStore(out) as store:
        write_units = []
        for unit in pruned_units:
            item = dict(unit)
            item["source_files"] = C.unembed_observations(unit.get("source_files") or [])
            write_units.append(item)
        manifest = store.write(
            units=write_units,
            observations=observations,
            id_map=kg["id_map"],
            merge_log=kg["merge_log"],
            conflict_log=kg["conflict_log"],
            merge_candidates=kg["merge_candidates"],
            raw_units=kg["raw_units"] or [],
            meta=meta,
        )
        report["counts"] = manifest.get("counts") or {}
        report["bundle_dir"] = str(store.bundle_dir)
        report["db_path"] = str(store.db_path)
        report_path = store.bundle_dir.with_name(store.bundle_dir.name + ".prune.json")
        log_path = store.bundle_dir.with_name(store.bundle_dir.name + ".prune.jsonl")
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with log_path.open("w", encoding="utf-8") as handle:
            for row in prune_log:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["prune_report"] = str(report_path)
    report["prune_log"] = str(log_path)
    return report

__all__ = ["PruneConfig", "compute_stats", "prune_bundle", "prune_units"]

