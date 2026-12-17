"""Entity deduplication pipeline: rule-based pre-merge, blocking recall, LLM adjudication and iterative description recomputation."""

from __future__ import annotations

import asyncio
import logging
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from spacekg.kg import contracts as C
from spacekg.kg.storage import resolve_path

from . import judge as judge_mod
from . import ranking as ranking_mod
from . import summarize as summarize_mod
from .records import (
    CROSS_TYPE_MAX,
    LOW_ENTROPY_FLOOR,
    MAX_BLOCK_POSTINGS,
    MAX_STRONG_POSTINGS,
    RELATED_PENALTY,
    WEAK_LEXICAL_FLOOR,
    DecisionCache,
    build_record,
    block_keys,
    name_pair_similarity,
    ontology_ids,
    raw_ids,
)

logger = logging.getLogger("spacekg.dedup.pipeline")

#: 默认缓存目录（相对仓库根）；可用 env ``SPACEKG_DEDUP_CACHE_DIR`` 覆盖。
DEFAULT_CACHE_DIR = "cache/dedup"
#: 每批送进 LLM 的候选数（"每批取 top-20"）。
DEFAULT_BATCH_SIZE = 20

__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_BATCH_SIZE",
    "dedupe_entity_buckets",
    "merge_ontology_groups",
    "build_candidates",
    "apply_decisions",
]

# --------------------------------------------------------------------------- #
# 配置解析
# --------------------------------------------------------------------------- #
def resolve_cache_dir(cache_dir: str | Path = "") -> Path:
    """解析缓存目录：显式目录优先；默认值可被 env 覆盖（测试隔离用）。"""
    value = str(cache_dir or "").strip()
    if not value or value == DEFAULT_CACHE_DIR:
        value = os.getenv("SPACEKG_DEDUP_CACHE_DIR", "").strip() or DEFAULT_CACHE_DIR
    return resolve_path(value)

# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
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

def _unit_quality(unit: Dict[str, Any]) -> Tuple[float, float, float, int]:
    mean = (unit.get("quality_summary") or {}).get("mean") or {}
    return (
        float(mean.get("score") or 0.0),
        float(mean.get("confidence") or 0.0),
        float(mean.get("clarity") or 0.0),
        len(unit.get("observations") or []),
    )

# --------------------------------------------------------------------------- #
# 规则前置合并（union-find + id_map）
# --------------------------------------------------------------------------- #
def merge_ontology_groups(
    units: Sequence[Dict[str, Any]],
    id_map: List[Dict[str, Any]],
    obs_by_id: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """固定规则合并：同一 ontology id + 同类型，且桶内 id 唯一。"""
    groups: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    by_id = {str(u["id"]): u for u in units if u.get("id")}
    for unit in units:
        ids = ontology_ids(unit, obs_by_id)
        if len(ids) != 1:
            continue
        etype = str(
            (unit.get("identity") or {}).get("type")
            or (unit.get("canonical") or {}).get("type")
            or "Other"
        )
        groups[(next(iter(ids)), etype)].append(str(unit["id"]))

    parent: Dict[str, str] = {uid: uid for uid in by_id}

    def find(uid: str) -> str:
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for members in groups.values():
        for member in members[1:]:
            union(members[0], member)

    components: Dict[str, List[str]] = defaultdict(list)
    for uid in by_id:
        components[find(uid)].append(uid)

    alive = set(by_id)
    stats = Counter()
    for root, members in sorted(components.items()):
        if len(members) < 2:
            continue
        target_id = min(
            members,
            key=lambda uid: (tuple(by_id[uid].get("sort_key") or [0]), uid),
        )
        target = by_id[target_id]
        group_onto = sorted(ontology_ids(target, obs_by_id)) or [""]
        for source_id in sorted(members):
            if source_id == target_id or source_id not in alive:
                continue
            merge_id = _merge_unit_into(
                target,
                by_id[source_id],
                {"reason": f"same ontology id: {group_onto[0]}"},
                obs_by_id,
                policy="ontology_exact",
                decided_by="rules",
            )
            alive.discard(source_id)
            for entry in id_map:
                if entry.get("raw_kind") == "entity" and entry.get("canonical_id") == source_id:
                    entry["canonical_id"] = target_id
                    entry["status"] = C.STATUS_MERGED
                    entry["method"] = "dedup_group_ontology"
                    entry["merge_id"] = merge_id
                    entry["conflict_id"] = None
                    entry["reason"] = f"same ontology id: {group_onto[0]}"
            stats["merged"] += 1
        stats["groups"] += 1
    return [u for u in units if str(u["id"]) in alive], id_map, dict(stats)

# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
def build_candidates(
    records: Sequence[Dict[str, Any]],
    neighbours: Dict[str, Set[str]] | None = None,
    *,
    max_candidates: Optional[int] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """生成规则候选池：固定规则负责召回，嵌入只负责后续排序。

    - 定论通道（全名/本体/跨类型同名）直接进候选；
    - 半证据通道（前缀/缩写碰撞/token/trigram/包含）只按字面下限放行；
    - **默认不截断**（``max_candidates=None``）；显式传值只是向后兼容的调试开关。
    """
    neighbours = neighbours or {}
    strong_index: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    weak_index: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    by_id = {r["id"]: r for r in records}
    for record in records:
        strong_keys, weak_keys = block_keys(record)
        record["strong_keys"] = strong_keys
        record["weak_keys"] = weak_keys
        for kind, value in sorted(strong_keys):
            strong_index[(record["type"], kind, value)].append(record["id"])
        for kind, value in sorted(weak_keys):
            weak_index[(record["type"], kind, value)].append(record["id"])

    cross_index: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for record in records:
        for kind, value in sorted(record["strong_keys"]):
            if kind in ("n", "o", "a"):
                cross_index[(kind, value)].append(record["id"])

    out: Dict[str, List[Dict[str, Any]]] = {}
    stats = Counter()
    for bucket in records:
        channels: Dict[str, Set[str]] = defaultdict(set)
        for kind, value in sorted(bucket["strong_keys"]):
            ids = strong_index.get((bucket["type"], kind, value)) or []
            if len(ids) > MAX_STRONG_POSTINGS:
                stats["oversized_strong_keys"] += 1
                continue
            for cid in ids:
                if cid != bucket["id"]:
                    channels[cid].add(kind)
        for kind, value in sorted(bucket["weak_keys"]):
            ids = weak_index.get((bucket["type"], kind, value)) or []
            if len(ids) > MAX_BLOCK_POSTINGS:
                stats["oversized_weak_keys"] += 1
                continue
            for cid in ids:
                if cid != bucket["id"]:
                    channels[cid].add(kind)

        cross_hits: List[Tuple[str, str]] = []
        for kind, value in sorted(bucket["strong_keys"]):
            if kind not in ("n", "a", "o"):
                continue
            for cid in cross_index.get((kind, value)) or []:
                cand = by_id.get(cid)
                if cand is None or cid == bucket["id"] or cand["type"] == bucket["type"]:
                    continue
                if cid not in channels:
                    cross_hits.append((cid, kind))
        for cid, kind in sorted(dict.fromkeys(cross_hits))[:CROSS_TYPE_MAX]:
            channels[cid].add("x" if kind in ("n", "o") else "a")
            stats["cross_type_pairs"] += 1

        stats["max_pool"] = max(stats.get("max_pool", 0), len(channels))
        b_onto = set(bucket.get("ontology_ids") or [])
        candidate_rows: List[Dict[str, Any]] = []
        for cid in sorted(channels):
            hit_kinds = channels[cid]
            cand = by_id.get(cid)
            if cand is None:
                continue
            c_onto = set(cand.get("ontology_ids") or [])
            if b_onto and c_onto and not (b_onto & c_onto):
                stats["ontology_conflict_skipped"] += 1
                continue

            lex, same_alias = name_pair_similarity(bucket, cand)
            acr_expansion = bool(
                bucket["acronyms"] & cand["alias_keys"]
                or cand["acronyms"] & bucket["alias_keys"]
            )
            definitive = bool(hit_kinds & {"n", "o", "x"}) or acr_expansion
            digits_conflict = bool(
                bucket["digits"] and cand["digits"] and bucket["digits"] != cand["digits"]
            )
            floor = (
                LOW_ENTROPY_FLOOR
                if bucket["low_entropy"] or cand["low_entropy"]
                else WEAK_LEXICAL_FLOOR
            )
            if not definitive and (digits_conflict or lex < floor):
                stats["semi_evidence_rejected"] += 1
                continue
            if not definitive:
                stats["semi_evidence_admitted"] += 1

            related = cid in (neighbours.get(bucket["id"]) or set())
            bonus = 0.0
            if b_onto & c_onto:
                bonus += 0.04
            if "a" in hit_kinds:
                bonus += 0.02
            if "p" in hit_kinds:
                bonus += 0.01
            if cand["type"] == bucket["type"]:
                bonus += 0.04
            score = 0.96 * lex + bonus
            if related:
                score -= RELATED_PENALTY
                stats["related_penalised"] += 1

            candidate_rows.append(
                {
                    "kind": "entity",
                    "candidate_id": C.candidate_id("entity", bucket["id"], cid, "dedup_group"),
                    "bucket_id": bucket["id"],
                    "entity_id": cid,
                    "left_id": bucket["id"],
                    "right_id": cid,
                    "name": cand["name"],
                    "type": cand["type"],
                    "description": cand.get("description") or "",
                    "ontology_ids": cand.get("ontology_ids") or [],
                    "similarity": 0.0,
                    "string_similarity": round(lex, 4),
                    "score": round(score, 4),
                    "channels": sorted(hit_kinds),
                    "same_alias": same_alias,
                    "type_mismatch": cand["type"] != bucket["type"],
                    "related": related,
                    "low_entropy": bool(bucket["low_entropy"] or cand["low_entropy"]),
                    "method": "dedup_group",
                }
            )

        for row in candidate_rows:
            row["_must"] = bool(
                row["same_alias"]
                or row["string_similarity"] >= 0.95
                or bool(b_onto & set(row["ontology_ids"]))
            )
        candidate_rows.sort(
            key=lambda r: (not r["_must"], r["type_mismatch"], -r["score"], r["candidate_id"])
        )
        if max_candidates is not None and len(candidate_rows) > int(max_candidates):
            stats["truncated_buckets"] += 1
            candidate_rows = candidate_rows[: int(max_candidates)]
        for row in candidate_rows:
            row.pop("_must", None)
        if candidate_rows:
            out[bucket["id"]] = candidate_rows
            stats["candidate_pairs"] += len(candidate_rows)
        else:
            stats["buckets_without_candidates"] += 1
    return out, dict(stats)

# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
def _merge_unit_into(
    target: Dict[str, Any],
    source: Dict[str, Any],
    decision: Dict[str, Any],
    obs_by_id: Dict[str, Dict[str, Any]],
    *,
    policy: str = "",
    decided_by: str = "llm_group",
) -> str:
    source_obs = list(source.get("observations") or [])
    target["observations"] = list(dict.fromkeys(list(target.get("observations") or []) + source_obs))
    rows = [obs_by_id[oid] for oid in target["observations"] if oid in obs_by_id]
    target["source_files"] = C.build_source_files(rows)
    member_raw_ids = raw_ids(source, obs_by_id)
    policy = policy or f"group_{decision.get('decision', 'A')}"
    merge_id = C.merge_id("entity", target["id"], member_raw_ids, policy)
    for oid in source_obs:
        obs = obs_by_id.get(oid)
        if not obs:
            continue
        target.setdefault("merged_from", []).append(
            {
                "raw_id": obs.get("raw_id"),
                "raw_kind": obs.get("raw_kind"),
                "member_name": obs.get("name", ""),
                "method": policy,
                "reason": decision.get("reason", ""),
                "score": 1.0,
                "merge_id": merge_id,
                "observation_ids": [oid],
                "member_type": (source.get("identity") or {}).get("type"),
            }
        )
    target.setdefault("merge_history", []).append(
        {
            "merge_id": merge_id,
            "kind": "entity",
            "policy": policy,
            "target_id": target["id"],
            "member_raw_ids": member_raw_ids,
            "reason": decision.get("reason", ""),
            "decided_by": decided_by,
            "model": decision.get("model", ""),
            "prompt_version": judge_mod.CACHE_SIGNATURE,
            "created_at": C.now_iso(),
        }
    )
    target["merge_history"].extend(list(source.get("merge_history") or []))
    target_identity = target.setdefault("identity", {})
    aliases = list(target_identity.get("aliases") or [])
    for alias in (source.get("identity") or {}).get("aliases") or []:
        if alias and alias not in aliases:
            aliases.append(alias)
    source_name = (source.get("canonical") or {}).get("name")
    if source_name and source_name not in aliases:
        aliases.append(source_name)
    target_identity["aliases"] = aliases
    for key in ("normalized_id", "normalized_name"):
        if not target_identity.get(key) and (source.get("identity") or {}).get(key):
            target_identity[key] = source["identity"][key]
    target["quality_summary"] = _quality_summary(rows)
    target["version"] = C.content_version(target)
    return merge_id

def apply_decisions(
    units: Sequence[Dict[str, Any]],
    id_map: List[Dict[str, Any]],
    decisions: Sequence[Dict[str, Any]],
    obs_by_id: Dict[str, Dict[str, Any]],
    *,
    rep_map: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    unit_by_id = {str(u["id"]): u for u in units if u.get("id")}
    stats = Counter()
    if rep_map is not None:
        rep_map.update({uid: uid for uid in unit_by_id})

    edges: List[Dict[str, Any]] = []
    pair_hint: Dict[Tuple[str, str], str] = {}
    for row in decisions:
        pair = tuple(sorted((str(row["bucket_id"]), str(row["entity_id"]))))
        reason = row.get("reason", "")
        if judge_mod.subsumption_reason(reason) and not judge_mod.has_alias_evidence(reason):
            pair_hint[pair] = reason[:120]
    for row in decisions:
        pair = tuple(sorted((str(row["bucket_id"]), str(row["entity_id"]))))
        hint = pair_hint.get(pair)
        if hint:
            row["decision"] = "D"
            row["reason"] = ("subtype-guard(pair): " + hint)[:300]
            row["subtype_guard_pair"] = True
        if row["decision"] == "D":
            row["status"] = "rejected"
            stats["rejected"] += 1
            continue
        left = str(row["bucket_id"])
        right = str(row["entity_id"])
        if left not in unit_by_id or right not in unit_by_id or left == right:
            row["status"] = "skipped"
            stats["skipped_invalid"] += 1
            continue
        left_onto = ontology_ids(unit_by_id[left], obs_by_id)
        right_onto = ontology_ids(unit_by_id[right], obs_by_id)
        if left_onto and right_onto and not (left_onto & right_onto):
            row["status"] = "cannot_link"
            stats["cannot_link"] += 1
            continue
        row["status"] = "accepted"
        edges.append(row)

    parent: Dict[str, str] = {uid: uid for uid in unit_by_id}

    def find(uid: str) -> str:
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    blocked = {
        tuple(sorted((str(r["bucket_id"]), str(r["entity_id"]))))
        for r in decisions
        if str(r.get("decision") or "") == "D"
    }
    #: 每个单元"被判 D 的对手"集合 + 当前组件成员集合。
    #: 旧实现用 ``members(left) × members(right)`` 两两配对判断，复杂度
    #: O(边 × 组件²)；全量图一旦形成上万成员的大组件会非常慢。这里只遍历
    #: 较小一侧的成员、与另一侧集合取交集，语义等价（D 对是无序的）。
    blocked_partners: Dict[str, Set[str]] = defaultdict(set)
    for first, second in blocked:
        blocked_partners[first].add(second)
        blocked_partners[second].add(first)

    member_sets: Dict[str, Set[str]] = {uid: {uid} for uid in unit_by_id}

    def blocked_between(left_root: str, right_root: str) -> bool:
        left_members = member_sets.get(left_root) or set()
        right_members = member_sets.get(right_root) or set()
        if len(left_members) <= len(right_members):
            small, other = left_members, right_members
        else:
            small, other = right_members, left_members
        for member in small:
            partners = blocked_partners.get(member)
            if partners and (partners & other):
                return True
        return False

    for row in sorted(edges, key=lambda r: (str(r["bucket_id"]), str(r["entity_id"]))):
        left, right = find(str(row["bucket_id"])), find(str(row["entity_id"]))
        if left == right:
            continue
        if blocked_between(left, right):
            stats["blocked_by_reject"] += 1
            continue
        parent[right] = left
        member_sets.setdefault(left, set()).update(member_sets.pop(right, set()))

    components: Dict[str, List[str]] = defaultdict(list)
    for uid in sorted(unit_by_id):
        components[find(uid)].append(uid)

    best_edge: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in edges:
        pair = tuple(sorted((str(row["bucket_id"]), str(row["entity_id"]))))
        current = best_edge.get(pair)
        if current is None or float(row.get("score") or 0.0) > float(current.get("score") or 0.0):
            best_edge[pair] = row

    alive = set(unit_by_id)
    for member_ids in components.values():
        if len(member_ids) < 2:
            continue
        representative = sorted(
            member_ids,
            key=lambda uid: (
                -_unit_quality(unit_by_id[uid])[0],
                -_unit_quality(unit_by_id[uid])[1],
                -_unit_quality(unit_by_id[uid])[2],
                -_unit_quality(unit_by_id[uid])[3],
                uid,
            ),
        )[0]
        target = unit_by_id[representative]
        if rep_map is not None:
            for member in member_ids:
                rep_map[member] = representative
        for member in sorted(member_ids):
            if member == representative:
                continue
            row = best_edge.get(tuple(sorted((representative, member))))
            if row is None:
                row = {"reason": "same connected component", "model": ""}
            merge_id = _merge_unit_into(
                target,
                unit_by_id[member],
                {
                    "reason": (row or {}).get("reason") or "same component",
                    "model": (row or {}).get("model", ""),
                },
                obs_by_id,
                policy="group_cluster",
            )
            alive.discard(member)
            stats["merged"] += 1
            for entry in id_map:
                if entry.get("raw_kind") == "entity" and entry.get("canonical_id") == member:
                    entry["canonical_id"] = representative
                    entry["status"] = C.STATUS_MERGED
                    entry["method"] = "dedup_group"
                    entry["merge_id"] = merge_id
                    entry["conflict_id"] = None
                    entry["reason"] = (row or {}).get("reason", "same component")

    for row in edges:
        left, right = str(row["bucket_id"]), str(row["entity_id"])
        row["status"] = "merged" if (left not in alive or right not in alive or left == right) else "accepted"
    return [u for u in units if str(u.get("id")) in alive], id_map, dict(stats)

# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _absorb_record(
    group: Dict[str, Any],
    merged_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """把被判同的成员信息并进组视图：别名并集（名 + 成员别名）。

    类型保持锚点类型（类型标签本身噪声大，不参与判同）；别名并集保证下一次
    嵌入文本 ``Name / Type / Aliases`` 已含吸收成员别名。
    """
    aliases = list(group.get("aliases") or [])
    for record in merged_records:
        for value in [record.get("name"), *(record.get("aliases") or [])]:
            text = str(value or "").strip()
            if text and text not in aliases:
                aliases.append(text)
    return {
        **group,
        "aliases": aliases,
        "alias_keys": {C.name_key(value) for value in aliases if C.name_key(value)},
    }

def bucket_payload(
    summary: str,
    descriptions: Sequence[str],
    *,
    model: str,
    prompt_version: str = summarize_mod.CACHE_SIGNATURE,
    members: Sequence[str] = (),
) -> Dict[str, Any]:
    """A snapshot of the last group description of a bucket, written back by the finalisation step.

    ``members`` 是该 payload 覆盖的成员 unit id 集合（锚点 + 当时已吸收的成员）：
    收尾按 ``rep_map`` 找最终代表时，只有成员集合与最终组件完全一致的 payload 才能
    直接搬运；链式合并（A 吸收 B、B 吸收 C）时各桶 payload 都缺成员，需要重算。
    """
    return {
        "summary": str(summary or ""),
        "descriptions": len(descriptions),
        "model": str(model or ""),
        "prompt_version": str(prompt_version),
        "members": sorted({str(m) for m in members if str(m)}),
    }

async def _write_graph_summaries(
    units: Sequence[Dict[str, Any]],
    *,
    payloads: Dict[str, Dict[str, Any]],
    rep_map: Dict[str, str],
    obs_by_id: Dict[str, Dict[str, Any]],
    llm: Any,
    cache: Any,
    sem: asyncio.Semaphore,
    model: str,
    prompt_version: str = summarize_mod.CACHE_SIGNATURE,
    max_length: int = summarize_mod.DEFAULT_MAX_LENGTH,
    max_input_tokens: int = summarize_mod.DEFAULT_MAX_INPUT_TOKENS,
    refresh_cache: bool = False,
    call_counter: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """让最终图自带实体组全面描述（``canonical.summary``），尽量零额外 LLM 调用。"""
    #: 收尾阶段真实底层 LLM 调用次数（分块/多轮归并都算；缓存命中不算）。
    requests_before = int((call_counter or {}).get("calls") or 0)
    #: 最终代表 -> 该组件全部成员 unit id（``rep_map`` 的反向索引，即 apply 阶段
    #: 的所有合并来源）；没有组件信息时退化为代表自身。
    final_members: Dict[str, Set[str]] = {}
    for anchor, representative in (rep_map or {}).items():
        final_members.setdefault(str(representative), set()).add(str(anchor))

    payloads_by_anchor: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for anchor, payload in (payloads or {}).items():
        if payload and payload.get("summary"):
            payloads_by_anchor[str(anchor)].append(payload)

    def payload_matches(payload: Dict[str, Any], members: Set[str]) -> bool:
        """payload 的成员集合与最终组件**完全一致**才可复用。

        必须是最终代表自己桶里算出的描述（只有它保证 ``Entity: <代表名>`` 正确）；
        成员集合要完全相等而不是"包含"：链式合并时该桶只覆盖 A+B 而最终组是 A+B+C，
        直接搬运会缺 C 的描述；反过来多出被 D 阻断的成员时，会把不属于最终组的成员
        信息写进 summary。旧 payload 没有 ``members`` 字段时一律视为不覆盖，交给收尾
        用最终组重算。
        """
        recorded = {str(value) for value in payload.get("members") or [] if str(value)}
        return bool(recorded) and recorded == members

    targets: List[
        Tuple[Dict[str, Any], Optional[Dict[str, Any]], List[str], List[Dict[str, Any]]]
    ] = []
    coverage_miss = 0
    for unit in units:
        if (unit.get("kind") or "entity") != "entity":
            continue
        if (unit.get("status") or C.STATUS_ACTIVE) != C.STATUS_ACTIVE:
            continue
        descriptions = summarize_mod.descriptions_of(
            build_record(unit, obs_by_id), [], obs_by_id
        )
        if not descriptions:
            continue
        qualifies = bool(unit.get("merged_from")) or len(descriptions) >= 2
        if not qualifies:
            continue
        unit_id = str(unit.get("id") or "")
        members = final_members.get(unit_id) or {unit_id}
        anchor_payloads = payloads_by_anchor.get(unit_id) or []
        payload = next(
            (item for item in anchor_payloads if payload_matches(item, members)), None
        )
        if payload is None and anchor_payloads:
            #: 该代表锚点算过描述，但成员集合对不上最终组件 → 链式/跨桶归属冲突。
            coverage_miss += 1
        member_stubs = [
            {
                "name": str(item.get("member_name") or ""),
                "type": str(item.get("member_type") or ""),
            }
            for item in (unit.get("merged_from") or [])
        ]
        targets.append((unit, payload, descriptions, member_stubs))

    stats = {
        "graph_summary_targets": len(targets),
        "graph_summaries": 0,
        #: 去重过程中已算好的描述被直接搬过来的单元数（不产生调用）。
        "graph_summary_reused": 0,
        #: 代表锚点有 payload 但成员集合不覆盖最终组件 → 用最终组重算的簇数。
        "graph_summary_coverage_miss": coverage_miss,
        #: 单描述直接采用（无 LLM 调用，不能算进 graph_summary_llm_calls）。
        "graph_summary_direct": 0,
        #: 仅统计"最终组重算"真正发生的 LLM 调用 / 缓存命中。
        "graph_summary_llm_calls": 0,
        #: 上一条是"摘要请求次数"；这里是**真实底层调用次数**（分块 + 多轮归并）。
        "graph_summary_llm_requests": 0,
        "graph_summary_cache_hits": 0,
    }
    if not targets:
        return stats

    async def run(
        unit: Dict[str, Any],
        payload: Optional[Dict[str, Any]],
        descriptions: List[str],
        member_stubs: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], str, int, str, str, bool, bool, bool]:
        if payload is not None:
            return (
                unit,
                str(payload.get("summary") or ""),
                len(descriptions),
                str(payload.get("model") or model),
                str(payload.get("prompt_version") or prompt_version),
                False,
                True,
                False,
            )
        if len(descriptions) == 1:
            # 单一描述本身就是全面描述：不浪费一次 LLM 调用（也不计入 llm_calls）。
            return unit, descriptions[0], 1, model, prompt_version, False, False, True
        summary, from_cache = await summarize_mod.summarize_group(
            str(unit.get("id") or ""),
            build_record(unit, obs_by_id),
            member_stubs,
            obs_by_id,
            llm=llm,
            cache=cache,
            model=model,
            prompt_version=prompt_version,
            max_length=max_length,
            max_input_tokens=max_input_tokens,
            sem=sem,
            refresh_cache=refresh_cache,
            call_counter=call_counter,
        )
        return (
            unit,
            summary,
            len(descriptions),
            model,
            prompt_version,
            from_cache,
            False,
            False,
        )

    results = await asyncio.gather(*(run(*item) for item in targets))
    for unit, summary, described, used_model, used_prompt, from_cache, reused, direct in results:
        if not summary:
            continue
        canonical = unit.setdefault("canonical", {})
        canonical["summary"] = summary
        canonical["summary_meta"] = {
            "model": used_model,
            "prompt_version": used_prompt,
            "descriptions": int(described),
            "created_at": C.now_iso(),
        }
        unit["version"] = C.content_version(unit)
        stats["graph_summaries"] += 1
        if reused:
            stats["graph_summary_reused"] += 1
        elif direct:
            stats["graph_summary_direct"] += 1
        elif from_cache:
            stats["graph_summary_cache_hits"] += 1
        else:
            stats["graph_summary_llm_calls"] += 1
    if call_counter is not None:
        stats["graph_summary_llm_requests"] = int(
            (call_counter.get("calls") or 0)
        ) - requests_before
    return stats

async def dedupe_entity_buckets(
    units: Sequence[Dict[str, Any]],
    *,
    id_map: List[Dict[str, Any]],
    obs_by_id: Dict[str, Dict[str, Any]],
    llm_factory: Any,
    neighbours: Optional[Dict[str, Set[str]]] = None,
    concurrency: int = 8,
    batch_size: int = DEFAULT_BATCH_SIZE,
    embedding_model: str = "",
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh_cache: bool = False,
    max_rounds: Optional[int] = None,
    max_candidates: Optional[int] = None,
    detail: bool = False,
    summary_max_length: int = summarize_mod.DEFAULT_MAX_LENGTH,
    summary_max_input_tokens: int = summarize_mod.DEFAULT_MAX_INPUT_TOKENS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """实体桶去重主入口；返回 ``(units, id_map, candidates, stats)``。"""
    if llm_factory is None:
        raise RuntimeError("entity dedup requires an LLM factory (llm_factory=None)")
    round_size = max(1, int(batch_size or DEFAULT_BATCH_SIZE))
    only_active = [
        unit
        for unit in units
        if (unit.get("status") or C.STATUS_ACTIVE) == C.STATUS_ACTIVE
        and unit.get("kind") == "entity"
    ]
    if not only_active:
        return list(units), list(id_map), [], {"mode": "dedup_group", "records": 0}

    cache_root = resolve_cache_dir(cache_dir)
    active, id_map, onto_stats = merge_ontology_groups(only_active, id_map, obs_by_id)
    records = [build_record(unit, obs_by_id) for unit in active]
    if not records:
        return list(units), list(id_map), [], {
            "mode": "dedup_group",
            "records": 0,
            "ontology_merges": onto_stats.get("merged", 0),
        }
    record_by_id = {record["id"]: record for record in records}

    embedder = ranking_mod.Embedder(
        llm_factory,
        model=embedding_model,
        cache_path=cache_root / "embeddings.jsonl",
        refresh_cache=False,
    )
    summary_cache = summarize_mod.GroupSummaryCache(
        cache_root / summarize_mod.GROUP_SUMMARY_CACHE_FILE, refresh=refresh_cache
    )
    decision_cache = DecisionCache(
        cache_root / "decisions.jsonl", refresh=refresh_cache
    )
    llm = llm_factory.create(temperature=0.0)
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    #: 摘要路径的真实底层 LLM 调用计数（一次 summarize_group 可能分块/多轮，算多次）。
    summary_call_counter: Dict[str, int] = {"calls": 0}
    embedding_model_name = str(getattr(embedder, "model", "") or "")
    summary_model = str(
        getattr(llm_factory, "llm_model", "") or os.getenv("LLM_MODEL", "") or ""
    )

    try:
        vectors = await embedder.vectors([ranking_mod.embedding_text(r) for r in records])
        vectors_by_id = {record["id"]: vector for record, vector in zip(records, vectors)}
        candidate_map, recall_stats = build_candidates(
            records, neighbours or {}, max_candidates=max_candidates
        )

        async def resolve_bucket(
            record: Dict[str, Any],
            pool_rows: Sequence[Dict[str, Any]],
        ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Optional[Dict[str, Any]]]:
            local = Counter()
            group = dict(record)
            group_id = record["id"]
            absorbed_records: List[Dict[str, Any]] = []
            absorbed_names: List[str] = []
            group_description = ""
            #: 该桶最后一次算出的组全面描述 + 覆盖的成员 unit id（收尾按"锚点=
            #: 最终代表且成员集合=最终组件"搬运，否则由收尾用最终组重算）。
            last_payload: Optional[Dict[str, Any]] = None

            initial_descriptions = summarize_mod.descriptions_of(record, [], obs_by_id)
            if len(initial_descriptions) >= 2:
                group_description, from_cache = await summarize_mod.summarize_group(
                    group_id,
                    group,
                    [],
                    obs_by_id,
                    llm=llm,
                    cache=summary_cache,
                    model=summary_model,
                    max_length=summary_max_length,
                    max_input_tokens=summary_max_input_tokens,
                    sem=sem,
                    refresh_cache=refresh_cache,
                    call_counter=summary_call_counter,
                )
                last_payload = bucket_payload(
                    group_description,
                    initial_descriptions,
                    model=summary_model,
                    members=[group_id],
                )
                local["initial_summaries"] += 1
                local["summary_requests"] += 1
                if from_cache:
                    local["summary_cache_hits"] += 1
                else:
                    local["summaries"] += 1
                group_vector = await embedder.vector(ranking_mod.embedding_text(group))
            else:
                group_description = record.get("description") or ""
                group_vector = vectors_by_id.get(group_id)

            remaining: List[Tuple[Dict[str, Any], np.ndarray]] = [
                (row, vectors_by_id[row["entity_id"]])
                for row in pool_rows
                if row["entity_id"] in vectors_by_id and row["entity_id"] != group_id
            ]
            rows_out: List[Dict[str, Any]] = []
            batch_index = 0
            while remaining:
                if max_rounds is not None and batch_index >= int(max_rounds):
                    local["max_rounds_stopped"] += 1
                    break
                ranked = ranking_mod.rank_pairs(group_vector, remaining)
                batch = ranked[:round_size]
                remaining = [(row, vector) for row, vector, _score in ranked[round_size:]]
                for row, _vector, score in batch:
                    row["similarity"] = round(float(score), 4)
                    row["score"] = round(float(score), 4)
                batch_index += 1
                local["batches"] += 1
                batch_rows = [row for row, _vector, _score in batch]
                judged = await judge_mod.judge_batch(
                    group,
                    group_description,
                    [record_by_id[row["entity_id"]] for row in batch_rows],
                    llm=llm,
                    cache=decision_cache,
                    sem=sem,
                    member_names=absorbed_names,
                )
                merges: List[Dict[str, Any]] = []
                for row, verdict in zip(batch_rows, judged):
                    merged_row = {
                        **row,
                        "decision": verdict["decision"],
                        "reason": verdict["reason"],
                        "confidence": round(float(verdict["confidence"]), 4),
                        "from_cache": bool(verdict["from_cache"]),
                        "error": verdict.get("error", ""),
                        "batch": batch_index,
                        "round": batch_index,
                    }
                    rows_out.append(merged_row)
                    local["judged"] += 1
                    if verdict.get("error"):
                        local["errors"] += 1
                    if verdict["from_cache"]:
                        local["cache_hits"] += 1
                    if verdict["decision"] != "D":
                        merges.append(merged_row)

                if not merges:
                    local["stopped_no_merge"] += 1
                    break

                merged_records = [record_by_id[row["entity_id"]] for row in merges]
                absorbed_records.extend(merged_records)
                absorbed_names.extend(str(item.get("name") or "") for item in merged_records)
                group = _absorb_record(group, merged_records)
                group_descriptions = summarize_mod.descriptions_of(
                    group, absorbed_records, obs_by_id
                )
                group_description, from_cache = await summarize_mod.summarize_group(
                    group_id,
                    group,
                    absorbed_records,
                    obs_by_id,
                    llm=llm,
                    cache=summary_cache,
                    model=summary_model,
                    max_length=summary_max_length,
                    max_input_tokens=summary_max_input_tokens,
                    sem=sem,
                    refresh_cache=refresh_cache,
                    call_counter=summary_call_counter,
                )
                last_payload = bucket_payload(
                    group_description,
                    group_descriptions,
                    model=summary_model,
                    members=[group_id, *(str(item.get("id") or "") for item in absorbed_records)],
                )
                local["summary_requests"] += 1
                if from_cache:
                    local["summary_cache_hits"] += 1
                else:
                    local["summaries"] += 1
                group_vector = await embedder.vector(ranking_mod.embedding_text(group))
            return rows_out, dict(local), last_payload

        tasks = [
            resolve_bucket(record, candidate_map[record["id"]])
            for record in records
            if record["id"] in candidate_map
        ]
        resolved = await asyncio.gather(*tasks) if tasks else []
        decisions: List[Dict[str, Any]] = [row for rows, _local, _payload in resolved for row in rows]
        per_bucket: Dict[str, Dict[str, Any]] = {}
        payloads: Dict[str, Dict[str, Any]] = {}
        totals = Counter()
        resolved_ids = [record["id"] for record in records if record["id"] in candidate_map]
        for bucket_id, (_rows_out, local, payload) in zip(resolved_ids, resolved):
            per_bucket[bucket_id] = local
            totals.update(local)
            if payload:
                payloads[bucket_id] = payload

        rep_map: Dict[str, str] = {}
        active_units, id_map, apply_stats = apply_decisions(
            active, id_map, decisions, obs_by_id, rep_map=rep_map
        )
        graph_stats = await _write_graph_summaries(
            active_units,
            payloads=payloads,
            rep_map=rep_map,
            obs_by_id=obs_by_id,
            llm=llm,
            cache=summary_cache,
            sem=sem,
            model=summary_model,
            prompt_version=summarize_mod.CACHE_SIGNATURE,
            max_length=summary_max_length,
            max_input_tokens=summary_max_input_tokens,
            refresh_cache=refresh_cache,
            call_counter=summary_call_counter,
        )

        by_decision = Counter(str(row.get("decision") or "?") for row in decisions)
        stats: Dict[str, Any] = {
            "mode": "dedup_group",
            "records": len(records),
            "buckets_with_candidates": len(candidate_map),
            "candidate_pairs": sum(len(rows) for rows in candidate_map.values()),
            "batch_size": round_size,
            "max_rounds": max_rounds,
            "candidate_pool_capped": max_candidates is not None,
            "judged": len(decisions),
            "batches": totals.get("batches", 0),
            "rounds": totals.get("batches", 0),
            "A": by_decision.get("A", 0),
            "B": by_decision.get("B", 0),
            "C": by_decision.get("C", 0),
            "D": by_decision.get("D", 0),
            "cache_hits": totals.get("cache_hits", 0),
            "errors": totals.get("errors", 0),
            "summarize_calls": totals.get("summaries", 0),
            "summary_requests": totals.get("summary_requests", 0),
            #: 摘要路径真实底层 LLM 调用数（分块/多轮归并都算；缓存命中不算）。
            "summary_llm_requests": int(summary_call_counter.get("calls") or 0),
            "initial_summaries": totals.get("initial_summaries", 0),
            "summary_cache_hits": totals.get("summary_cache_hits", 0),
            "stopped_no_merge": totals.get("stopped_no_merge", 0),
            "max_rounds_stopped": totals.get("max_rounds_stopped", 0),
            "ontology_merges": onto_stats.get("merged", 0),
            "ontology_groups": onto_stats.get("groups", 0),
            "merged": apply_stats.get("merged", 0) + onto_stats.get("merged", 0),
            "llm_merged": apply_stats.get("merged", 0),
            "llm_batches_with_merge": sum(
                1 for local in per_bucket.values() if local.get("summary_requests", 0) > 0
            ),
            "rejected": apply_stats.get("rejected", 0),
            "blocked_by_reject": apply_stats.get("blocked_by_reject", 0),
            "embedding_model": embedding_model_name,
            "summary_model": summary_model,
            "summary_prompt_version": summarize_mod.CACHE_SIGNATURE,
            "cache_dir": str(cache_root),
            **graph_stats,
            **{f"recall_{key}": value for key, value in recall_stats.items()},
        }
        if detail:
            stats["buckets"] = per_bucket
        logger.info("[dedup] %s", {k: v for k, v in stats.items() if k != "buckets"})
        return active_units, id_map, decisions, stats
    finally:
        decision_cache.close()
        summary_cache.close()
        embedder.close()