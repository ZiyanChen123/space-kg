#!/usr/bin/env python
"""
stats_conflict.py — 事后冲突与重复检测（LLM 辅助分组）

新逻辑：
- 对每个候选组（共享相同头尾或高度重叠实体集合的成员），
  LLM 将其成员分为两组：
  1. same_fact_groups: 描述同一事实的成员（语义等价）
  2. conflict_groups: 逻辑矛盾的成员（不可共存）
- 重复事实数 = 每个 same_fact_groups 中除第一个外其余成员数之和
- 冲突事实数 = 所有 conflict_groups 中的成员数之和
- 残留率 = 上述数量 / 该类型知识单元总数（统一分母）

输出格式与论文 Table 4 对齐。

两个主要入口：
1. stats_conflict(kg_data) —— 仅扫描，不调用 LLM，供 generate_report 使用
2. run_analysis() —— 完整流程，支持 --llm 模式
"""

from __future__ import annotations

import sys
import json
import asyncio
import argparse
import logging
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
from collections import defaultdict

from dotenv import load_dotenv
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
# scripts/ 内部是平级 import：直接执行时脚本目录已在 sys.path[0]，
# 被 `import scripts.xxx` 引入时这里补上，两种入口都能解析。
sys.path.insert(0, str(Path(__file__).resolve().parent))

ENV_PATH = ROOT_DIR / "config" / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=True)

from pydantic import BaseModel, Field  # noqa: E402

from agent.analysis.kg_stats import load_kg, structural_counts  # noqa: E402
from agent.data_types import get_source_entries  # noqa: E402
from stats_pipeline import interception_rates  # noqa: E402

# langchain 与 agent.llm_factory 一律**延迟 import**（见 ConflictJudge），
# 以保证无 LLM 的轻量入口 ``stats_conflict(kg)`` 不会拉起 langchain 依赖。
if TYPE_CHECKING:
    from agent.llm_factory import LLMFactory

logger = logging.getLogger(__name__)

# ============================================================
# Pydantic 模型：LLM 输出结构
# ============================================================

class FactRecluster(BaseModel):
    """对候选组内事实的重分组结果"""
    same_fact_groups: List[List[int]] = Field(
        default_factory=list,
        description="Groups of members that state the same fact and should merge into one. "
                    "Output only groups of size >= 2, with 1-based indices."
    )
    conflict_groups: List[List[int]] = Field(
        default_factory=list,
        description="Groups of members that contradict each other and cannot coexist. "
                    "Output only groups of size >= 2, with 1-based indices."
    )
    reasoning: str = Field(default="", description="Short justification for the grouping")


# ============================================================
# 数据结构
# ============================================================

@dataclass
class CandidateGroup:
    """候选组（扫描阶段输出）"""
    group_type: str          # "binary" 或 "hyperedge"
    group_id: str
    members: List[Dict[str, Any]]
    context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "group_type": self.group_type,
            "group_id": self.group_id,
            "members": self.members,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "CandidateGroup":
        return cls(
            group_type=data["group_type"],
            group_id=data["group_id"],
            members=data.get("members", []),
            context=data.get("context", {}),
        )


# ============================================================
# LLM 提示词（英文）
# ============================================================

SYSTEM_PROMPT = """You are a knowledge graph fact grouping expert.
Your task is to group facts that share the same participants (head/tail entities or entity set).
For each group of facts, you need to perform two independent clustering tasks:
1. Group facts that describe the SAME fact (semantically equivalent) into same_fact_groups.
2. Group facts that are logically CONFLICTING (cannot both be true) into conflict_groups.
Output only indices (1-based). Each sublist must contain at least 2 indices.
If a fact is neither duplicate nor conflicting, do not include it in any group.
Return JSON with fields: same_fact_groups, conflict_groups, reasoning."""

def build_binary_group_prompt(group: CandidateGroup) -> str:
    members = group.members
    head = group.context.get("head", "N/A")
    tail = group.context.get("tail", "N/A")
    text = f"Facts sharing same head and tail:\nHead: {head}\nTail: {tail}\n\n"
    for i, m in enumerate(members, start=1):
        rel = m.get('relation', 'N/A')
        conf = m.get('confidence', 0.0)
        evi = m.get('evidence_sentence', 'N/A')[:150]
        text += f"[{i}] relation: {rel} (conf: {conf:.2f})\n   evidence: {evi}\n"
    text += "\nPlease perform two independent groupings based on semantic meaning:\n"
    text += "1. same_fact_groups: merge facts with equivalent meanings (synonyms).\n"
    text += "2. conflict_groups: merge facts that are logically contradictory.\n"
    text += "Output only 1-based indices, each group size >= 2."
    return text

def build_hyperedge_group_prompt(group: CandidateGroup) -> str:
    members = group.members
    entities = group.context.get("entities", [])
    entities_str = ", ".join(entities[:8])
    if len(entities) > 8:
        entities_str += f" ... (+{len(entities)-8} more)"
    text = f"Hyperedges sharing highly overlapping entity sets:\nEntities: {entities_str}\n"
    text += f"Match type: {group.context.get('match_type', 'unknown')}\n\n"
    for i, m in enumerate(members, start=1):
        desc = m.get('description', 'N/A')[:150]
        conf = m.get('confidence', 0.0)
        evi = m.get('evidence_sentence', 'N/A')[:150]
        text += f"[{i}] description: {desc}\n   conf: {conf:.2f}\n   evidence: {evi}\n"
    text += "\nPlease perform two independent groupings based on semantic meaning of the described process:\n"
    text += "1. same_fact_groups: merge hyperedges describing the same process/relationship.\n"
    text += "2. conflict_groups: merge hyperedges that are logically contradictory.\n"
    text += "Output only 1-based indices, each group size >= 2."
    return text


# ============================================================
# 扫描器
# ============================================================

class ConflictScanner:
    def __init__(self, kg_data: Dict, hyperedge_threshold: float = 0.5):
        self.kg_data = kg_data
        self.hyperedge_threshold = hyperedge_threshold
        self.kg_stats = self._get_kg_stats()

    def _get_kg_stats(self) -> Dict:
        counts = structural_counts(self.kg_data)
        return {
            "total_entities": counts["entity"],
            "total_binary": counts["binary"],
            "total_hyperedges": counts["hyperedge"],
        }

    def scan_all(self) -> Tuple[List[CandidateGroup], Dict]:
        entity_groups = self._scan_entities()
        binary_groups = self._scan_binary()
        hyperedge_groups = self._scan_hyperedges()
        hyperedge_fuzzy_groups = self._scan_hyperedges_fuzzy()
        all_hyper_groups = self._merge_hyperedge_groups(hyperedge_groups + hyperedge_fuzzy_groups)

        stats = {
            "entity_groups": len(entity_groups),
            "entity_members": sum(len(g.members) for g in entity_groups),
            "binary_groups": len(binary_groups),
            "binary_members": sum(len(g.members) for g in binary_groups),
            "hyperedge_groups": len(all_hyper_groups),
            "hyperedge_members": sum(len(g.members) for g in all_hyper_groups),
            "kg_stats": self.kg_stats,
        }
        all_groups = entity_groups + binary_groups + all_hyper_groups
        return all_groups, stats

    def _scan_entities(self) -> List[CandidateGroup]:
        entities = self.kg_data.get("knowledge_nodes", [])
        name_groups = defaultdict(list)
        for e in entities:
            name = e.get("name", "").strip().lower()
            if name:
                name_groups[name].append(e)
        groups = []
        for name, members in name_groups.items():
            if len(members) < 2:
                continue
            member_infos = [{
                "name": m.get("name", ""),
                "type": m.get("type", "Unknown"),
                "description": m.get("description", ""),
                "evidence_sentence": m.get("evidence_sentence", ""),
                "source_files": get_source_entries(m),
                "normalized_id": m.get("normalized_id", "N/A"),
            } for m in members]
            groups.append(CandidateGroup(
                group_type="entity",
                group_id=f"entity_{name[:30]}",
                members=member_infos,
                context={"name": name},
            ))
        return groups

    def _scan_binary(self) -> List[CandidateGroup]:
        relations = self.kg_data.get("binary_relations", [])
        groups_map = defaultdict(list)
        for r in relations:
            head = r.get("head", "").strip()
            tail = r.get("tail", "").strip()
            if head and tail:
                groups_map[(head.lower(), tail.lower())].append(r)
        groups = []
        for members in groups_map.values():
            if len(members) < 2:
                continue
            head = members[0].get("head", "")
            tail = members[0].get("tail", "")
            member_infos = [{
                "id": m.get("id", f"bin_{i}"),
                "relation": m.get("relation", ""),
                "confidence": m.get("confidence", 0.0),
                "clarity": m.get("clarity", 0.0),
                "evidence_sentence": m.get("evidence_sentence", ""),
                "source_files": get_source_entries(m),
            } for i, m in enumerate(members)]
            groups.append(CandidateGroup(
                group_type="binary",
                group_id=f"binary_{head}_{tail}"[:50],
                members=member_infos,
                context={"head": head, "tail": tail},
            ))
        return groups

    def _scan_hyperedges(self) -> List[CandidateGroup]:
        hyperedges = self.kg_data.get("hyperedges", [])
        groups_map = defaultdict(list)
        for h in hyperedges:
            entities = h.get("entities", [])
            if len(entities) >= 3:
                key = tuple(sorted([e.strip().lower() for e in entities if e]))
                if key:
                    groups_map[key].append(h)
        groups = []
        for entities_key, members in groups_map.items():
            if len(members) < 2:
                continue
            entities = members[0].get("entities", [])
            member_infos = [{
                "id": m.get("id", f"hyper_{i}"),
                "description": m.get("description", ""),
                "confidence": m.get("confidence", 0.0),
                "clarity": m.get("clarity", 0.0),
                "evidence_sentence": m.get("evidence_sentence", ""),
                "source_files": get_source_entries(m),
                "entities": m.get("entities", []),
            } for i, m in enumerate(members)]
            groups.append(CandidateGroup(
                group_type="hyperedge",
                group_id=f"hyperedge_exact_{'_'.join(entities_key[:3])}"[:50],
                members=member_infos,
                context={"entities": entities, "match_type": "exact"},
            ))
        return groups

    def _scan_hyperedges_fuzzy(self) -> List[CandidateGroup]:
        hyperedges = self.kg_data.get("hyperedges", [])
        if len(hyperedges) < 2:
            return []
        hyperedge_entities = []
        for idx, h in enumerate(hyperedges):
            entities = set([e.strip().lower() for e in h.get("entities", []) if e and e.strip()])
            if len(entities) >= 3:
                hyperedge_entities.append((idx, h, entities))
        if len(hyperedge_entities) < 2:
            return []
        n = len(hyperedge_entities)
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                _, _, set1 = hyperedge_entities[i]
                _, _, set2 = hyperedge_entities[j]
                if not set1 or not set2:
                    continue
                inter = len(set1 & set2)
                union_size = len(set1 | set2)
                jaccard = inter / union_size if union_size > 0 else 0.0
                if jaccard >= self.hyperedge_threshold:
                    pairs.append((i, j, jaccard))
        if not pairs:
            return []
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx
        for i, j, _ in pairs:
            union(i, j)
        groups_dict = defaultdict(list)
        for idx in range(n):
            groups_dict[find(idx)].append(idx)
        result = []
        for indices in groups_dict.values():
            if len(indices) < 2:
                continue
            members = []
            all_entities = set()
            for idx in indices:
                _, h, entities = hyperedge_entities[idx]
                members.append({
                    "id": h.get("id", f"hyper_fuzzy_{idx}"),
                    "description": h.get("description", ""),
                    "confidence": h.get("confidence", 0.0),
                    "clarity": h.get("clarity", 0.0),
                    "relevance": h.get("relevance", 0.0),
                    "evidence_sentence": h.get("evidence_sentence", ""),
                    "source_files": get_source_entries(h),
                    "entities": list(entities),
                })
                all_entities.update(entities)
            pair_sims = []
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    for p_i, p_j, sim in pairs:
                        if (p_i == indices[i] and p_j == indices[j]) or (p_i == indices[j] and p_j == indices[i]):
                            pair_sims.append(sim)
                            break
            avg_sim = sum(pair_sims) / len(pair_sims) if pair_sims else 0.0
            group_hash = hashlib.md5(str(sorted(indices)).encode()).hexdigest()[:12]
            result.append(CandidateGroup(
                group_type="hyperedge",
                group_id=f"hyperedge_fuzzy_{group_hash}",
                members=members,
                context={
                    "entities": list(all_entities)[:10],
                    "avg_similarity": avg_sim,
                    "match_type": "fuzzy",
                    "threshold": self.hyperedge_threshold,
                },
            ))
        return result

    def _merge_hyperedge_groups(self, groups: List[CandidateGroup]) -> List[CandidateGroup]:
        if not groups:
            return []
        n = len(groups)
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx
        for i in range(n):
            for j in range(i + 1, n):
                for m1 in groups[i].members:
                    for m2 in groups[j].members:
                        ent1 = set(m1.get("entities", []))
                        ent2 = set(m2.get("entities", []))
                        if ent1 and ent2 and len(ent1 & ent2) > 0:
                            union(i, j)
                            break
                    else:
                        continue
                    break
        merged = defaultdict(list)
        for idx in range(n):
            merged[find(idx)].append(idx)
        result = []
        for indices in merged.values():
            if len(indices) == 1:
                result.append(groups[indices[0]])
            else:
                combined_members = []
                combined_entities = set()
                avg_sims = []
                for idx in indices:
                    g = groups[idx]
                    combined_members.extend(g.members)
                    if g.context.get("entities"):
                        combined_entities.update(g.context["entities"])
                    if "avg_similarity" in g.context:
                        avg_sims.append(g.context["avg_similarity"])
                avg_sim = sum(avg_sims) / len(avg_sims) if avg_sims else 0.0
                group_hash = hashlib.md5(str(sorted(indices)).encode()).hexdigest()[:12]
                result.append(CandidateGroup(
                    group_type="hyperedge",
                    group_id=f"hyperedge_merged_{group_hash}",
                    members=combined_members,
                    context={
                        "entities": list(combined_entities)[:10],
                        "avg_similarity": avg_sim,
                        "match_type": "merged",
                        "threshold": self.hyperedge_threshold,
                    },
                ))
        return result


# ============================================================
# LLM 判定器
# ============================================================

class ConflictJudge:
    def __init__(self, llm_factory: Optional[LLMFactory] = None):
        # 延迟 import：轻量入口 stats_conflict(kg) 不经过这里，也就不需要 langchain。
        from agent.llm_factory import LLMFactory

        self.llm_factory = llm_factory or LLMFactory()
        self._cache: Dict[str, FactRecluster] = {}

    def _build_prompt(self, group: CandidateGroup) -> str:
        if group.group_type == "binary":
            return build_binary_group_prompt(group)
        elif group.group_type == "hyperedge":
            return build_hyperedge_group_prompt(group)
        else:
            raise ValueError(f"Unsupported group type: {group.group_type}")

    async def judge_one(self, group: CandidateGroup) -> FactRecluster:
        if group.group_id in self._cache:
            return self._cache[group.group_id]

        # 延迟 import：只有真正走 LLM 判定时才引入 langchain。
        from langchain_core.messages import HumanMessage, SystemMessage

        prompt = self._build_prompt(group)
        try:
            llm = self.llm_factory.create(temperature=0.0).with_structured_output(FactRecluster)
            response = await asyncio.wait_for(
                llm.ainvoke([
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=prompt)
                ]),
                timeout=120.0
            )
            # 确保所有子组大小≥2，否则丢弃
            response.same_fact_groups = [g for g in response.same_fact_groups if len(g) >= 2]
            response.conflict_groups = [g for g in response.conflict_groups if len(g) >= 2]
            self._cache[group.group_id] = response
            return response
        except Exception as e:
            logger.warning(f"LLM judgment failed for {group.group_id}: {e}")
            fallback = FactRecluster(reasoning=f"Fallback due to error: {e}")
            self._cache[group.group_id] = fallback
            return fallback

    async def judge_batch(self, groups: List[CandidateGroup]) -> List[FactRecluster]:
        results = []
        total = len(groups)
        if total == 0:
            return results
        with tqdm(total=total, desc="LLM 判定进度", ncols=100) as pbar:
            for group in groups:
                result = await self.judge_one(group)
                results.append(result)
                pbar.update(1)
        return results

    def save_cache(self, path: Path):
        cache_data = {k: v.model_dump() for k, v in self._cache.items()}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)

    def load_cache(self, path: Path):
        if not path.exists():
            return
        with open(path, 'r', encoding='utf-8') as f:
            cache_data = json.load(f)
        for group_id, data in cache_data.items():
            self._cache[group_id] = FactRecluster(**data)


# ============================================================
# Table 4 报告生成器（核心统计逻辑 — 统一分母）
# ============================================================

def generate_table4(
    groups: List[CandidateGroup],
    judgments: List[FactRecluster],
    kg_stats: Dict,
    conflict_stats: Dict,
    hyperedge_threshold: float = 0.5,
) -> Dict:
    """
    统计残留重复率和冲突率。
    【关键修复】分母统一为：该类型知识单元总数（total_binary 和 total_hyperedges）
    重复：每个 same_fact_group 中去掉第一个后的成员数。
    冲突：所有 conflict_group 中的成员数。
    """
    total_binary = kg_stats.get("total_binary", 0)
    total_hyper = kg_stats.get("total_hyperedges", 0)

    duplicate_binary_ids = set()
    conflict_binary_ids = set()
    duplicate_hyper_ids = set()
    conflict_hyper_ids = set()

    # 遍历每个候选组及其判定结果
    for group, judgment in zip(groups, judgments):
        if not isinstance(judgment, FactRecluster):
            continue
        if group.group_type == "binary":
            # 统计重复
            for same_group in judgment.same_fact_groups:
                if len(same_group) >= 2:
                    # 保留第一个，其余加入重复集
                    for idx in same_group[1:]:
                        fact_id = group.members[idx - 1].get("id", f"bin_fact_{idx}")
                        duplicate_binary_ids.add(fact_id)
            # 统计冲突
            for conf_group in judgment.conflict_groups:
                for idx in conf_group:
                    fact_id = group.members[idx - 1].get("id", f"bin_fact_{idx}")
                    conflict_binary_ids.add(fact_id)
        elif group.group_type == "hyperedge":
            for same_group in judgment.same_fact_groups:
                if len(same_group) >= 2:
                    for idx in same_group[1:]:
                        fact_id = group.members[idx - 1].get("id", f"hyper_fact_{idx}")
                        duplicate_hyper_ids.add(fact_id)
            for conf_group in judgment.conflict_groups:
                for idx in conf_group:
                    fact_id = group.members[idx - 1].get("id", f"hyper_fact_{idx}")
                    conflict_hyper_ids.add(fact_id)

    binary_dup_rate = len(duplicate_binary_ids) / max(1, total_binary)
    binary_conf_rate = len(conflict_binary_ids) / max(1, total_binary)
    hyper_dup_rate = len(duplicate_hyper_ids) / max(1, total_hyper)
    hyper_conf_rate = len(conflict_hyper_ids) / max(1, total_hyper)

    # 运行时冲突拦截率：唯一来源 metadata.conflict_stats，
    # 公式只有 stats_pipeline.interception_rates 一份，这里不再重算。
    rates = interception_rates(conflict_stats)

    return {
        "runtime_conflict_interception": {
            "binary_rcr": rates["binary_interception_rate"],
            "hyperedge_rcr": rates["hyperedge_interception_rate"],
        },
        "residual_duplicate_rate": {
            "binary": binary_dup_rate,
            "hyperedge": hyper_dup_rate,
        },
        "residual_conflict_rate": {
            "binary": binary_conf_rate,
            "hyperedge": hyper_conf_rate,
        },
        "duplicate_counts": {
            "binary": len(duplicate_binary_ids),
            "hyperedge": len(duplicate_hyper_ids),
        },
        "conflict_counts": {
            "binary": len(conflict_binary_ids),
            "hyperedge": len(conflict_hyper_ids),
        },
        "candidate_groups": {
            "binary_groups": sum(1 for g in groups if g.group_type == "binary"),
            "hyperedge_groups": sum(1 for g in groups if g.group_type == "hyperedge"),
            "binary_members": sum(len(g.members) for g in groups if g.group_type == "binary"),
            "hyperedge_members": sum(len(g.members) for g in groups if g.group_type == "hyperedge"),
        },
        "kg_stats": kg_stats,
        "hyperedge_threshold": hyperedge_threshold,
    }


def print_table4(stats: Dict, config_name: str):
    print("\n" + "=" * 70)
    print(f"TABLE 4 — CONFLICT & DEDUP STATISTICS ({config_name})")
    print("=" * 70)

    kg = stats["kg_stats"]
    print("\n[KG Overview]")
    print(f"  Total binary relations: {kg.get('total_binary', 0):,}")
    print(f"  Total hyperedges:       {kg.get('total_hyperedges', 0):,}")

    rcr = stats["runtime_conflict_interception"]
    print("\n[Runtime Conflict Interception (RCR)]")
    print(f"  Binary RCR:   {rcr['binary_rcr']:.2%}")
    print(f"  Hyperedge RCR:{rcr['hyperedge_rcr']:.2%}")

    dup = stats["residual_duplicate_rate"]
    conf = stats["residual_conflict_rate"]
    print("\n[Residual Duplicate Rate] (占该类型总数比例)")
    print(f"  Binary:   {dup['binary']:.2%}  ({stats['duplicate_counts']['binary']} facts / {kg.get('total_binary', 0)} total)")
    print(f"  Hyperedge:{dup['hyperedge']:.2%}  ({stats['duplicate_counts']['hyperedge']} facts / {kg.get('total_hyperedges', 0)} total)")

    print("\n[Residual Conflict Rate] (占该类型总数比例)")
    print(f"  Binary:   {conf['binary']:.2%}  ({stats['conflict_counts']['binary']} facts / {kg.get('total_binary', 0)} total)")
    print(f"  Hyperedge:{conf['hyperedge']:.2%}  ({stats['conflict_counts']['hyperedge']} facts / {kg.get('total_hyperedges', 0)} total)")

    cg = stats["candidate_groups"]
    print("\n[Candidate Groups]")
    print(f"  Binary groups:   {cg['binary_groups']}  (members: {cg['binary_members']})")
    print(f"  Hyperedge groups:{cg['hyperedge_groups']}  (members: {cg['hyperedge_members']})")
    print("=" * 70)


# ============================================================
# 辅助函数
# ============================================================

def extract_config_name(kg_path: Path) -> str:
    stem = kg_path.stem
    for prefix in ["kg_global_", "kg_", "_result"]:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
        elif stem.endswith(prefix):
            stem = stem[:-len(prefix)]
    return stem or "KG"


# ============================================================
# ★★★ 供 generate_report.py 调用的轻量版 ★★★
# ============================================================

def stats_conflict(kg_data: Dict, hyperedge_threshold: float = 0.5) -> Dict:
    """
    轻量级冲突扫描：不调用 LLM，不写文件，直接返回统计结果。
    供 generate_report.py 调用。
    """
    scanner = ConflictScanner(kg_data, hyperedge_threshold=hyperedge_threshold)
    groups, scan_stats = scanner.scan_all()

    # 按类型统计候选组
    by_type = {}
    for g in groups:
        by_type[g.group_type] = by_type.get(g.group_type, 0) + 1

    return {
        "candidate_groups": len(groups),
        "by_type": by_type,
        "total_members": sum(len(g.members) for g in groups),
        "kg_stats": scan_stats.get("kg_stats", {}),
        "scan_stats": scan_stats,
        "hyperedge_threshold": hyperedge_threshold,
    }


def load_llm_conflict_stats(kg_path: Path) -> Optional[Dict]:
    """
    尝试加载之前运行 stats_conflict.py --llm 时生成的 LLM 验证结果。
    generate_report.py 会调用此函数。
    """
    if isinstance(kg_path, Path):
        stem = kg_path.stem
        report_dir = ROOT_DIR / "data" / "reports" / "conflict" / stem
        stats_file = report_dir / "stats.json"
        if stats_file.exists():
            try:
                with open(stats_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
    return None


# ============================================================
# 主入口：run_analysis（支持 --llm）
# ============================================================

async def run_analysis(
    kg_data: Dict,
    kg_path: Path,
    output_dir: Path,
    use_llm: bool = True,
    load_cache: Optional[Path] = None,
    skip_llm: bool = False,
    hyperedge_threshold: float = 0.5,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_name = extract_config_name(kg_path)

    conflict_stats = kg_data.get("metadata", {}).get("conflict_stats", {})
    counts = structural_counts(kg_data)
    kg_stats = {
        "total_entities": counts["entity"],
        "total_binary": counts["binary"],
        "total_hyperedges": counts["hyperedge"],
    }

    logger.info("Scanning KG for candidate groups...")
    scanner = ConflictScanner(kg_data, hyperedge_threshold=hyperedge_threshold)
    groups, scan_stats = scanner.scan_all()
    logger.info(f"Found {len(groups)} candidate groups")

    # 保存候选组（供调试）
    candidates_path = output_dir / "candidates.json"
    with open(candidates_path, 'w', encoding='utf-8') as f:
        json.dump({
            "scan_stats": scan_stats,
            "groups": [g.to_dict() for g in groups],
            "hyperedge_threshold": hyperedge_threshold,
        }, f, ensure_ascii=False, indent=2)

    judgments = []
    judge = ConflictJudge()

    if load_cache and load_cache.exists():
        logger.info(f"Loading judgments from cache: {load_cache}")
        judge.load_cache(load_cache)

    if not skip_llm and use_llm and groups:
        groups_to_judge = [g for g in groups if g.group_id not in judge._cache]
        if groups_to_judge:
            logger.info(f"Judging {len(groups_to_judge)} groups with LLM...")
            new_judgments = await judge.judge_batch(groups_to_judge)
            judgments.extend(new_judgments)
            cache_path = output_dir / "judgments_cache.json"
            judge.save_cache(cache_path)
            logger.info(f"Cache saved to {cache_path}")

        # 收集所有判定结果（包括从缓存加载的）
        for group in groups:
            if group.group_id in judge._cache:
                judgments.append(judge._cache[group.group_id])
    elif load_cache:
        for group in groups:
            if group.group_id in judge._cache:
                judgments.append(judge._cache[group.group_id])

    logger.info("Generating Table 4 statistics...")
    table4_stats = generate_table4(
        groups=groups,
        judgments=judgments,
        kg_stats=kg_stats,
        conflict_stats=conflict_stats,
        hyperedge_threshold=hyperedge_threshold,
    )

    stats_path = output_dir / "stats.json"
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(table4_stats, f, ensure_ascii=False, indent=2)
    logger.info(f"Statistics saved to: {stats_path}")

    print_table4(table4_stats, config_name)

    # 保存人类可读的审查文件
    if judgments:
        review_path = output_dir / "human_review.jsonl"
        with open(review_path, 'w', encoding='utf-8') as f:
            for group, j in zip(groups, judgments):
                if isinstance(j, FactRecluster):
                    record = {
                        "group_id": group.group_id,
                        "group_type": group.group_type,
                        "members": group.members,
                        "same_fact_groups": j.same_fact_groups,
                        "conflict_groups": j.conflict_groups,
                        "reasoning": j.reasoning,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info(f"Human review file saved to: {review_path}")

    return table4_stats


def main():
    parser = argparse.ArgumentParser(
        description="Post-hoc conflict & duplicate detection — outputs Table 4 format"
    )
    parser.add_argument("--kg", "-k", type=str, required=True, help="Path to KG JSON file")
    parser.add_argument("--output", "-o", type=str, default="data/reports/conflict",
                       help="Output directory (default: data/reports/conflict)")
    parser.add_argument("--llm", action="store_true", help="Use LLM for judgment")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM judgment, only scan")
    parser.add_argument("--load", type=str, help="Load judgments from cache file")
    parser.add_argument("--hyperedge-threshold", type=float, default=0.5,
                       help="Jaccard similarity threshold for hyperedge fuzzy matching (default: 0.5)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    kg_path = Path(args.kg)
    if not kg_path.exists():
        logger.error(f"KG file not found: {kg_path}")
        sys.exit(1)

    kg_data = load_kg(kg_path)
    output_dir = Path(args.output) / kg_path.stem

    asyncio.run(run_analysis(
        kg_data=kg_data,
        kg_path=kg_path,
        output_dir=output_dir,
        use_llm=args.llm,
        load_cache=Path(args.load) if args.load else None,
        skip_llm=args.skip_llm,
        hyperedge_threshold=args.hyperedge_threshold,
    ))


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()