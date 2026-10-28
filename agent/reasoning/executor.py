"""
executor.py — 假说执行器
在知识超图上执行假说，返回结果和证据

布尔匹配层（``execute``）：在 KG 上检索每条断言，并判定这次命中的**确定性**：

- ``exact``：二元关系的关系词与断言一致，或超边成员集合基本完全重合
  —— 语义没有歧义，直接算支持；
- ``fuzzy``：有候选但不确定（关系词不同义、超边只共享部分成员实体）；
- ``none``：KG 中没有任何候选。

产出的 ``assertion_support_rate`` 是**图谱锚点覆盖度**，只用于锚点统计，
不是对外指标：断言是否有据由 :mod:`agent.reasoning.trajectory_audit` 判定。
"""

import logging
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

from .kg_interface import KGInterface
from .hypothesis import Hypothesis
from ..data_types import get_source_entries
from ..validation.protocol import invalid_reason, is_valid_assertion
from ..validation.tool_protocol import jaccard

logger = logging.getLogger(__name__)

#: 命中确定性
MATCH_EXACT = "exact"
MATCH_FUZZY = "fuzzy"
MATCH_NONE = "none"

#: 超边成员集合达到该 Jaccard 即视为精确命中（与搜索阈值的默认区间一致）
HYPEREDGE_EXACT_JACCARD = 0.999


@dataclass
class ExecutionResult:
    """假说执行结果（布尔匹配层）。

    ``assertion_support_rate`` 是**图谱锚点覆盖度**：假说断言（二元关系 + 超边）中
    能在知识超图上直接匹配到的比例。超边整体作为一条断言，不拆对。
    它**不是**对外指标 —— 断言是否有据由轨迹审计给出。
    """

    hypothesis: Hypothesis
    matched_entities: List[str]  # 匹配到的实体
    matched_binary: List[Dict]  # 匹配到的二元关系
    matched_hyperedges: List[Dict]  # 匹配到的超边
    assertion_support_rate: float  # 锚点覆盖度
    n_assertions: int = 0
    n_supported: int = 0
    supported_assertions: List[Dict] = field(default_factory=list)
    unsupported_assertions: List[Dict] = field(default_factory=list)
    evidence: List[Dict] = field(default_factory=list)
    #: 逐条诊断（由 RCA 之前填入轨迹审计结果，供假说精炼使用）
    diagnoses: List[Dict] = field(default_factory=list)


class HypothesisExecutor:
    """
    假说执行器
    在KG上执行假说，验证其是否成立
    """

    def __init__(self, kg_interface: KGInterface):
        self.kg = kg_interface

    # ==================================================================
    # 布尔匹配层
    # ==================================================================
    def execute(self, hypothesis: Hypothesis) -> ExecutionResult:
        """
        执行解释：在 KG 上验证其中的每条二元断言 / 超边断言是否成立。

        每条断言都实际匹配一次，匹配到的作为图谱锚点证据返回；断言是不是"新推测"
        不影响是否匹配（新推测的边也可能恰好存在于 KG 中）。
        """
        matched_binary = []
        matched_hyper = []
        matched_entities = set()
        supported_assertions: List[Dict] = []
        unsupported_assertions: List[Dict] = []
        n_assertions = 0
        n_supported = 0

        # 1. 验证二元关系
        #    head/tail 为空的关系**不计入断言**：它无法在 KG 上验证，计进去等于凭空
        #    增加一条"必然不支持"的断言，把内部断言支持率算低（实测把 2/2=100%
        #    压成 2/3=66.7%）。口径由 validation.protocol.is_valid_assertion 统一定义，
        #    与表 5 抽样池、解析阶段共用同一份实现，不许再各写一套。
        for b in hypothesis.binary_relations:
            if not is_valid_assertion("binary", head=b.head, tail=b.tail):
                logger.warning(
                    "[Executor] 跳过无效二元关系假说（%s）: %r",
                    invalid_reason("binary", {"head": b.head, "tail": b.tail}),
                    b.to_triple(),
                )
                continue
            n_assertions += 1
            relations, mode = self._find_relation_with_mode(b.head, b.relation, b.tail)
            record = {
                "kind": "binary",
                "statement": b.to_triple(),
                "match": mode,
                "hypothesis": b,
            }
            if relations:
                matched_binary.extend(relations)
                matched_entities.add(b.head)
                matched_entities.add(b.tail)
            if relations and mode == MATCH_EXACT:
                n_supported += 1
                supported_assertions.append(record)
            else:
                unsupported_assertions.append(record)

        # 2. 验证超边（使用模糊检索；超边整体作为一条断言，不拆对）
        for h in hypothesis.hyperedges:
            members = [e for e in (h.entities or []) if str(e).strip()]
            if not is_valid_assertion("hyperedge", entities=members, description=h.description):
                logger.warning(
                    "[Executor] 跳过无效超边假说（%s）: %r",
                    invalid_reason(
                        "hyperedge", {"entities": members, "description": h.description}
                    ),
                    h.to_string(),
                )
                continue
            n_assertions += 1
            hyperedges, mode = self._find_hyperedge_with_mode(h.entities, h.description)
            record = {
                "kind": "hyperedge",
                "statement": h.to_string(),
                "match": mode,
                "hypothesis": h,
            }
            if hyperedges:
                matched_hyper.extend(hyperedges)
                for kg_h in hyperedges:
                    matched_entities.update(kg_h.get("entities", []))
            if mode == MATCH_EXACT:
                n_supported += 1
                supported_assertions.append(record)
            else:
                unsupported_assertions.append(record)

        assertion_support_rate = n_supported / n_assertions if n_assertions else 0.0

        return ExecutionResult(
            hypothesis=hypothesis,
            matched_entities=list(matched_entities),
            matched_binary=matched_binary,
            matched_hyperedges=matched_hyper,
            assertion_support_rate=assertion_support_rate,
            n_assertions=n_assertions,
            n_supported=n_supported,
            supported_assertions=supported_assertions,
            unsupported_assertions=unsupported_assertions,
            evidence=self._collect_evidence(matched_binary, matched_hyper),
        )

    # ------------------------------------------------------------------
    # 鲁棒匹配辅助
    # ------------------------------------------------------------------

    def _resolve_entity_name(self, name: str) -> str:
        """
        将假说里的实体名解析为 KG 中的规范实体名（精确匹配优先，
        否则用模糊搜索取最相似/置信度最高的候选）。
        """
        if not name:
            return name
        if self.kg.get_entity(name):
            return name  # 精确匹配
        results = self.kg.search_entity(name, fuzzy=True)
        if results:
            return results[0].get("name", name)
        return name

    def _find_relation(self, head: str, relation: str, tail: str) -> List[Dict]:
        """双向、带实体名解析、关系别名宽松匹配的关系查找。"""
        return self._find_relation_with_mode(head, relation, tail)[0]

    def _find_relation_with_mode(
        self, head: str, relation: str, tail: str
    ) -> Tuple[List[Dict], str]:
        """在 KG 中查找关系，并返回命中确定性（exact / fuzzy / none）。"""
        h = self._resolve_entity_name(head)
        t = self._resolve_entity_name(tail)
        rel_n = (relation or "").strip().lower()

        def match_rel(rel_name: str, rel_set: List[Dict]) -> Tuple[List[Dict], str]:
            if not rel_name:
                return (rel_set, MATCH_FUZZY) if rel_set else ([], MATCH_NONE)
            exact, fuzzy = [], []
            for r in rel_set:
                rn = r.get("relation", "").strip().lower()
                if rn == rel_name:
                    exact.append(r)
                elif rel_name in rn or rn in rel_name:
                    fuzzy.append(r)
            if exact:
                return exact, MATCH_EXACT
            if fuzzy:
                return fuzzy, MATCH_FUZZY
            return [], MATCH_NONE

        candidates = self.kg.get_relations_between(h, t)
        matched, mode = match_rel(rel_n, candidates)
        if matched:
            return matched, mode

        candidates = self.kg.get_relations_between(t, h)
        matched, mode = match_rel(rel_n, candidates)
        if matched:
            # 方向相反：语义上不等价，交给智能体判断
            return matched, MATCH_FUZZY

        if rel_n:
            for cand in self.kg.get_relations_from(h):
                if cand.get("tail", "").strip().lower() == t.strip().lower():
                    if self._rel_loose_match(rel_n, cand.get("relation", "")):
                        return [cand], MATCH_FUZZY
            for cand in self.kg.get_relations_to(h):
                if cand.get("head", "").strip().lower() == t.strip().lower():
                    if self._rel_loose_match(rel_n, cand.get("relation", "")):
                        return [cand], MATCH_FUZZY
        return [], MATCH_NONE

    def _rel_loose_match(self, hyp_rel: str, kg_rel: str) -> bool:
        hyp = hyp_rel.strip().lower()
        kg = kg_rel.strip().lower()
        if kg == hyp:
            return True
        return hyp in kg or kg in hyp

    def _find_hyperedge(self, entities: List[str], description: str = "") -> List[Dict]:
        """
        查找超边：使用模糊检索（实体 Jaccard + 描述向量）。
        优先使用向量融合检索，若不可用则回退到精确匹配。
        """
        return self._find_hyperedge_with_mode(entities, description)[0]

    def _find_hyperedge_with_mode(
        self, entities: List[str], description: str = ""
    ) -> Tuple[List[Dict], str]:
        """查找超边并给出命中确定性（按成员集合 Jaccard 判定）。"""
        if not entities:
            return [], MATCH_NONE
        resolved = [self._resolve_entity_name(e) for e in entities if e]

        candidates: List[Dict] = []
        if hasattr(self.kg, "search_hyperedges"):
            candidates = self.kg.search_hyperedges(
                query_entities=resolved,
                query_description=description,
                top_k=3,
                entity_jaccard_threshold=0.2,
                vector_threshold=0.3,
            )
        if not candidates:
            candidates = self.kg.get_hyperedges_with_entities(resolved)
        if not candidates:
            return [], MATCH_NONE

        # 判定"算不算精确命中"要看候选里的最高 Jaccard，但**返回必须只给真正达标的
        # 那几条**：早先算了 best 却把整个候选表（含 Jaccard≥0.2 的弱匹配和纯向量
        # 命中、可能一个成员都不共享）原样返回并标成 MATCH_EXACT，这些会一路进
        # matched_hyperedges、evidence 和"图谱锚点覆盖度"里的"精确命中"。
        # 二元关系那条路径（见 _find_binary_with_mode）返回的就是过滤后的列表。
        scored = [(h, jaccard(resolved, h.get("entities") or [])) for h in candidates]
        exact = [h for h, score in scored if score >= HYPEREDGE_EXACT_JACCARD]
        if exact:
            return exact, MATCH_EXACT
        return candidates, MATCH_FUZZY

    def _collect_evidence(
        self, matched_binary: List[Dict], matched_hyperedges: List[Dict]
    ) -> List[Dict]:
        """收集证据"""
        evidence = []

        for r in matched_binary[:10]:
            evidence.append(
                {
                    "type": "binary",
                    "head": r.get("head"),
                    "relation": r.get("relation"),
                    "tail": r.get("tail"),
                    "confidence": r.get("confidence"),
                    "evidence_sentence": r.get("evidence_sentence", ""),
                    "source_files": get_source_entries(r),
                }
            )

        for h in matched_hyperedges[:5]:
            evidence.append(
                {
                    "type": "hyperedge",
                    "entities": h.get("entities", []),
                    "description": h.get("description"),
                    "confidence": h.get("confidence"),
                    "evidence_sentence": h.get("evidence_sentence", ""),
                    "source_files": get_source_entries(h),
                }
            )

        return evidence
