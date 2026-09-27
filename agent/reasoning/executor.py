"""
executor.py — 假说执行器
在知识超图上执行假说，返回结果和证据

两层执行
--------
1. **布尔匹配层**（``execute``，同步、廉价）：在 KG 上检索每条断言，
   并判定这次命中的**确定性**：

   - ``exact``：二元关系的关系词与断言一致，或超边成员集合基本完全重合
     —— 语义没有歧义，直接算支持，不需要智能体；
   - ``fuzzy``：有候选但不确定（关系词不同义、超边只共享部分成员实体）
     —— 打上 ``needs_agent`` 标记；
   - ``none``：KG 中没有任何候选。

2. **智能体核验层**（``evaluate_with_agent``，异步、可选）：把 ``fuzzy`` 的
   二元断言、以及**全部超边**交给 :class:`InternalAssertionVerifier`，
   由它结合 KG 事实与**原文分块**判断这条断言是否真的被支持，并给出诊断。

这样既避免了"召回非空即支持"的模糊判定（尤其是超边），也不会为完全没有歧义
的精确命中浪费一次智能体调用。
"""

import logging
from typing import Any, Dict, List, Tuple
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
    """假说执行结果。

    主要的内部结构指标是 **内部断言支持率**：
    假说自身断言（二元关系 + 超边）中能在知识超图上检索到证据的比例。
    超边整体作为一条断言，不拆对。

    启用内部核验智能体后，``assertion_support_rate`` 由智能体判定给出
    （``internal_verification["enabled"] = True``），否则退回布尔匹配口径。
    """

    hypothesis: Hypothesis
    matched_entities: List[str]  # 匹配到的实体
    matched_binary: List[Dict]   # 匹配到的二元关系
    matched_hyperedges: List[Dict]  # 匹配到的超边
    confidence: float
    assertion_support_rate: float  # 内部断言支持率
    n_assertions: int = 0
    n_supported: int = 0
    supported_assertions: List[Dict] = field(default_factory=list)
    unsupported_assertions: List[Dict] = field(default_factory=list)
    evidence: List[Dict] = field(default_factory=list)
    #: 需要智能体核验的断言（fuzzy 命中的二元断言 + 全部超边）
    needs_agent: List[Dict] = field(default_factory=list)
    #: 智能体给出的逐条诊断（回馈 RCA 与假说精炼）
    diagnoses: List[Dict] = field(default_factory=list)
    #: 内部核验汇总
    internal_verification: Dict[str, Any] = field(default_factory=dict)


class HypothesisExecutor:
    """
    假说执行器
    在KG上执行假说，验证其是否成立
    """

    def __init__(self, kg_interface: KGInterface):
        self.kg = kg_interface

    # ==================================================================
    # 第 1 层：布尔匹配
    # ==================================================================
    def execute(self, hypothesis: Hypothesis) -> ExecutionResult:
        """
        执行假说:在KG上验证假说中的每条关系/超边是否成立。

        无论 `is_observed` 标为 True 还是 False，都会在 KG 中实际验证
        （"新推测"的边也可能恰好存在于 KG 中，应被计为支持的证据）。
        `is_observed` 只作为提示，不应决定是否匹配。
        """
        matched_binary = []
        matched_hyper = []
        matched_entities = set()
        supported_assertions: List[Dict] = []
        unsupported_assertions: List[Dict] = []
        needs_agent: List[Dict] = []
        n_assertions = 0
        n_supported = 0

        # 1. 验证二元关系
        #    head/tail 为空的关系**不计入断言**：它无法在 KG 上验证，计进去等于凭空
        #    增加一条"必然不支持"的断言，把内部断言支持率算低（实测把 2/2=100%
        #    压成 2/3=66.7%）。口径由 validation.protocol.is_valid_assertion 统一定义，
        #    与表 5 抽样池、解析阶段共用同一份实现，不许再各写一套。
        for b in hypothesis.binary_relations:
            if not is_valid_assertion("binary", head=b.head, tail=b.tail):
                logger.warning("[Executor] 跳过无效二元关系假说（%s）: %r",
                               invalid_reason("binary", {"head": b.head, "tail": b.tail}),
                               b.to_triple())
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
                needs_agent.append(record)

        # 2. 验证超边（使用模糊检索；超边整体作为一条断言，不拆对）
        for h in hypothesis.hyperedges:
            members = [e for e in (h.entities or []) if str(e).strip()]
            if not is_valid_assertion("hyperedge", entities=members,
                                      description=h.description):
                logger.warning("[Executor] 跳过无效超边假说（%s）: %r",
                               invalid_reason("hyperedge",
                                              {"entities": members,
                                               "description": h.description}),
                               h.to_string())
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
            # 超边的匹配本质上是模糊的：即便 Jaccard≈1 也交给智能体核验描述语义，
            # 因为"成员相同但描述是另一个过程"的情况真实存在。
            needs_agent.append(record)
            if mode == MATCH_EXACT:
                # 先按精确命中记一次；启用智能体核验后这个口径会被覆盖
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
            confidence=self._confidence(hypothesis, assertion_support_rate),
            assertion_support_rate=assertion_support_rate,
            n_assertions=n_assertions,
            n_supported=n_supported,
            supported_assertions=supported_assertions,
            unsupported_assertions=unsupported_assertions,
            evidence=self._collect_evidence(matched_binary, matched_hyper),
            needs_agent=needs_agent,
        )

    @staticmethod
    def _tag_exact_supported(records: List[Dict[str, Any]],
                             pending_ids: set) -> List[Dict[str, Any]]:
        """挑出布尔层精确命中、且不参与智能体核验的断言，并补上统一的判定标记。

        消费方（前端 / 统计 / 惊奇度 / 测试）不必再靠"有没有 ``agent`` 字段"去猜
        这条断言是否被判定过。**必须在所有提前返回之前执行**，否则内部惊奇度拿不到条目。
        """
        out = [r for r in records
               if r.get("match") == MATCH_EXACT and id(r) not in pending_ids]
        for r in out:
            r.setdefault("agent", {
                "judgment": "supported",
                "supported": True,
                "confidence": 1.0,
                "reasoning": "relation word matches the assertion exactly, so the boolean "
                             "matching layer records it as supported",
                "evidence": [{"source": "boolean match",
                              "detail": "exact relation-word match"}],
                "auto_exact": True,
                "cached": None,
            })
        return out

    @staticmethod
    def _confidence(hypothesis: Hypothesis, rate: float) -> float:
        """置信度 = 平均假说置信度 × 内部断言支持率。"""
        total = len(hypothesis.binary_relations) + len(hypothesis.hyperedges)
        if not total:
            return 0.0
        total_conf = sum(b.confidence for b in hypothesis.binary_relations)
        total_conf += sum(h.confidence for h in hypothesis.hyperedges)
        return (total_conf / total) * rate

    # ==================================================================
    # 第 2 层：智能体核验（可选）
    # ==================================================================
    async def evaluate_with_agent(
        self,
        hypothesis: Hypothesis,
        base_result: ExecutionResult,
        verifier: Any,
        concurrency: int = 3,
        verify_unmatched_binary: bool = True,
    ) -> ExecutionResult:
        """用内部核验智能体复核不确定的断言，重算内部断言支持率。

        - **精确命中且不需要智能体的断言**（二元关系关系词完全一致）保持支持，
          不浪费智能体调用；
        - **全部超边**、以及**未精确命中的二元断言**逐条交给智能体判定；
        - ``verify_unmatched_binary=False`` 可跳过「KG 里完全没匹配到」的二元断言
          （省调用，但会漏掉「KG 未收录、原文却支持」的情况；默认开启）；
        - 智能体的诊断意见汇总进 ``diagnoses``，供 RCA 定向修正。

        ``verifier`` 需提供 ``verify_claim``（鸭子类型，见 :class:`InternalAssertionVerifier`）。
        """
        import asyncio

        from .internal_verifier import assertions_with_context

        if verifier is None or not base_result.needs_agent:
            # **即使没有需要智能体核验的断言，也要给布尔层精确命中的断言补上判定标记。**
            # 它们是"已被判定过"的，只是判定者是布尔层而不是智能体。
            # 漏掉这一步会连锁出事：assertions_from_hypothesis 拿不到 agent 字段
            # → build_surprise_items 跳过全部条目 → 内部惊奇度 n=0 → 前端整块隐藏。
            # 真实事故：假说太浅（全是精确命中）→ needs_agent 为空 → 从这里提前返回
            # → 界面上"内部贝叶斯惊奇度"直接消失。
            if verifier is not None:
                self._tag_exact_supported(base_result.supported_assertions, set())
            base_result.internal_verification = {
                "enabled": False,
                "reason": "无需要智能体核验的断言" if verifier is not None else "未启用内部核验智能体",
            }
            return base_result

        items = assertions_with_context(hypothesis)
        by_statement = {it["assertion"].to_text(): it for it in items}

        # 待核验集合（用 id() 做集合成员判断，dict 不可哈希）
        pending: List[Dict[str, Any]] = []
        pending_ids = set()
        for rec in base_result.needs_agent:
            if (not verify_unmatched_binary and rec["kind"] == "binary"
                    and rec.get("match") == MATCH_NONE):
                continue
            rec["claim"] = by_statement.get(rec["statement"], {})
            pending.append(rec)
            pending_ids.add(id(rec))

        # 布尔层已确认、且**不在**待核验集合里的断言才算自动支持。
        # 超边一律进待核验集合，因此不会被重复计入。
        exact_supported = self._tag_exact_supported(
            base_result.supported_assertions, pending_ids)
        n_supported = len(exact_supported)
        supported: List[Dict[str, Any]] = list(exact_supported)
        unsupported: List[Dict[str, Any]] = []
        diagnoses: List[Dict[str, Any]] = []
        n_agent_calls = 0

        if not pending:
            base_result.n_supported = n_supported
            base_result.assertion_support_rate = (
                n_supported / base_result.n_assertions if base_result.n_assertions else 0.0
            )
            base_result.confidence = self._confidence(hypothesis, base_result.assertion_support_rate)
            base_result.internal_verification = {
                "enabled": True, "n_checked_by_agent": 0,
                "n_auto_exact": len(exact_supported),
                "n_supported": n_supported, "n_unsupported": 0,
                "agent_concurrency": concurrency,
            }
            return base_result

        sem = asyncio.Semaphore(max(1, concurrency))

        async def _one(rec: Dict[str, Any]):
            assertion = rec["claim"].get("assertion")
            if assertion is None:
                return rec, None
            async with sem:
                try:
                    res = await verifier.verify_claim(
                        assertion,
                        generator_evidence=rec["claim"].get("evidence", ""),
                        generator_reasoning=rec["claim"].get("reasoning", ""),
                        generator_confidence=rec["claim"].get("confidence"),
                    )
                except Exception:  # 智能体失败不应中断整轮迭代
                    return rec, None
            return rec, res

        outcomes = await asyncio.gather(*[_one(r) for r in pending])

        for rec, res in outcomes:
            if res is None:
                # 智能体不可用：保守地按布尔结果处理，并在诊断里说明
                fallback_ok = rec.get("match") == MATCH_EXACT
                rec["agent_error"] = True
                if fallback_ok:
                    n_supported += 1
                    supported.append(rec)
                else:
                    unsupported.append(rec)
                continue
            n_agent_calls += 1
            rec["agent"] = {
                "judgment": res.judgment,
                "supported": res.supported,
                "confidence": round(res.confidence, 4),
                "reasoning": res.reasoning,
                "evidence": list(res.evidence or [])[:6],
                "n_tool_calls": res.n_tool_calls,
                "no_tool_call": res.no_tool_call,
            }
            if res.supported:
                n_supported += 1
                supported.append(rec)
            else:
                unsupported.append(rec)
            if res.diagnosis:
                diagnoses.append({
                    "statement": rec["statement"],
                    "kind": rec["kind"],
                    "match": rec.get("match"),
                    "diagnosis": res.diagnosis,
                    "reasoning": res.reasoning,
                })

        n_assertions = base_result.n_assertions
        rate = n_supported / n_assertions if n_assertions else 0.0

        base_result.assertion_support_rate = rate
        base_result.n_supported = n_supported
        base_result.supported_assertions = supported
        base_result.unsupported_assertions = unsupported
        base_result.diagnoses = diagnoses
        base_result.confidence = self._confidence(
            hypothesis, rate
        )
        base_result.internal_verification = {
            "enabled": True,
            "n_checked_by_agent": n_agent_calls,
            "n_auto_exact": len(exact_supported),
            "n_supported": n_supported,
            "n_unsupported": len(unsupported),
            "agent_concurrency": concurrency,
        }
        return base_result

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

        best = max(jaccard(resolved, h.get("entities") or []) for h in candidates)
        if best >= HYPEREDGE_EXACT_JACCARD:
            return candidates, MATCH_EXACT
        return candidates, MATCH_FUZZY

    def _collect_evidence(
        self,
        matched_binary: List[Dict],
        matched_hyperedges: List[Dict]
    ) -> List[Dict]:
        """收集证据"""
        evidence = []

        for r in matched_binary[:10]:
            evidence.append({
                "type": "binary",
                "head": r.get("head"),
                "relation": r.get("relation"),
                "tail": r.get("tail"),
                "confidence": r.get("confidence"),
                "evidence_sentence": r.get("evidence_sentence", ""),
                "source_files": get_source_entries(r),
            })

        for h in matched_hyperedges[:5]:
            evidence.append({
                "type": "hyperedge",
                "entities": h.get("entities", []),
                "description": h.get("description"),
                "confidence": h.get("confidence"),
                "evidence_sentence": h.get("evidence_sentence", ""),
                "source_files": get_source_entries(h),
            })

        return evidence
