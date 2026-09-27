"""
internal_verifier.py — 内部断言核验智能体（知识超图 + 原文分块）

与 ``agent/validation/external_verifier.py`` 的 ``ExternalAssertionVerifier``
**共用同一套判定机制**（继承、同 ReAct 循环、同输出结构、同缓存与并发逻辑），
区别只在于证据来源与判定依据：

======================  =========================================  ==============================
                       外部核验（External）                        内部核验（Internal，本模块）
======================  =========================================  ==============================
证据来源                BioPortal / Open Targets / DGIdb /        本研究知识超图 + 原始文献分块
                        STRING / Europe PMC / 外部图谱 / 联网
工具                    check_relation / check_hyperedge / ...    find_relation / find_hyperedge / ...
======================  =========================================  ==============================

对齐要点（用户要求「内部支持率与外部支持率的判断标准做个对齐」）
------------------------------------------------------------------
1. **同一套判定词表**：``supported`` / ``unsupported``，冲突单列 ``conflicting``；
2. **同一条核心规则**：只有证据**实质支持**断言才算 supported，检索不到证据
   一律 unsupported，不得凭模型先验知识判定；
3. **超边整体核验**：两侧都禁止拆成两两实体对；
4. **部分匹配不算支持**：外部侧是"只有共现/弱证据不算"；内部侧对应
   "KG 超边只共享部分成员实体、或描述语义不等价 → 不算支持"，
   这把旧的"召回非空即支持"的模糊判定彻底改掉；
5. **同构的证据清单**：两侧都输出 ``evidence: [{source, detail}]``。

额外能力：**生成智能体必须用证据说服核验者**
--------------------------------------------------
假说生成阶段每条断言都带 ``evidence`` 字段，但旧实现从不校验它。现在把
生成方的"论证"（它声称的证据 + 推理）原样交给内部核验智能体，由它去
``find_relation`` / ``search_corpus`` / ``get_source_chunk`` 核实：
- 声称的证据若在 KG 或原文中**不存在** → unsupported，并在诊断中指出"引用的证据不存在"；
- 证据存在但不支持该关系/过程 → unsupported，指出"证据与断言不匹配"；
- 证据确实支持 → supported。

输出还包含结构化 **diagnosis**，供根因分析（RCA）与假说精炼直接使用。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from ..llm_factory import LLMFactory
from ..validation.assertion import Assertion, KIND_HYPEREDGE
from ..validation.client import get_shared_client
from ..validation.external_verifier import (
    AssertionVerification,
    ExternalAssertionVerifier,
    MODE_SUPPORT,
)
from ..validation.tool_protocol import build_tool_hint
from .chunk_store import ChunkStore
from .hypothesis import Hypothesis
from .internal_tools import InternalEvidenceTools
from .kg_interface import KGInterface

logger = logging.getLogger(__name__)


INTERNAL_SUPPORT_SYSTEM_PROMPT = """You independently verify whether a biomedical assertion is
supported by the knowledge hypergraph built in this study.

The subject is a single assertion:
- binary: (head) --[relation]--> (tail)
- hyperedge: (entity 1, entity 2, ..., entity n) -> description of a higher-order relation

The evidence comes from this study's knowledge hypergraph and the source chunks behind it:
- find_relation: whether the binary relation exists in the graph, including the relation
  word and direction;
- find_hyperedge: the closest hyperedge in the graph, with the member overlap (Jaccard);
- get_entity / get_neighborhood: whether the entities and paths exist;
- get_source_chunk / search_corpus / context_window: check the source text for the
  evidence sentence.

Work in a ReAct loop:
1. Read the evidence and reasoning supplied by the generator, if any, to see what it
   claims.
2. Call tools to check independently whether that evidence exists and actually supports
   the assertion.
3. Judge from what the tools returned.

Judgment rules (identical to the external verification protocol):
- Judge "supported" only when the evidence genuinely supports the assertion:
  * binary: the graph holds a record with the same head and tail, the relation is
    equivalent or near-equivalent to the asserted one, and the source sentence states it;
  * hyperedge: the graph holds a hyperedge whose member set largely coincides (Jaccard
    close to 1) with equivalent meaning, or the source text describes that process.
- No evidence found, or the entity is absent from the graph, means "unsupported". Do not
  judge supported because the statement is biologically plausible to you.
- A partial match is not support. A hyperedge that shares only some members, or whose
  description is clearly a different process, is "unsupported"; note the difference in
  the diagnosis.
- If the graph evidence points the opposite way (the assertion says inhibits, the graph
  records activates), judge "unsupported" and set "conflicting" to true.
- If the evidence claimed by the generator exists neither in the graph nor in the source
  text, judge "unsupported" and record "cited evidence does not exist" in
  diagnosis.issues.
- Verify a hyperedge as a whole. Never split it into entity pairs.

Diagnosis (always fill in; it feeds root cause analysis and hypothesis refinement):
- diagnosis.summary: one sentence on why it is or is not supported;
- diagnosis.issues: concrete problems ("only 2 of 4 members co-occur in the graph",
  "relation word mismatch: assertion uses X, graph uses Y", "the cited evidence sentence
  is not in the source text");
- diagnosis.missing_evidence: what evidence would be needed;
- diagnosis.suggested_fix: how to change the assertion so it is more likely to be
  supported (use an existing relation word, narrow or widen the members, take another
  path).

Output this JSON only:
{{
  "judgment": "supported or unsupported",
  "conflicting": false,
  "confidence": 0.0,
  "evidence": [
    {{"source": "tool name or graph record", "detail": "key evidence from that source"}}
  ],
  "reasoning": "one sentence on what the judgment rests on",
  "diagnosis": {{
    "summary": "one sentence",
    "issues": ["issue 1", "issue 2"],
    "missing_evidence": ["what is missing"],
    "suggested_fix": "how to change the assertion"
  }}
}}
"""


class InternalAssertionVerifier(ExternalAssertionVerifier):
    """内部断言核验智能体：证据来自知识超图与原文分块。"""

    verifier_kind = "internal"
    progress_label = "内部断言核验"

    def __init__(
        self,
        kg: KGInterface,
        llm_factory: Optional[LLMFactory] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_iterations: int = 12,
        chunk_store: Optional[ChunkStore] = None,
        observation_entities: Optional[Sequence[str]] = None,
        doc_scope: Optional[Sequence[str]] = None,
    ):
        # 注意：不调用父类 __init__，避免构建一整套外部数据源适配器
        # （内部核验根本不用它们，构造 8 个 source 纯属浪费）。
        self.llm_factory = llm_factory or LLMFactory(provider=provider)
        self.model = model
        self.temperature = temperature
        self.max_iterations = max(1, int(max_iterations))
        self.prefetch = True
        self.enable_web_search = False
        self.mode = MODE_SUPPORT
        self.client = get_shared_client()

        self.kg = kg
        self._tools_owner = InternalEvidenceTools(
            kg=kg,
            chunk_store=chunk_store,
            observation_entities=observation_entities,
            doc_scope=doc_scope,
        )
        self.tools = self._tools_owner.build()
        self._tool_map = {t.name: t for t in self.tools}
        self._graphs: Dict[str, Any] = {}

        # 用观察实体的来源文件预填检索范围，使 search_corpus 一开始就可用
        self._seed_scope_from_observations(observation_entities)

    # ------------------------------------------------------------------
    def _prompt_for_mode(self, mode: str) -> str:
        return INTERNAL_SUPPORT_SYSTEM_PROMPT

    @property
    def system_prompt(self) -> str:
        return INTERNAL_SUPPORT_SYSTEM_PROMPT

    # ------------------------------------------------------------------
    def _seed_scope_from_observations(self, observations: Optional[Sequence[str]]) -> None:
        for name in observations or []:
            try:
                ent = self.kg.get_entity(name)
            except Exception:
                continue
            if ent:
                self._tools_owner.add_doc_scope(self._files_of(ent))

    @staticmethod
    def _files_of(item: Dict[str, Any]) -> List[str]:
        from .chunk_store import item_source_files

        return item_source_files(item or {})

    def _register_scope(self, *items: Optional[Dict[str, Any]]) -> None:
        """把工具命中的 KG 记录的来源文件加入原文检索范围。"""
        for it in items:
            if isinstance(it, dict):
                self._tools_owner.add_doc_scope(self._files_of(it))

    # ------------------------------------------------------------------
    # 证据预取（本地、廉价）：KG 事实 + 原文块，保证模型一定看到真实证据
    # ------------------------------------------------------------------
    def prefetch_assertion(self, assertion: Assertion) -> str:
        blocks: List[str] = []
        try:
            if assertion.kind == KIND_HYPEREDGE:
                blocks.append(self._tools_owner.find_hyperedge(
                    ", ".join(assertion.entities), assertion.description
                ))
                self._register_scope(
                    *self.kg.get_hyperedges_with_entities(list(assertion.entities))
                )
            else:
                blocks.append(self._tools_owner.find_relation(
                    assertion.head, assertion.relation, assertion.tail
                ))
                self._register_scope(
                    *self.kg.get_relations_between(assertion.head, assertion.tail),
                    *self.kg.get_relations_between(assertion.tail, assertion.head),
                )
        except Exception as exc:
            logger.debug("[InternalVerifier] 预取失败: %s", exc)

        # 附上抽取阶段存下的证据句与原文块（若能回溯）
        linked = self._linked_evidence(assertion)
        if linked:
            blocks.append(linked)

        blocks = [b for b in blocks if b]
        if not blocks:
            return ""
        return "[internal evidence retrieved in advance (knowledge hypergraph + source text)]\n" + "\n\n".join(blocks)

    def _linked_evidence(self, assertion: Assertion) -> str:
        """把断言涉及的 KG 记录的证据句与原文分块搬出来。"""
        records: List[Dict[str, Any]] = []
        try:
            if assertion.kind == KIND_HYPEREDGE:
                records = self.kg.get_hyperedges_with_entities(list(assertion.entities))[:3]
            else:
                records = (self.kg.get_relations_between(assertion.head, assertion.tail)
                           + self.kg.get_relations_between(assertion.tail, assertion.head))[:3]
        except Exception:
            return ""

        lines: List[str] = []
        for r in records:
            ev = (r.get("evidence_sentence") or "").strip()
            if ev:
                lines.append(f"- graph record evidence sentence: {ev[:400]}")
            res = self._tools_owner.chunks.get_for_item(r)
            if res.found:
                self._tools_owner.add_doc_scope(self._files_of(r))
                c = res.found[0]
                lines.append(
                    f"- source chunk [{c.source_file} #{c.chunk_index}]: {c.text[:500]}"
                )
            elif res.notes:
                lines.append(f"- source lookup failed: {'; '.join(res.notes)[:150]}")
        if not lines:
            return ""
        return "[evidence and source text linked at extraction time]\n" + "\n".join(lines)

    # ------------------------------------------------------------------
    def _assertion_tool_hint(self, assertion: Assertion) -> str:
        """从工具表自动生成工具提示（不再硬编码内部工具名清单）。"""
        primary = "find_hyperedge" if assertion.kind == KIND_HYPEREDGE else "find_relation"
        return build_tool_hint(self.tools, preferred=(primary,))

    # ------------------------------------------------------------------
    async def verify_claim(
        self,
        assertion: Assertion,
        generator_evidence: str = "",
        generator_reasoning: str = "",
        generator_confidence: Optional[float] = None,
    ) -> AssertionVerification:
        """核验一条断言，并把**假说生成方的论证**一并发给核验者。

        这正是「生成 agent 通过提供证据说服评估 agent」的落点：
        生成方的声称进入提示词，核验方必须去 KG / 原文核实它是否属实。
        """
        if not assertion.is_valid:
            return AssertionVerification(
                statement=assertion.to_text(), assertion=assertion,
                supported=False, verifier=self.verifier_kind,
                error="断言结构不完整，无法核验",
            )

        parts: List[str] = []
        if generator_evidence or generator_reasoning:
            arg = ["[argument supplied by the generating agent; verify it independently, never take it at face value]"]
            if generator_evidence:
                arg.append(f"claimed evidence: {generator_evidence[:800]}")
            if generator_reasoning:
                arg.append(f"stated reasoning: {generator_reasoning[:600]}")
            if generator_confidence is not None:
                arg.append(f"generator self-reported confidence: {generator_confidence:.2f}")
            arg.append(
                "Check whether that evidence really exists in the knowledge hypergraph or "
                "the source text, and whether it actually supports the assertion."
            )
            parts.append("\n".join(arg))

        internal = self.prefetch_assertion(assertion) if self.prefetch else ""
        if internal:
            parts.append(internal)

        return await self.verify_statement(
            assertion.to_text(),
            assertion=assertion,
            context="\n\n".join(parts),
            tool_hint=self._assertion_tool_hint(assertion),
            mode=MODE_SUPPORT,
        )

    async def verify(self, assertion: Assertion) -> AssertionVerification:  # type: ignore[override]
        """核验断言（无生成方论证时使用；verify_many 走这条路径）。"""
        return await self.verify_claim(assertion)

    # ------------------------------------------------------------------
    @staticmethod
    def summarize(verifications: Sequence[AssertionVerification]) -> Dict[str, Any]:  # type: ignore[override]
        """汇总内部断言支持率（与外部同口径，便于两侧对齐比较）。"""
        base = ExternalAssertionVerifier.summarize(verifications)
        n = len(verifications)
        diagnosis_issues: List[str] = []
        for v in verifications:
            if v.supported:
                continue
            issues = (v.diagnosis or {}).get("issues") or []
            if isinstance(issues, str):
                issues = [issues]
            for i in issues[:2]:
                if i:
                    diagnosis_issues.append(str(i)[:160])
        base.update({
            "internal_assertion_support_rate": base.pop("external_assertion_support_rate", None),
            "n_unsupported": n - base.get("n_supported", 0),
            "diagnosis_issues": diagnosis_issues[:10],
        })
        return base


def assertions_with_context(
    hypothesis: Hypothesis,
) -> List[Dict[str, Any]]:
    """把假说拆成「断言 + 生成方论证」，供内部核验逐条使用。"""
    from ..validation.assertion import assertions_from_hypothesis

    assertions = assertions_from_hypothesis(hypothesis.to_dict())
    by_evidence: Dict[str, Dict[str, Any]] = {}
    for b in hypothesis.binary_relations:
        by_evidence[f"({b.head}) --[{b.relation}]--> ({b.tail})"] = {
            "evidence": b.evidence, "confidence": b.confidence,
        }
    for h in hypothesis.hyperedges:
        by_evidence[h.to_string()] = {
            "evidence": h.evidence, "confidence": h.confidence,
        }

    out: List[Dict[str, Any]] = []
    for a in assertions:
        meta = by_evidence.get(a.to_text(), {})
        out.append({
            "assertion": a,
            "evidence": str(meta.get("evidence") or ""),
            "reasoning": hypothesis.reasoning or "",
            "confidence": meta.get("confidence"),
        })
    return out


__all__ = [
    "InternalAssertionVerifier",
    "INTERNAL_SUPPORT_SYSTEM_PROMPT",
    "assertions_with_context",
]
