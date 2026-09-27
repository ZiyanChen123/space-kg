"""
external_verifier.py — 外部核验智能体（ReAct + 外部知识库工具）

本模块取代旧的「固定匹配 + 加权求和」交叉验证方案。旧方案先用人工设定的
数据源信任度与置信度换算做加权求和，再折算成一个 0-1 的交叉验证分（CVS）；
加权系数与档位基准分缺乏科学依据，且「匹配到记录」并不等于「该断言成立」。

新方案的判定方式是：**由一个独立的 ReAct 智能体调用外部知识库工具，
在真实证据上逐条判断**。

两种判定口径
------------
- ``support``（默认）：二元判定 ``supported / unsupported``。
  用于计算论文的**外部断言支持率**（假说断言中被外部证据支持的条数占比）。
- ``extraction``：三档判定 ``correct / partial / incorrect``。
  用于 ``scripts/stats_llm_verify.py`` 的事后抽取质量验证（论文表 5），
  判定同样建立在外部工具证据之上，以提高判断准确率。

共同约定
--------
- 判定对象是**断言/知识单元**。超边整体核验，不拆成实体对。
- 对外指标只有「外部断言支持率」一个；三档口径仅用于抽取质量表。
- 结果按内容签名落盘缓存，同一对象不重复消耗外部 API 与 LLM。
- 外部数据源不可用时工具返回可读说明，智能体据此判为不支持；流程不中断。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ..json_utils import extract_json_object
from ..llm_factory import LLMFactory
from .assertion import Assertion, KIND_BINARY, KIND_HYPEREDGE, normalize_sequence
from .client import get_shared_client
from .external_tools import ExternalEvidenceTools, infer_kind
# 判定词表 / 默认参数 / 证据纪律 / 证据层版本都来自 protocol.py（唯一来源）
from . import protocol as _protocol
from .tool_protocol import build_tool_hint

logger = logging.getLogger(__name__)

#: 判定词表、默认参数、证据纪律文本全部来自 protocol.py（唯一来源），
#: 这里只做再导出，避免表 5 / 表 6 各写一份而漂移。
JUDGMENT_SUPPORTED = _protocol.JUDGMENT_SUPPORTED
JUDGMENT_UNSUPPORTED = _protocol.JUDGMENT_UNSUPPORTED

MODE_SUPPORT = _protocol.MODE_SUPPORT
MODE_EXTRACTION = _protocol.MODE_EXTRACTION

SUPPORT_JUDGMENTS = _protocol.JUDGMENTS_SUPPORT
EXTRACTION_JUDGMENTS = _protocol.JUDGMENTS_EXTRACTION


# ======================================================================
# 提示词
# ======================================================================

SUPPORT_SYSTEM_PROMPT = """You independently verify whether a biomedical assertion is supported by
external knowledge base evidence.

The subject is a single assertion:
- binary: (head) --[relation]--> (tail)
- hyperedge: (entity 1, entity 2, ..., entity n) -> description of a higher-order relation

Work in a ReAct loop:
1. Decide what evidence the assertion needs.
2. Retrieve it with tools, as often as needed, broad first and then narrow. Prefer
   several queries and cross-checks.
3. Judge from the retrieved evidence.

Tool guidance:
- Structured databases (check_relation / check_hyperedge / resolve_entity /
  external_graph_query) return identifier-level, checkable records. Use them first. Their
  evidence carries a relation type and direction, so check that the direction matches the
  assertion.
- literature_search finds mechanistic literature evidence.
- web_search covers recent developments, guidelines or non-academic sources that the
  databases do not index. Web sources can support an assertion, but name the source in
  `evidence`.
- Every conclusion must rest on tool output. Impressions are not enough.

Judgment rules:
- Judge "supported" only when the retrieved external evidence genuinely supports the
  assertion: a structured record of the same relation, an identifier-level match, or
  literature that states the relation.
- When no evidence is found, judge "unsupported". Do not judge supported because your own
  prior knowledge says so; tool output is the only basis.
- When the evidence points the opposite way (the assertion says inhibits, the record says
  activates), judge "unsupported" and set "conflicting" to true.

""" + _protocol.EVIDENCE_DISCIPLINE + """
Output this JSON only:
{{
  "judgment": "supported or unsupported",
  "conflicting": false,
  "confidence": 0.0,
  "evidence": [
    {{"source": "tool name", "detail": "key evidence from that source"}}
  ],
  "reasoning": "one sentence on what the judgment rests on"
}}
"""

EXTRACTION_SYSTEM_PROMPT = """You independently verify the quality of a knowledge unit extracted
from a paper. Given the unit and its source evidence sentence, decide whether the
extraction holds, and cross-check it against external knowledge bases.

The unit is an entity, a binary relation, or a hyperedge (an n-ary relation).

Judgment rules:
1. Read the evidence sentence first: does the source text directly support the extraction
   (appropriate entity type, relation consistent with the text, hyperedge members matching
   the description)?
2. Call at least one external tool before judging (resolve_entity for entities,
   check_relation for relations, check_hyperedge for hyperedges). Do not judge from the
   source sentence alone; the external cross-check is what raises accuracy.
3. Combine both into one of three levels:
   - "correct"  : the source evidence supports it and the external check finds no
                  contradiction;
   - "partial"  : the evidence is insufficient (missing or ambiguous), or nothing is found
                  externally at all;
   - "incorrect": the source evidence contradicts the extraction, or external evidence
                  refutes it.

""" + _protocol.EVIDENCE_DISCIPLINE + """
Output this JSON only:
{{
  "judgment": "correct or partial or incorrect",
  "confidence": 0.0,
  "evidence": [
    {{"source": "tool name", "detail": "key evidence from that source"}}
  ],
  "reasoning": "one sentence on what the judgment rests on"
}}
"""


# ======================================================================
# 结果结构
# ======================================================================

@dataclass
class AssertionVerification:
    """一个知识单元 / 断言的核验结果。"""

    statement: str = ""
    assertion: Optional[Assertion] = None
    judgment: str = JUDGMENT_UNSUPPORTED
    supported: bool = False
    conflicting: bool = False
    confidence: float = 0.0
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    reasoning: str = ""
    n_tool_calls: int = 0
    tools_used: List[str] = field(default_factory=list)
    error: Optional[str] = None
    #: 核验方来源："external"（外部知识库）或 "internal"（本研究知识超图）
    verifier: str = "external"
    #: 结构化诊断意见（内部核验用于回馈 RCA 与假说精炼）
    diagnosis: Dict[str, Any] = field(default_factory=dict)
    #: 因"未调用任何工具"被打回重试的次数（0 表示一次通过）
    nudged: int = 0
    #: 打回用完仍未调用工具：作为数据质量指标上报，不用预取掩盖
    no_tool_call: bool = False

    @property
    def kind(self) -> str:
        if self.assertion is not None:
            return self.assertion.kind
        return ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "statement": self.statement,
            "assertion": self.assertion.to_dict() if self.assertion is not None else None,
            "kind": self.kind,
            "verifier": self.verifier,
            "judgment": self.judgment,
            "supported": self.supported,
            "conflicting": self.conflicting,
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence[:8],
            "n_evidence": len(self.evidence),
            "reasoning": self.reasoning,
            "diagnosis": self.diagnosis,
            "n_tool_calls": self.n_tool_calls,
            "tools_used": self.tools_used,
            "error": self.error,
            "nudged": self.nudged,
            "no_tool_call": self.no_tool_call,
        }


# ======================================================================
# 智能体
# ======================================================================

class ExternalAssertionVerifier:
    """用一个独立的 ReAct 智能体逐条核验断言 / 知识单元。

    可被子类复用：内部核验智能体（``agent/reasoning/internal_verifier.py``）
    继承本类，只替换「工具集 + 系统提示词 + 证据预取」，从而保证内外两侧的
    判定口径、输出结构、缓存与并发逻辑完全一致。
    """

    #: 核验方标识（写入结果，便于前端/统计区分内外）
    verifier_kind: str = "external"
    #: 磁盘缓存命名空间
    #: 进度条标题
    progress_label: str = "外部断言核验"

    def __init__(
        self,
        llm_factory: Optional[LLMFactory] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_iterations: int = _protocol.DEFAULT_VERIFY_ITERATIONS,
        sources: Optional[Sequence[Any]] = None,
        entity_types: Optional[Dict[str, str]] = None,
        enable_web_search: bool = _protocol.DEFAULT_ENABLE_WEB_SEARCH,
        mode: str = MODE_SUPPORT,
        no_tool_call_retry: int = _protocol.DEFAULT_NO_TOOL_CALL_RETRY,
    ):
        self.llm_factory = llm_factory or LLMFactory(provider=provider)
        self.model = model
        self.temperature = temperature
        self.max_iterations = max(1, int(max_iterations))
        self.no_tool_call_retry = max(0, int(no_tool_call_retry))
        self.enable_web_search = enable_web_search
        self.mode = mode if mode in (MODE_SUPPORT, MODE_EXTRACTION) else MODE_SUPPORT
        self.client = get_shared_client()

        self._tools_owner = ExternalEvidenceTools(
            sources=sources,
            entity_types=entity_types,
        )
        self.tools = self._tools_owner.build(enable_web_search=enable_web_search)
        self._tool_map = {t.name: t for t in self.tools}
        self._graphs: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    @property
    def system_prompt(self) -> str:
        return self._prompt_for_mode(self.mode)

    def _prompt_for_mode(self, mode: str) -> str:
        """按判定口径返回系统提示词（子类可覆盖以提供自有提示词）。"""
        return EXTRACTION_SYSTEM_PROMPT if mode == MODE_EXTRACTION else SUPPORT_SYSTEM_PROMPT

    def _build_llm(self):
        return self.llm_factory.create(
            model=self.model,
            temperature=self.temperature,
            max_retries=1,
        )

    def _build_graph(self, mode: str):
        if mode in self._graphs:
            return self._graphs[mode]
        try:
            from langgraph.prebuilt import create_react_agent

            graph = create_react_agent(
                self._build_llm(), self.tools, prompt=self._prompt_for_mode(mode)
            )
        except Exception as exc:
            logger.warning(
                "[%s] LangGraph ReAct 构建失败，降级为手写循环: %s",
                self.verifier_kind, exc,
            )
            graph = False
        self._graphs[mode] = graph
        return graph

    # ------------------------------------------------------------------
    async def verify(self, assertion: Assertion) -> AssertionVerification:
        """核验单条断言。证据由核验智能体自己检索。"""
        if not assertion.is_valid:
            return AssertionVerification(
                statement=assertion.to_text(),
                assertion=assertion,
                supported=False,
                error="断言结构不完整，无法核验",
            )
        return await self.verify_statement(
            assertion.to_text(),
            assertion=assertion,
            tool_hint=self._assertion_tool_hint(assertion),
            mode=self.mode,
        )

    # ------------------------------------------------------------------
    # 确定性预取：**仅供对照实验**（scripts/prefetch_ablation.py）
    # 产品路径不使用它——证据由核验智能体自己检索。表 5 与表 6 若要用，
    # 必须都调这里，保证同一类单元拿到同一份证据。
    # ------------------------------------------------------------------
    def prefetch_unit(self, item_type: str, item: Dict[str, Any]) -> str:
        """按知识单元类型预取证据（对照实验用，非默认路径）。"""
        blocks: List[str] = []
        try:
            t = self._tools_owner
            if item_type == "entity":
                name = str(item.get("name", "") or "").strip()
                if name:
                    resolve = getattr(t, "resolve_entity", None)
                    if resolve is not None:
                        blocks.append(resolve(
                            name, infer_kind(str(item.get("type", "") or ""))))
                    lit = getattr(t, "literature_search", None)
                    if lit is not None:
                        blocks.append(lit(f'"{name}"', max_results=3))
            elif item_type == "hyperedge":
                ents = [str(e).strip() for e in (item.get("entities") or []) if str(e).strip()]
                desc = str(item.get("description", "") or "")
                if len(ents) >= 2:
                    blocks.append(t.check_hyperedge(", ".join(ents), desc))
                for e in ents[:3]:
                    resolve = getattr(t, "resolve_entity", None)
                    if resolve is not None:
                        blocks.append(resolve(e))
                lit = getattr(t, "literature_search", None)
                if ents and lit is not None:
                    blocks.append(lit(" ".join(ents[:3]), max_results=3))
            else:  # binary
                head = str(item.get("head", "") or "")
                relation = str(item.get("relation", "") or "")
                tail = str(item.get("tail", "") or "")
                if head and tail:
                    blocks.append(t.check_relation(head, relation, tail))
                    for name in (head, tail):
                        resolve = getattr(t, "resolve_entity", None)
                        if resolve is not None:
                            blocks.append(resolve(name))
        except Exception as exc:  # pragma: no cover - 工具层自身已降级
            logger.debug("[%s] 预取 %s 证据失败: %s", self.verifier_kind, item_type, exc)
        blocks = [b for b in blocks if b]
        if not blocks:
            return ""
        return _protocol.PREFETCH_HEADER + "\n" + "\n\n".join(blocks)

    def prefetch_assertion(self, assertion: Assertion) -> str:
        """断言版入口，转成知识单元后走 :meth:`prefetch_unit`。"""
        if assertion.kind == KIND_HYPEREDGE:
            return self.prefetch_unit("hyperedge", {
                "entities": list(assertion.entities),
                "description": assertion.description})
        return self.prefetch_unit("binary", {
            "head": assertion.head, "relation": assertion.relation,
            "tail": assertion.tail})

    @staticmethod
    def _unit_assertion(item_type: str, item: Dict[str, Any]) -> Optional[Assertion]:
        """把 ``stats_llm_verify`` 的知识单元 dict 还原成 :class:`Assertion`。"""
        if item_type == "binary":
            return Assertion(
                kind=KIND_BINARY,
                head=str(item.get("head", "") or ""),
                relation=str(item.get("relation", "") or ""),
                tail=str(item.get("tail", "") or ""),
            )
        if item_type == "hyperedge":
            return Assertion(
                kind=KIND_HYPEREDGE,
                entities=[str(e) for e in (item.get("entities") or [])],
                description=str(item.get("description", "") or ""),
            )
        return None

    async def verify_statement(
        self,
        statement: str,
        *,
        assertion: Optional[Assertion] = None,
        subject: str = "",
        context: str = "",
        tool_hint: str = "",
        evidence_sentence: str = "",
        mode: Optional[str] = None,
    ) -> AssertionVerification:
        """核验任意知识单元（断言文本 / 实体 / 抽取项）。"""
        mode = mode or self.mode
        statement = (statement or "").strip()
        if not statement:
            return AssertionVerification(statement="", assertion=assertion, error="核验对象为空")

        prompt = self._build_user_prompt(
            statement, assertion=assertion, subject=subject, context=context,
            tool_hint=tool_hint, evidence_sentence=evidence_sentence, mode=mode,
        )
        graph = self._build_graph(mode)
        try:
            if graph:
                verification = await self._run_langgraph(statement, assertion, prompt, graph, mode)
            else:
                verification = await self._run_manual(statement, assertion, prompt, mode)

            # 一次工具都不调就打回一次，要求先检索（不替它找证据）
            attempt = 0
            while (verification.error is None
                   and verification.n_tool_calls == 0
                   and attempt < self.no_tool_call_retry):
                attempt += 1
                logger.warning("[%s] 判定未调用任何工具，打回重试（第 %d 次）: %s",
                               self.verifier_kind, attempt, statement[:60])
                retry_prompt = prompt + "\n\n" + _protocol.NO_TOOL_CALL_RETRY_PROMPT
                if graph:
                    verification = await self._run_langgraph(
                        statement, assertion, retry_prompt, graph, mode)
                else:
                    verification = await self._run_manual(
                        statement, assertion, retry_prompt, mode)
            verification.nudged = attempt
            verification.no_tool_call = verification.n_tool_calls == 0
        except Exception as exc:
            logger.error("[%s] 核验失败: %s", self.verifier_kind, exc, exc_info=True)
            verification = AssertionVerification(
                statement=statement, assertion=assertion,
                supported=False, error=f"{type(exc).__name__}: {exc}",
            )
        return verification

    # ------------------------------------------------------------------
    def _assertion_tool_hint(self, assertion: Assertion) -> str:
        """从工具表自动生成工具提示（不再硬编码工具名清单）。

        ``self.tools`` 已经反映了 ``enable_web_search`` 开关，
        因此提示内容会随实际可用工具集变化。
        """
        primary = "check_hyperedge" if assertion.kind == KIND_HYPEREDGE else "check_relation"
        return build_tool_hint(self.tools, preferred=(primary,))

    @staticmethod
    def _build_user_prompt(
        statement: str,
        *,
        assertion: Optional[Assertion] = None,
        subject: str,
        context: str,
        tool_hint: str,
        evidence_sentence: str,
        mode: str,
    ) -> str:
        lines: List[str] = []
        is_hyperedge = assertion is not None and assertion.kind == KIND_HYPEREDGE

        if mode == MODE_EXTRACTION:
            lines.append(f"[knowledge unit under review]\n{statement}")
            if subject:
                lines.append(f"[unit type] {subject}")
            if evidence_sentence:
                lines.append(f"[source evidence sentence]\n{evidence_sentence}")
            else:
                lines.append("[source evidence sentence]\n(none)")
            if context:
                lines.append(context[:3000])
        else:
            lines.append(f"[assertion under review]\n{statement}")
            if is_hyperedge:
                lines.append(
                    "[requirement] This is an n-ary hyperedge assertion. Verify it as a "
                    "whole: combine the ontology mappability of all member entities with "
                    "graph structure evidence and literature evidence, and decide whether "
                    "the higher-order process as a whole is supported. Do not split it into "
                    "entity pairs and reassemble a conclusion."
                )
            if context:
                lines.append(context[:3000])

        if tool_hint:
            lines.append(tool_hint)
        lines.append("Retrieve external evidence, then output the judgment JSON.")
        return "\n\n".join(lines)

    # ------------------------------------------------------------------
    async def _run_langgraph(
        self,
        statement: str,
        assertion: Optional[Assertion],
        prompt: str,
        graph,
        mode: str,
    ) -> AssertionVerification:
        """跑一次 LangGraph ReAct，并对"轮次用尽"做保留式降级。

        超边核验需要的工具调用通常多于二元断言；若触达 recursion_limit，
        直接抛出会丢掉已经检索到的全部证据（把一条本可判定为 supported 的
        断言记成 unsupported）。这里改为逐块累积状态，触限时用**最后一次
        状态**继续解析，必要时再补一次"仅依据已有证据直接判定"的调用。
        """
        from langgraph.errors import GraphRecursionError

        state: Optional[Dict[str, Any]] = None
        try:
            async for chunk in graph.astream(
                {"messages": [HumanMessage(content=prompt)]},
                config={"recursion_limit": max(12, self.max_iterations * 4)},
                stream_mode="values",
            ):
                state = chunk
        except GraphRecursionError:
            logger.warning(
                "[ExternalVerifier] 达到 ReAct 轮次上限，使用已收集的证据直接判定: %s",
                statement[:80],
            )

        if state is None:
            raise RuntimeError("ReAct 未返回任何状态")

        messages = state.get("messages", [])
        tools_used: List[str] = []
        n_calls = 0
        for msg in messages:
            if isinstance(msg, AIMessage):
                for c in (getattr(msg, "tool_calls", None) or []):
                    n_calls += 1
                    name = c.get("name")
                    if name and name not in tools_used:
                        tools_used.append(name)
            elif isinstance(msg, ToolMessage):
                name = getattr(msg, "name", "")
                if name and name not in tools_used:
                    tools_used.append(name)

        final_text = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
                final_text = str(msg.content)
                break

        verification = self._parse(statement, assertion, final_text, n_calls, tools_used, mode)
        if verification.error is None:
            return verification

        # 没有拿到可解析的判定 JSON：用已检索到的工具观测补一次强制判定，
        # 避免把"模型话多"变成一条 unsupported。
        observations = "\n".join(
            f"[{getattr(m, 'name', '')}] {str(m.content)[:800]}"
            for m in messages if isinstance(m, ToolMessage)
        )
        forced = await self._force_verdict(statement, assertion, prompt, observations, mode)
        if forced is not None:
            forced.n_tool_calls = n_calls
            forced.tools_used = tools_used
            return forced
        return verification

    async def _force_verdict(
        self,
        statement: str,
        assertion: Optional[Assertion],
        prompt: str,
        observations: str,
        mode: str,
    ) -> Optional[AssertionVerification]:
        """不再调用工具，仅依据已检索到的证据要求模型直接输出判定 JSON。"""
        if not observations.strip():
            return None
        system_prompt = self._prompt_for_mode(mode)
        ask = (
            f"{system_prompt}\n\nTask:\n{prompt}\n\n"
            f"Evidence retrieved so far:\n{observations[:6000]}\n\n"
            "Do not call any more tools. Output the judgment JSON from the evidence above."
        )
        try:
            llm = self._build_llm()
            resp = await llm.ainvoke([HumanMessage(content=ask)])
            text = str(getattr(resp, "content", resp) or "")
        except Exception as exc:
            logger.warning("[%s] 强制判定调用失败: %s", self.verifier_kind, exc)
            return None
        parsed = self._parse(statement, assertion, text, 0, [], mode)
        return parsed if parsed.error is None else None

    async def _run_manual(
        self,
        statement: str,
        assertion: Optional[Assertion],
        prompt: str,
        mode: str,
    ) -> AssertionVerification:
        llm = self._build_llm()
        system_prompt = self._prompt_for_mode(mode)
        tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in self.tools)
        scratchpad = ""
        final_text = ""
        tools_used: List[str] = []
        n_calls = 0

        for _ in range(self.max_iterations):
            step_prompt = f"""{system_prompt}

Available tools:
{tool_desc}

Reply with exactly one of these two formats:

Format A (call a tool):
Thought: your reasoning
Action: tool name
Action Input: {{"arg": "value"}}

Format B (ready to judge):
Thought: your reasoning
Final Answer: judgment JSON

Task:
{prompt}

{scratchpad}
"""
            msg = await llm.ainvoke([HumanMessage(content=step_prompt)])
            text = str(getattr(msg, "content", msg) or "")

            if "Final Answer:" in text:
                final_text = text.split("Final Answer:", 1)[1].strip()
                break

            action = re.search(r"Action\s*:\s*([A-Za-z_][A-Za-z0-9_]*)", text)
            action_input = re.search(r"Action Input\s*:\s*(\{.*?\})", text, re.S)
            if not action:
                final_text = text.strip()
                break

            tool_name = action.group(1).strip()
            tool = self._tool_map.get(tool_name)
            args: Dict[str, Any] = {}
            if action_input:
                try:
                    args = json.loads(action_input.group(1))
                except Exception:
                    args = {}
            if tool is None:
                observation = f"No such tool: {tool_name}"
            else:
                try:
                    observation = await asyncio.to_thread(tool.invoke, args)
                except Exception as exc:
                    observation = f"Tool call failed: {exc}"

            n_calls += 1
            if tool_name not in tools_used:
                tools_used.append(tool_name)
            scratchpad += f"\nObservation: {observation}\n"

        return self._parse(statement, assertion, final_text, n_calls, tools_used, mode)

    # ------------------------------------------------------------------
    def _parse(
        self,
        statement: str,
        assertion: Optional[Assertion],
        text: str,
        n_tool_calls: int,
        tools_used: List[str],
        mode: str,
    ) -> AssertionVerification:
        data = extract_json_object(text or "")

        judgment = str(data.get("judgment", "")).strip().lower()
        allowed = EXTRACTION_JUDGMENTS if mode == MODE_EXTRACTION else SUPPORT_JUDGMENTS
        if judgment not in allowed:
            judgment = EXTRACTION_JUDGMENTS[-1] if mode == MODE_EXTRACTION else JUDGMENT_UNSUPPORTED

        supported = judgment in (JUDGMENT_SUPPORTED, "correct")

        evidence = data.get("evidence") or []
        if isinstance(evidence, dict):
            evidence = [evidence]
        if not isinstance(evidence, list):
            evidence = []
        evidence = [e for e in evidence if isinstance(e, dict)][:8]

        try:
            confidence = float(data.get("confidence", 0.0) or 0.0)
        except Exception:
            confidence = 0.0

        diagnosis = data.get("diagnosis")
        if isinstance(diagnosis, str):
            diagnosis = {"summary": diagnosis}
        elif not isinstance(diagnosis, dict):
            diagnosis = {}
        # 诊断相关的可选字段一并收进 diagnosis，便于回馈 RCA
        for extra in ("missing_evidence", "suggested_fix", "issue", "issues",
                      "wrong_part", "why_not_supported"):
            if extra in data and extra not in diagnosis:
                diagnosis[extra] = data[extra]

        return AssertionVerification(
            statement=statement,
            assertion=assertion,
            judgment=judgment,
            supported=supported,
            conflicting=bool(data.get("conflicting", False)),
            confidence=max(0.0, min(1.0, confidence)),
            evidence=evidence,
            reasoning=str(data.get("reasoning", ""))[:500],
            n_tool_calls=n_tool_calls,
            tools_used=tools_used,
            verifier=str(data.get("verifier") or self.verifier_kind),
            diagnosis=diagnosis,
            error=None if data else "未解析出判定 JSON",
        )

    # ------------------------------------------------------------------
    async def verify_many(
        self,
        assertions: Sequence[Any],
        concurrency: int = 3,
        progress: bool = True,
    ) -> List[AssertionVerification]:
        """并发核验多条断言。"""
        items = normalize_sequence(assertions)
        if not items:
            return []

        sem = asyncio.Semaphore(max(1, concurrency))
        bar = None
        if progress:
            try:
                from ..logging_utils import make_progress

                bar = make_progress(self.progress_label, len(items), unit="条")
            except Exception:
                bar = None

        async def _one(a: Assertion) -> AssertionVerification:
            async with sem:
                v = await self.verify(a)
            if bar is not None:
                try:
                    bar.update(1)
                except Exception:
                    pass
            return v

        results = await asyncio.gather(*[_one(a) for a in items])
        if bar is not None:
            try:
                bar.close()
            except Exception:
                pass
        return list(results)

    # ------------------------------------------------------------------
    @staticmethod
    def summarize(verifications: Sequence[AssertionVerification]) -> Dict[str, Any]:
        """汇总外部断言支持率（论文表 6「外部断言支持率」行的口径）。

        同时给出三档判定的计数（论文表 5 抽取质量验证复用同一结构）。
        """
        n = len(verifications)
        if n == 0:
            return {
                "n_assertions": 0,
                "n_supported": 0,
                "external_assertion_support_rate": None,
                "n_conflicting": 0,
                "kind_breakdown": {},
                "no_tool_call_rate": None,
                "mean_tool_calls": None,
                "n_nudged": 0,
            }

        supported = sum(1 for v in verifications if v.supported)
        conflicting = sum(1 for v in verifications if v.conflicting)
        counts: Dict[str, int] = {}
        for v in verifications:
            counts[v.judgment] = counts.get(v.judgment, 0) + 1

        # 数据质量指标：**没有调用任何工具就下判定的比例**。
        # 这个数字必须报出来 —— 它是"核验到底是不是在真的查证"的直接证据，
        # 也是判断该换更强核验模型的依据（而不是用框架预取把问题盖住）。
        n_no_tool = sum(1 for v in verifications if getattr(v, "no_tool_call", False))
        n_nudged = sum(1 for v in verifications if getattr(v, "nudged", 0))
        total_calls = sum(int(v.n_tool_calls or 0) for v in verifications)

        kinds: Dict[str, Dict[str, Any]] = {}
        for v in verifications:
            k = v.kind or "unknown"
            g = kinds.setdefault(k, {"n": 0, "n_supported": 0})
            g["n"] += 1
            g["n_supported"] += int(v.supported)
        for g in kinds.values():
            g["external_assertion_support_rate"] = round(g["n_supported"] / g["n"], 4) if g["n"] else None

        return {
            "n_assertions": n,
            "n_supported": supported,
            "external_assertion_support_rate": round(supported / n, 4),
            "weighted_correctness": round(
                (counts.get("correct", 0) + 0.5 * counts.get("partial", 0)) / n, 4
            ),
            "judgment_counts": counts,
            "n_conflicting": conflicting,
            "kind_breakdown": kinds,
            # 数据质量（不是效果指标）：核验是否真的在查证
            "no_tool_call_rate": round(n_no_tool / n, 4),
            "n_no_tool_call": n_no_tool,
            "n_nudged": n_nudged,
            "mean_tool_calls": round(total_calls / n, 2),
        }


# ----------------------------------------------------------------------
# 判定 JSON 的抽取统一走 ``agent.json_utils.extract_json_object``
# （此前本模块自写了一份 fence + 正则版本，现已删除）。
# ----------------------------------------------------------------------


__all__ = [
    "ExternalAssertionVerifier",
    "AssertionVerification",
    "SUPPORT_SYSTEM_PROMPT",
    "EXTRACTION_SYSTEM_PROMPT",
    "JUDGMENT_SUPPORTED",
    "JUDGMENT_UNSUPPORTED",
    "MODE_SUPPORT",
    "MODE_EXTRACTION",
]
