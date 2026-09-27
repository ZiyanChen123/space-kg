"""
action_to_nl.py — 假说→自然语言转换
"""

from typing import Optional
import json

from ..llm_factory import LLMFactory
from .hypothesis import Hypothesis
from .prompts import HYPOTHESIS_TO_NL_PROMPT, SUMMARIZE_HYPOTHESIS_PROMPT


async def hypothesis_to_nl(
    hypothesis: Hypothesis,
    llm_factory: Optional[LLMFactory] = None,
) -> str:
    """
    将假说转换为自然语言描述
    如果有LLM，用LLM生成；否则用规则生成
    """
    if llm_factory:
        return await _llm_hypothesis_to_nl(hypothesis, llm_factory)
    else:
        return _rule_hypothesis_to_nl(hypothesis)


async def _llm_hypothesis_to_nl(hypothesis: Hypothesis, llm_factory: LLMFactory) -> str:
    """LLM生成自然语言"""
    from langchain_core.messages import SystemMessage, HumanMessage

    hypothesis_json = json.dumps(hypothesis.to_dict(), ensure_ascii=False, indent=2)

    llm = llm_factory.create(temperature=0.0)
    response = await llm.ainvoke([
        SystemMessage(content="You turn structured knowledge into readable scientific prose."),
        HumanMessage(content=HYPOTHESIS_TO_NL_PROMPT.format(hypothesis_json=hypothesis_json)),
    ])
    return response.content


def _rule_hypothesis_to_nl(hypothesis: Hypothesis) -> str:
    """规则生成自然语言（降级方案）"""
    parts = []

    # 标题
    parts.append(f"假说: {hypothesis.query}")
    parts.append("")

    # 观察实体
    parts.append(f"基于观察实体: {', '.join(hypothesis.observations)}")
    parts.append("")

    # 二元关系
    if hypothesis.binary_relations:
        parts.append("推断的二元关系:")
        for b in hypothesis.binary_relations:
            status = "✅ 已确认" if b.is_observed else "🔄 推测"
            parts.append(
                f"  {status} ({b.head}) --[{b.relation}]--> ({b.tail}) "
                f"[置信度: {b.confidence:.2f}]"
            )
        parts.append("")

    # 超边
    if hypothesis.hyperedges:
        parts.append("推断的超边:")
        for h in hypothesis.hyperedges:
            status = "✅ 已确认" if h.is_observed else "🔄 推测"
            entities_str = ", ".join(h.entities)
            parts.append(
                f"  {status} ({entities_str}) → {h.description} "
                f"[置信度: {h.confidence:.2f}]"
            )
        parts.append("")

    # 推理过程
    if hypothesis.reasoning:
        parts.append(f"推理说明: {hypothesis.reasoning}")

    return "\n".join(parts)


async def summarize_execution(
    hypothesis: Hypothesis,
    execution_result,
    llm_factory: Optional[LLMFactory] = None,
) -> str:
    """总结执行结果"""
    if llm_factory:
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = llm_factory.create(temperature=0.0)
        response = await llm.ainvoke([
            SystemMessage(content="You summarize scientific verification results."),
            HumanMessage(content=SUMMARIZE_HYPOTHESIS_PROMPT.format(
                hypothesis_nl=hypothesis.to_nl(),
                assertion_support_rate=execution_result.assertion_support_rate,
                confidence=execution_result.confidence,
                evidence=_evidence_lines(execution_result),
            )),
        ])
        return response.content

    return rule_summary(hypothesis, execution_result)


def _evidence_lines(execution_result, limit: int = 5) -> str:
    ev_lines = []
    for e in (execution_result.evidence or [])[:limit]:
        if e.get("type") == "hyperedge":
            ev_lines.append(
                f"  - ({', '.join(e.get('entities', []))}): {e.get('description', '')[:100]}"
            )
        else:
            ev_lines.append(
                f"  - {e.get('head')} --[{e.get('relation')}]--> {e.get('tail')}"
            )
    return "\n".join(ev_lines) or "  （无直接匹配证据）"


def rule_summary(hypothesis: Hypothesis, execution_result) -> str:
    """规则版总结（LLM 不可用或调用失败时的回落，也是并发失败时的兜底）。"""
    rate = execution_result.assertion_support_rate
    if rate > 0.7:
        status = "✅ 假说基本成立"
    elif rate > 0.4:
        status = "⚠️ 假说部分成立，需要修正"
    else:
        status = "❌ 假说不成立，需要重新构建"

    return f"""{status}

内部断言支持率: {rate:.2%}（{execution_result.n_supported}/{execution_result.n_assertions} 条断言被 KG 支持）
置信度: {execution_result.confidence:.2f}

匹配证据:
{_evidence_lines(execution_result)}
"""