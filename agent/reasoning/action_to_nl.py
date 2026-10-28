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
    response = await llm.ainvoke(
        [
            SystemMessage(content="You turn structured knowledge into readable scientific prose."),
            HumanMessage(content=HYPOTHESIS_TO_NL_PROMPT.format(hypothesis_json=hypothesis_json)),
        ]
    )
    return response.content


def _rule_hypothesis_to_nl(hypothesis: Hypothesis) -> str:
    """规则生成自然语言（降级方案）"""
    parts = []

    # 标题
    parts.append(f"问题: {hypothesis.query}")
    parts.append("")

    # 观察实体
    parts.append(f"基于观察实体: {', '.join(hypothesis.observations)}")
    parts.append("")

    # 二元关系
    if hypothesis.binary_relations:
        parts.append("二元断言:")
        for b in hypothesis.binary_relations:
            parts.append(
                f"  ({b.head}) --[{b.relation}]--> ({b.tail}) [置信度: {b.confidence:.2f}]"
            )
        parts.append("")

    # 超边
    if hypothesis.hyperedges:
        parts.append("n 元断言:")
        for h in hypothesis.hyperedges:
            entities_str = ", ".join(h.entities)
            parts.append(f"  ({entities_str}) → {h.description} [置信度: {h.confidence:.2f}]")
        parts.append("")

    # 推理过程
    if hypothesis.reasoning:
        parts.append(f"推理说明: {hypothesis.reasoning}")

    return "\n".join(parts)


async def summarize_execution(
    hypothesis: Hypothesis,
    execution_result,
    audit: Optional[dict] = None,
    llm_factory: Optional[LLMFactory] = None,
) -> str:
    """总结验证结果。

    两个数都交给它，并各自写明是什么：
    * 断言支持率（轨迹审计给的，也是界面上那个数）；
    * 图谱锚点覆盖度（执行器在自有图谱上直接匹配到的比例，辅助量）。
    以前只给后者、却把它叫成"支持率"，于是总结里的数和页面上的数对不上。
    """
    if llm_factory:
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = llm_factory.create(temperature=0.0)
        response = await llm.ainvoke(
            [
                SystemMessage(content="You summarize scientific verification results."),
                HumanMessage(
                    content=SUMMARIZE_HYPOTHESIS_PROMPT.format(
                        hypothesis_nl=hypothesis.to_nl(),
                        assertion_support_rate=(audit or {}).get("support_rate"),
                        n_supported=(audit or {}).get("n_supported", 0),
                        n_total=(audit or {}).get("n_total", 0),
                        source_counts=(audit or {}).get("source_counts") or {},
                        anchor_coverage=execution_result.assertion_support_rate,
                        evidence=_evidence_lines(execution_result),
                    )
                ),
            ]
        )
        return response.content

    return rule_summary(hypothesis, execution_result, audit=audit)


def _evidence_lines(execution_result, limit: int = 5) -> str:
    ev_lines = []
    for e in (execution_result.evidence or [])[:limit]:
        if e.get("type") == "hyperedge":
            ev_lines.append(f"  - ({', '.join(e.get('entities', []))}): {e.get('description', '')}")
        else:
            ev_lines.append(f"  - {e.get('head')} --[{e.get('relation')}]--> {e.get('tail')}")
    return "\n".join(ev_lines) or "  （无直接匹配证据）"


def rule_summary(hypothesis: Hypothesis, execution_result, audit: Optional[dict] = None) -> str:
    """规则版总结（LLM 不可用或调用失败时的回落）。"""
    audit = audit or {}
    rate = audit.get("support_rate")
    counts = audit.get("source_counts") or {}
    lines = [
        "断言支持率: "
        + (
            f"{rate:.2%}（{audit.get('n_supported', 0)}/{audit.get('n_total', 0)} 条断言有据）"
            if rate is not None
            else "（本次审计未给出结果）"
        )
    ]
    if counts:
        lines.append(
            "依据来源: 内部图谱 {internal} · 外部检索 {external} · 无依据 {none}".format(
                internal=counts.get("internal", 0),
                external=counts.get("external", 0),
                none=counts.get("none", 0),
            )
        )
    lines.append(
        f"图谱锚点覆盖度: {execution_result.assertion_support_rate:.2%}"
        f"（{execution_result.n_supported}/{execution_result.n_assertions} 条断言能直接匹配到自有图谱）"
    )
    lines.append("")
    lines.append("匹配证据:")
    lines.append(_evidence_lines(execution_result))
    return "\n".join(lines)
