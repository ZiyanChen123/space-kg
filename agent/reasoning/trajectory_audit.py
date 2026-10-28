"""trajectory_audit.py — 轨迹审计智能体

问题推理侧的断言核验只有一个评估智能体：它**不检索**，只读生成阶段留下的材料与
工具调用轨迹，判断每条断言是否有据、依据来自哪一侧。

- 有据 = 材料里真的能读到支撑该断言的内容（原文引用或明确记录），不是"看起来合理"；
- 来源 = internal（本研究知识超图及其原文分块）/ external（文献库、联网、外部图谱）/
  none（材料里找不到依据）。

之所以不再跑"内部核验 + 外部核验"两套 ReAct：那是把同一条断言核验两遍，
而"内部 vs 外部"这个二分本身没有文献依据，成本却是每条断言十几轮工具调用。
审计一次生成过程即可，且四种方法（含联网与向量基线）能用同一个评估器。
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence

from .json_utils import extract_json_object

logger = logging.getLogger(__name__)

SOURCE_INTERNAL = "internal"
SOURCE_EXTERNAL = "external"
SOURCE_NONE = "none"

#: 只会拿到外部材料的工具。材料里如果只出现过这些工具，就不可能有「内部依据」。
EXTERNAL_ONLY_TOOLS = frozenset(
    {
        "web_search",
        "web_fetch",
        "literature_search",
        "external_graph_query",
        "hetionet_query",
        "monarch_query",
        "resolve_entity",
        "check_relation",
        "check_hyperedge",
    }
)

_TOOL_HEAD_RE = re.compile(r"^\[\d+\]\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)

AUDIT_SYSTEM_PROMPT = """You audit how a set of research assertions was produced. You are given the
material the generating agent had access to (its retrieved context and tool-call history) and
the assertions it produced. For every assertion, decide whether that material supports it, and
if so, which side the support came from.

You have no tools. Judge only from the material given.

Support rule:
- This is a **semantic judgement over the whole material**, not a lookup. Read everything the
  tools returned and ask: on this material, does the assertion hold? Paraphrase, a synonym for
  the same entity, a different casing or a different unit is the same claim - do not require
  the wording to match.
- The tool-call history is part of what you judge: it shows what the generating agent actually
  went looking for and what came back. The question is whether the assertion holds *given that
  material*, not whether a particular sentence can be found in it.
- **Do not decide by the presence or absence of a citation.** An assertion with no quoted
  sentence can still be established by the material as a whole, and an assertion with a quote
  attached can still be unsupported if the quote does not actually carry it. Conversely, the
  mere fact that a tool was called is not support: the material it returned has to back the
  claim.
- supported = false when the material is silent on the assertion, only vaguely touches it, or
  says something that conflicts with it.
- Your own training knowledge is not material. An assertion that merely looks plausible to you
  is not supported.
- A hyperedge is judged as a whole. Never split it into entity pairs.
- Statements may be free-text mechanism steps as well as relation triples; judge each one the
  same way, on the material alone.
- `evidence` is your justification: say what in the material led to the judgement, quoting it
  when the wording matters. It is not a required citation slot - describe the material when a
  quote would not help.

Two further judgements, separate from `supported`:
- `part_of_answer` (per assertion): does the conclusion rest on this assertion? An assertion
  that is true and backed by material but plays no part in reaching the conclusion is not part
  of this answer - it is a record that happened to be found. Say `false` for those, and say
  plainly in `evidence` why it is not needed.
  This field shrinks the denominator of the support rate, so it is the one field where an
  aggressive answer flatters the result. When it is genuinely unclear whether the conclusion
  rests on an assertion, say `true`: excluding a relevant assertion inflates the support rate,
  and the conservative reading is the safe one. Reserve `false` for assertions you can state a
  reason for.
- `conclusion_established` (once, for the whole set): reading these assertions together, does
  the conclusion follow? Judge the argument, not the wording. If the conclusion compares two
  explanations, both sides have to be covered by the assertions; if it rules something out,
  some assertion must bear on it. When it does not follow, set it to `false` and list in
  `missing` exactly what the conclusion would need (for example: "conclusion says A rather
  than B, but no assertion bears on B").
- Do not judge the conclusion on evidence you would have liked to see; judge whether the
  assertions given actually carry it.

Source rule (applies only when supported = true):
- "internal"  — material obtained from the study's own knowledge graph or its source text:
  the graph neighborhood, the relations/hyperedges matched by the framework itself, or
  semantic_search / find_relation / find_hyperedge / get_entity / get_neighborhood /
  get_source_chunk / search_corpus / context_window.
- "external"  — material obtained from outside the graph: literature_search, web_search,
  resolve_entity, check_relation, check_hyperedge, external_graph_query,
  hetionet_query / monarch_query, or retrieved passages. A search engine's own generated
  overview counts as external and is attributable to the search engine; name it as such in
  `evidence` so it is not mistaken for a paper.
- "none"      — supported = false.

Output this JSON only:
{
  "assertions": [
    {"statement": "<copied verbatim from the input>", "supported": true,
     "source": "internal", "part_of_answer": true,
     "evidence": "<the material that supports it>"}
  ],
  "conclusion_established": false,
  "missing": ["<what the conclusion needs but no assertion supplies>"],
  "summary": "<one sentence>"
}
"""


def tools_in_material(material: str) -> set:
    """材料里 ``[n] tool_name`` 形式的工具名集合。"""
    return set(_TOOL_HEAD_RE.findall(material or ""))


def material_is_external_only(material: str) -> bool:
    """材料里出现过工具、且工具名全部属于「只会拿到外部材料」的那批。

    命中时「内部依据」在物理上不可能存在，`audit` 会把 internal 一律改判 external。

    实测依据：联网检索列的材料里只有 ``web_search``(72) 与 ``web_fetch``(34)，
    一个知识图谱工具都没有，裁判却把 170 条断言标成 internal —— 而它自己的规则里
    ``web_search`` / ``web_fetch`` 属于 external。不拦的话，表 6 的「依据来源」行会把
    一个纯联网基线写成「内部 170 (89.0%) · 外部 0」。

    没有工具名（例如向量基线给的是 ``[retrieved passages]``）时**不**触发：
    那种材料确实可能来自本研究语料，交给裁判判断。
    """
    tools = tools_in_material(material)
    return bool(tools) and not (tools - EXTERNAL_ONLY_TOOLS)


def format_material(
    neighborhood_info: Optional[Dict[str, Any]] = None,
    tool_steps: Optional[Sequence[Dict[str, Any]]] = None,
    retrieved_text: str = "",
    passages: str = "",
    graph_matches: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """把"生成时看到的材料"渲染成审计用的文本。

    ``graph_matches`` 是执行器在**本研究图谱**上直接匹配到的关系/超边。必须一起给
    审计看：否则一条确实存在于图谱、并在界面上标成"已知"的锚点，会因为既没进过
    生成器的邻域上下文、也没被任何工具查过，被审计判成"无依据" —— 同一页面上
    两块信息自相矛盾（真实案例：`neutrophils --[IDENTIFIED_BY]--> MPO`，
    图谱里有、锚点列表显示"已知"，轨迹审计却写"无依据"）。
    """
    blocks: List[str] = []

    if graph_matches:
        lines = []
        for m in list(graph_matches)[:12]:
            text = str(m.get("statement") or m.get("text") or "").strip()
            if not text:
                if m.get("kind") == "hyperedge":
                    text = "(%s) %s" % (
                        ", ".join(m.get("entities") or []),
                        str(m.get("description") or "")[:160],
                    )
                else:
                    text = "%s --[%s]--> %s" % (
                        m.get("head", ""),
                        m.get("relation", ""),
                        m.get("tail", ""),
                    )
            ev = str(m.get("evidence") or "")[:160]
            lines.append(f"- {text}" + (f"  | evidence: {ev}" if ev else ""))
        blocks.append(
            "[relations/hyperedges matched in OUR knowledge graph by the "
            "framework itself, before generation]\n" + "\n".join(lines)
        )

    if neighborhood_info:
        import json

        blocks.append(
            "[graph neighborhood given to the generator]\n"
            + json.dumps(neighborhood_info, ensure_ascii=False, indent=2)
        )

    if tool_steps:
        lines = []
        for i, s in enumerate(tool_steps, 1):
            tool = s.get("tool") or "?"
            args = s.get("args")
            out = str(s.get("output") or "")
            lines.append(f"[{i}] {tool}  args={args}\n{out}")
        blocks.append("[tool calls made before generation]\n" + "\n\n".join(lines))

    if retrieved_text:
        blocks.append("[retrieved evidence]\n" + retrieved_text)

    if passages:
        blocks.append("[retrieved passages]\n" + passages)

    return "\n\n".join(b for b in blocks if b).strip()


class TrajectoryAuditor:
    """按轨迹审计断言。一次 LLM 调用，不用工具。"""

    def __init__(
        self,
        llm_factory: Any,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_assertions: int = 40,
    ) -> None:
        self.llm_factory = llm_factory
        self.model = model
        self.temperature = temperature
        self.max_assertions = max(1, int(max_assertions))

    def _build_prompt(
        self, query: str, statements: Sequence[str], material: str, conclusion: str = ""
    ) -> str:
        listed = "\n".join(f"{i}. {s}" for i, s in enumerate(statements, 1))
        return (
            f"{AUDIT_SYSTEM_PROMPT}\n\n"
            f"Research question:\n{query or '(not provided)'}\n\n"
            f"The conclusion these assertions are supposed to support:\n"
            f"{conclusion or '(the answer states no conclusion)'}\n\n"
            f"Assertions to audit (copy each `statement` verbatim into the output):\n"
            f"{listed}\n\n"
            f"Material available to the generating agent:\n{material or '(empty)'}\n"
        )

    async def audit(
        self, query: str, statements: Sequence[str], material: str, conclusion: str = ""
    ) -> Dict[str, Any]:
        """返回 ``{n_total, n_supported, support_rate, source_counts, items,
        conclusion_established, missing, error}``。

        ``support_rate`` 的分母是**属于这条答案的断言**（``part_of_answer`` 不为 false）：
        离题的条目是噪声，既不该算进覆盖面，也不该被当成"一条没依据的断言"来惩罚；
        它们原样留在 items 里，由 RCA 删掉。
        """
        statements = [str(s).strip() for s in (statements or []) if str(s).strip()]
        statements = statements[: self.max_assertions]
        empty = {
            "n_total": 0,
            "n_supported": 0,
            "support_rate": None,
            "n_total_all": 0,
            "n_supported_all": 0,
            "support_rate_all": None,
            "source_counts": {SOURCE_INTERNAL: 0, SOURCE_EXTERNAL: 0, SOURCE_NONE: 0},
            "items": [],
            "error": None,
            "conclusion_established": None,
            "missing": [],
        }
        if not statements:
            return empty

        try:
            llm = self.llm_factory.create(model=self.model, temperature=self.temperature)
            resp = await llm.ainvoke(self._build_prompt(query, statements, material, conclusion))
            data = extract_json_object(str(getattr(resp, "content", resp) or "")) or {}
            raw_items = data.get("assertions") or []
            established = data.get("conclusion_established")
            missing = [str(m).strip() for m in (data.get("missing") or []) if str(m).strip()]
        except Exception as exc:  # noqa: BLE001 - 审计失败不该毁掉整轮推理
            logger.warning("[Audit] 轨迹审计失败: %s", exc)
            out = dict(empty)
            out["n_total"] = len(statements)
            out["error"] = f"{type(exc).__name__}: {exc}"
            return out

        if not raw_items:
            out = dict(empty)
            out["n_total"] = len(statements)
            out["error"] = "审计模型没有返回可解析的逐条判定"
            return out

        by_statement: Dict[str, Dict[str, Any]] = {}
        for it in raw_items:
            if isinstance(it, dict) and str(it.get("statement") or "").strip():
                by_statement[str(it["statement"]).strip()] = it

        items: List[Dict[str, Any]] = []
        counts = {SOURCE_INTERNAL: 0, SOURCE_EXTERNAL: 0, SOURCE_NONE: 0}
        n_supported = 0
        n_supported_all = 0  # 严格口径：全部断言里支持的条数（不按 part_of_answer 剔除）
        n_in_answer = 0
        for s in statements:
            it = by_statement.get(s) or {}
            supported = bool(it.get("supported"))
            source = str(it.get("source") or "").strip().lower()
            if not supported or source not in (SOURCE_INTERNAL, SOURCE_EXTERNAL):
                source = SOURCE_NONE
            # 模型没给这个字段时按"属于答案"处理，不然一次漏答就把分母清空
            part = it.get("part_of_answer")
            part = True if part is None else bool(part)
            if supported:
                n_supported_all += 1
            if part:
                n_in_answer += 1
                counts[source] = counts.get(source, 0) + 1
                if supported:
                    n_supported += 1
            items.append(
                {
                    "statement": s,
                    "supported": supported,
                    "source": source,
                    "part_of_answer": part,
                    "evidence": str(it.get("evidence") or "")[:600],
                }
            )

        # 确定性护栏：材料里只有外部工具时，「内部依据」不可能存在。
        if material_is_external_only(material):
            coerced = 0
            for it in items:
                if it["source"] == SOURCE_INTERNAL:
                    it["source"] = SOURCE_EXTERNAL
                    coerced += 1
            if coerced:
                logger.info("[Audit] 材料只有外部工具，%d 条 internal 改判 external", coerced)
                counts = {SOURCE_INTERNAL: 0, SOURCE_EXTERNAL: 0, SOURCE_NONE: 0}
                for it in items:
                    if it["part_of_answer"]:
                        counts[it["source"]] = counts.get(it["source"], 0) + 1

        return {
            "n_total": n_in_answer,
            "n_total_all": len(statements),
            "n_supported": n_supported,
            "n_supported_all": n_supported_all,
            "conclusion_established": (None if established is None else bool(established)),
            "missing": missing[:8],
            # 分母是"属于这条答案的断言"：离题的条目已按 part_of_answer 剔除，
            # 用 len(statements) 会把噪声算进分母（实测 6/6 被算成 0.4）。
            "support_rate": (round(n_supported / n_in_answer, 4) if n_in_answer else None),
            # 严格口径：不剔除任何断言。审稿人质疑"分母是不是挑过"时用它对照。
            "support_rate_all": (
                round(n_supported_all / len(statements), 4) if statements else None
            ),
            "source_counts": counts,
            "summary": str(data.get("summary") or "")[:400],
            "items": items,
            "error": None,
        }


def as_diagnoses(audit: Dict[str, Any]) -> List[Dict[str, Any]]:
    """把审计结果翻成 RCA 的诊断输入。

    三类都要进去：无依据的断言、离题的断言（结论不依赖它，应删）、
    以及"结论缺什么"（结论推不出来时，明确告诉 RCA 要补哪一侧的断言）。
    """
    out: List[Dict[str, Any]] = []
    for it in audit.get("items") or []:
        if it.get("part_of_answer", True) is False:
            out.append(
                {
                    # 键名是 "statement"：RCA 侧 _format_assertion_diagnosis 读的就是
                    # d.get("statement")。这里早先写的是 "assertion"，于是每条反馈里的
                    # 断言都是空串，把"哪条断言有问题"这个最关键的信息丢了。
                    "statement": it.get("statement"),
                    "kind": "assertion",
                    "diagnosis": {
                        "verdict": "not_part_of_answer",
                        "issues": ["结论不依赖这条断言；它只是检索时碰巧匹配到的记录，应删除"],
                    },
                }
            )
            continue
        if not it.get("supported"):
            out.append(
                {
                    "statement": it.get("statement"),
                    "kind": "assertion",
                    "diagnosis": {
                        "verdict": "unsupported",
                        "issues": ["材料中没有依据" if it.get("source") == "none" else ""],
                    },
                }
            )
    for gap in audit.get("missing") or []:
        out.append(
            {
                "statement": "",
                "kind": "argument_gap",
                "diagnosis": {
                    "verdict": "conclusion_not_established",
                    "issues": [str(gap)],
                },
            }
        )
    return out


def hypothesis_statements(hypothesis: Any) -> List[str]:
    """把一份解释拆成待判定的断言列表：二元断言 + n 元断言（超边）。

    只有一份实现：轨迹审计与贝叶斯惊奇度必须看同一组断言，否则两个指标在量不同的东西。
    """
    from ..validation.protocol import is_valid_assertion

    statements: List[str] = []
    for b in getattr(hypothesis, "binary_relations", None) or []:
        if is_valid_assertion("binary", head=b.head, tail=b.tail):
            statements.append(f"({b.head}) --[{b.relation}]--> ({b.tail})")
    for h in getattr(hypothesis, "hyperedges", None) or []:
        if is_valid_assertion(
            "hyperedge", entities=list(h.entities or []), description=h.description
        ):
            statements.append(f"({', '.join(h.entities)}) -> {h.description}")
    return statements


async def audit_hypothesis(
    auditor: TrajectoryAuditor,
    hypothesis: Any,
    material: str,
    query: str = "",
) -> Dict[str, Any]:
    """按检索轨迹审计解释里的每一条断言（二元 + 超边，超边整体算一条）。

    结论一并送去：除了"有没有依据"，还要判"这些断言能不能推出结论"。
    """
    return await auditor.audit(
        query,
        hypothesis_statements(hypothesis),
        material,
        conclusion=str(getattr(hypothesis, "conclusion", "") or ""),
    )


__all__ = [
    "TrajectoryAuditor",
    "audit_hypothesis",
    "hypothesis_statements",
    "format_material",
    "as_diagnoses",
    "SOURCE_INTERNAL",
    "SOURCE_EXTERNAL",
    "SOURCE_NONE",
    "AUDIT_SYSTEM_PROMPT",
]
