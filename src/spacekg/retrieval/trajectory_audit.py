"""轨迹审计。用一次 LLM 调用判定断言是否有据、来源及结论可推出性。"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from spacekg.evalkit.json_utils import extract_json_object

logger = logging.getLogger(__name__)

SOURCE_INTERNAL = "internal"
SOURCE_EXTERNAL = "external"
SOURCE_NONE = "none"

def coerce_bool(value: Any, default: Optional[bool] = None) -> Optional[bool]:
    """把模型返回的布尔字段收敛成真正的 bool。

    审计器要求 JSON 布尔，但模型经常回 ``"false"`` / ``"no"`` / ``0``。直接用
    ``bool(value)`` 会把字符串 ``"false"`` 当成 True——支持率与结论可推出性都会
    系统性偏高。无法识别时返回 ``default``，由调用方决定保守值。
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if s in ("true", "yes", "y", "1", "supported", "established",
             "partial", "partially", "partly", "mostly", "mostly supported",
             "partially supported", "yes, mostly", "yes, partially"):
        return True
    if s in ("false", "no", "n", "0", "unsupported", "not_established",
             "not established", "not supported", "no evidence", "none"):
        return False
    return default

AUDIT_SYSTEM_PROMPT = """You audit how a set of research assertions was produced. You are given the
material the generating agent had access to before it answered, and the assertions it produced.
For every assertion, decide whether that material supports it, and if so, which side the support
came from.

You have no tools. Judge only from the material given.

Support rule:
- This is a **semantic judgement over the whole material**, not a lookup. Read all of it and ask:
  given this material, does the assertion hold? Paraphrase, a synonym for the same entity, a
  different casing or a different unit is the same claim - do not require the wording to match.
- The material is exactly what the generating agent saw before writing. The question is whether
  the assertion holds *given that material*, not whether a particular sentence can be found in it.
- **Do not decide by the presence or absence of a citation.** An assertion with no quoted
  sentence can still be established by the material as a whole, and an assertion with a quote
  attached can still be unsupported if the quote does not actually carry it. Conversely, a
  retrieved unit is not support by itself: its content has to back the claim.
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
- "internal"  — material from the study's own knowledge graph or its source corpus: the graph
  neighborhood, the relations/hyperedges matched or walked by the framework itself, or passages
  and chunks retrieved from the study corpus (including vector retrieval over that corpus).
- "external"  — material from outside the study corpus. The current pipeline has no external
  retrieval tools, so this should not occur; if it does, name the outside source in `evidence`.
- "none"      — supported = false.

Output this JSON only:
{
  "assertions": [
    {"index": 1, "statement": "<copied verbatim from the input>", "supported": true,
     "source": "internal", "part_of_answer": true,
     "evidence": "<the material that supports it>"}
  ],
  "conclusion_established": false,
  "missing": ["<what the conclusion needs but no assertion supplies>"],
  "summary": "<one sentence>"
}

`index` is the 1-based number printed next to the assertion in the input. Return exactly
one object for every input assertion; never omit one.
"""

def format_material(
    neighborhood_info: Optional[Dict[str, Any]] = None,
    retrieved_text: str = "",
    passages: str = "",
    graph_matches: Optional[Sequence[Dict[str, Any]]] = None,
    evidence_limit: Optional[int] = 800,
    max_graph_matches: Optional[int] = 12,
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
        matches = list(graph_matches)
        if max_graph_matches is not None:
            matches = matches[:max_graph_matches]
        for m in matches:
            text = str(m.get("statement") or m.get("text") or "").strip()
            if not text:
                if m.get("kind") == "hyperedge":
                    text = "(%s) %s" % (
                        ", ".join(m.get("entities") or []),
                        str(m.get("description") or ""),
                    )
                else:
                    text = "%s --[%s]--> %s" % (
                        m.get("head", ""),
                        m.get("relation", ""),
                        m.get("tail", ""),
                    )
            ev = str(m.get("evidence") or "")
            if evidence_limit is not None:
                ev = ev[:evidence_limit]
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
            f"Assertions to audit (one output object per number; copy `statement` verbatim "
            f"and set `index` to its number):\n"
            f"{listed}\n\n"
            f"Material available to the generating agent:\n{material or '(empty)'}\n"
        )

    async def audit(
        self,
        query: str,
        statements: Sequence[str],
        material: str,
        conclusion: str = "",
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
            "missing_indices": [],
        }
        if not statements:
            return empty

        try:
            llm = self.llm_factory.create(model=self.model, temperature=self.temperature)
            resp = await llm.ainvoke(self._build_prompt(query, statements, material, conclusion))
            data = extract_json_object(str(getattr(resp, "content", resp) or "")) or {}
            raw_items = data.get("assertions") or []
            if not isinstance(raw_items, list):
                raw_items = []
            established = coerce_bool(data.get("conclusion_established"))
            missing_raw = data.get("missing") or []
            if isinstance(missing_raw, str):
                missing_raw = [missing_raw]
            missing = [
                str(m).strip() for m in missing_raw
                if isinstance(m, (str, int, float)) and str(m).strip()
            ]
        except Exception as exc:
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

        by_index: Dict[int, Dict[str, Any]] = {}
        by_statement: Dict[str, Dict[str, Any]] = {}
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            stmt = str(it.get("statement") or "").strip()
            if stmt:
                by_statement[stmt] = it
            raw_index = it.get("index")
            if raw_index is None:
                continue
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                continue
            if 1 <= index <= len(statements):
                by_index[index] = it

        items: List[Dict[str, Any]] = []
        counts = {SOURCE_INTERNAL: 0, SOURCE_EXTERNAL: 0, SOURCE_NONE: 0}
        n_supported = 0
        n_supported_all = 0
        n_in_answer = 0
        missing_indices: List[int] = []
        for index, s in enumerate(statements, 1):
            it = by_index.get(index) or by_statement.get(s)
            if it is None:
                missing_indices.append(index)
                continue
            supported = coerce_bool(it.get("supported"), default=False)
            source = str(it.get("source") or "").strip().lower().strip(".;,")
            if not supported or source not in (SOURCE_INTERNAL, SOURCE_EXTERNAL):
                source = SOURCE_NONE
            part = coerce_bool(it.get("part_of_answer"), default=True)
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

        if missing_indices:
            out = dict(empty)
            out["n_total"] = len(statements)
            out["n_total_all"] = len(statements)
            out["error"] = (
                f"审计模型漏判 {len(missing_indices)}/{len(statements)} 条断言"
                f"（编号 {missing_indices[:10]}）；未匹配条目不能静默判为 unsupported"
            )
            out["missing_indices"] = missing_indices
            return out

        return {
            "n_total": n_in_answer,
            "n_total_all": len(statements),
            "n_supported": n_supported,
            "n_supported_all": n_supported_all,
            "conclusion_established": (None if established is None else bool(established)),
            "missing": missing[:8],
            "support_rate": (round(n_supported / n_in_answer, 4) if n_in_answer else None),
            "support_rate_all": (
                round(n_supported_all / len(statements), 4) if statements else None
            ),
            "source_counts": counts,
            "summary": str(data.get("summary") or "")[:400],
            "items": items,
            "error": None,
        }

__all__ = [
    "TrajectoryAuditor",
    "format_material",
    "SOURCE_INTERNAL",
    "SOURCE_EXTERNAL",
    "SOURCE_NONE",
    "AUDIT_SYSTEM_PROMPT",
    "coerce_bool",
]
