"""protocol.py — 核验口径的唯一来源：判定词表、默认参数、有效性判断、证据纪律。

口径只写一次，表 5（抽取正确率）与表 6（断言支持率）共用。

核验默认不预取：证据由核验智能体自己检索；零工具调用会被打回一次并要求先检索，
比例记入 no_tool_call_rate。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_VERIFY_ITERATIONS = 20
DEFAULT_ENABLE_WEB_SEARCH = True

#: 判定未调用任何工具时打回几次要求它先检索（0 = 关闭）。
DEFAULT_NO_TOOL_CALL_RETRY = 1

NO_TOOL_CALL_RETRY_PROMPT = (
    "Your previous answer called no tools, which does not meet the verification "
    "requirement.\n"
    "Call a retrieval tool first (check_relation / check_hyperedge / resolve_entity / "
    "literature_search / web_search), read what it returns, and only then produce the "
    "judgment JSON.\n"
    "Do not answer from memory without tool output."
)

MODE_SUPPORT = "support"  # 表 6：断言是否被证据支持（二元）
MODE_EXTRACTION = "extraction"  # 表 5：抽取是否正确（三档）

JUDGMENT_SUPPORTED = "supported"
JUDGMENT_UNSUPPORTED = "unsupported"
JUDGMENT_CORRECT = "correct"
JUDGMENT_PARTIAL = "partial"
JUDGMENT_INCORRECT = "incorrect"
JUDGMENT_UNKNOWN = "unknown"

JUDGMENTS_SUPPORT: Tuple[str, ...] = (JUDGMENT_SUPPORTED, JUDGMENT_UNSUPPORTED)
#: 表 5 的加权正确率 = (correct + 0.5 × partial) / n
JUDGMENTS_EXTRACTION: Tuple[str, ...] = (
    JUDGMENT_CORRECT,
    JUDGMENT_PARTIAL,
    JUDGMENT_INCORRECT,
    JUDGMENT_UNKNOWN,
)

#: 超边最少成员数；不足此值不算超边，不计入任何统计。
MIN_HYPEREDGE_MEMBERS = 3

EVIDENCE_DISCIPLINE = """Evidence discipline (applies to both verification modes):
- Use only what the tools returned. Do not invent sources, identifiers or references.
- List the source tool and the key content for every supporting piece of evidence.
- Verify a hyperedge as a whole: decide whether the higher-order process is supported.
  Never split it into entity pairs, verify them separately and reassemble a conclusion.
- Check direction: the relation type and direction in the evidence (for example
  `A --[UPREGULATES_CuG]--> B`) must match the assertion. A reversed direction is not
  support.
- No evidence found means unsupported or not sufficiently confirmed. Do not fall back on
  prior knowledge.
- Absence from an external database is not an error: specialised concepts are widely
  missing from general ontologies.
"""


#: 从一页正文里按相关性选进材料的字符预算（≈2–3k token）。
#: 对应 Qwen-Agent 的 ``max_ref_token``：参考资料有预算，但不是砍头砍尾，
#: 而是切块打分、按分数填到预算为止。
REF_BUDGET_CHARS = 8000
#: 打分时的切块大小（字符）。
REF_CHUNK_CHARS = 800


def select_relevant(text: str, query: str, budget: int = REF_BUDGET_CHARS) -> str:
    """把一页正文按与问题的相关性选进预算，返回选中的片段（保持原文顺序）。

    做法对应 Qwen-Agent ``BaseSearch``：切块 → 按相关性打分 → 填到预算为止。
    打分是词面重合（问题里的词在该块出现几次 + 该块长度归一），不调模型、不抓外部服务。
    选不中的块直接不留 —— 这与"按位置砍掉尾部"不同：留下的每一块都和问题有关，
    而且块与块之间用 `[...]` 标出缺口，读者知道中间有内容没选。
    """
    text = (text or "").strip()
    if not text:
        return ""
    if len(text) <= budget:
        return text

    chunks = [text[i : i + REF_CHUNK_CHARS] for i in range(0, len(text), REF_CHUNK_CHARS)]
    terms = [t for t in _query_terms(query) if len(t) > 1]
    if not terms:
        return text[:budget]

    scored = []
    for i, ch in enumerate(chunks):
        low = ch.lower()
        hits = sum(low.count(t) for t in terms)
        scored.append((hits, i))
    scored.sort(key=lambda x: (-x[0], x[1]))

    picked, used = set(), 0
    for hits, i in scored:
        if used >= budget:
            break
        picked.add(i)
        used += len(chunks[i])

    out, prev = [], None
    for i in sorted(picked):
        if prev is not None and i != prev + 1:
            out.append("[...]")
        out.append(chunks[i])
        prev = i
    return "\n".join(out)


def _query_terms(query: str) -> List[str]:
    """把问题拆成用于打分的词：英文按空白/标点切，中文按字（2 字窗口）。"""
    import re

    q = (query or "").lower()
    words = [w for w in re.split(r"[^0-9a-zA-Z\u4e00-\u9fff]+", q) if w]
    terms: List[str] = []
    for w in words:
        if re.fullmatch(r"[\u4e00-\u9fff]+", w):
            terms.extend(w[i : i + 2] for i in range(max(1, len(w) - 1)))
        else:
            terms.append(w)
    return terms


def invalid_reason(kind: str, item: Dict[str, Any]) -> str:
    """条目无效的原因；有效返回空串。kind 取 entity / binary / hyperedge。"""
    item = item or {}
    if kind == "entity":
        return "" if str(item.get("name") or "").strip() else "实体名为空"
    if kind == "binary":
        if not str(item.get("head") or "").strip():
            return "head 为空"
        if not str(item.get("tail") or "").strip():
            return "tail 为空"
        return ""
    if kind == "hyperedge":
        n = len(item.get("entities") or [])
        if n < MIN_HYPEREDGE_MEMBERS:
            return f"超边成员不足 {MIN_HYPEREDGE_MEMBERS} 个（实际 {n}）"
        return "" if str(item.get("description") or "").strip() else "超边描述为空"
    return ""


def is_valid_unit(kind: str, item: Dict[str, Any]) -> bool:
    """该知识单元是否计入统计（表 5 抽样池与表 6 断言集合共用）。"""
    return not invalid_reason(kind, item)


def is_valid_assertion(
    kind: str,
    head: str = "",
    relation: str = "",
    tail: str = "",
    entities: Optional[Sequence[str]] = None,
    description: str = "",
) -> bool:
    """按字段判断断言是否有效（解析阶段与执行器共用同一口径）。"""
    if kind == "hyperedge":
        return is_valid_unit(
            "hyperedge", {"entities": list(entities or []), "description": description}
        )
    return is_valid_unit("binary", {"head": head, "tail": tail})


__all__ = [
    "DEFAULT_VERIFY_ITERATIONS",
    "DEFAULT_ENABLE_WEB_SEARCH",
    "DEFAULT_NO_TOOL_CALL_RETRY",
    "NO_TOOL_CALL_RETRY_PROMPT",
    "MODE_SUPPORT",
    "MODE_EXTRACTION",
    "select_relevant",
    "REF_BUDGET_CHARS",
    "JUDGMENT_SUPPORTED",
    "JUDGMENT_UNSUPPORTED",
    "JUDGMENT_CORRECT",
    "JUDGMENT_PARTIAL",
    "JUDGMENT_INCORRECT",
    "JUDGMENT_UNKNOWN",
    "JUDGMENTS_SUPPORT",
    "JUDGMENTS_EXTRACTION",
    "MIN_HYPEREDGE_MEMBERS",
    "EVIDENCE_DISCIPLINE",
    "invalid_reason",
    "is_valid_unit",
    "is_valid_assertion",
]
