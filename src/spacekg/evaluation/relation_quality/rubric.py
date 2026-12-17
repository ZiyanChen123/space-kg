"""Rubric prompts and response parsing for relation-quality judging."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .context import DEFAULT_MAX_CHARS, RenderedContext, render_context
from .units import EvalUnit

AXIS_VALUES: Dict[str, Tuple[str, ...]] = {
    "support": ("direct", "partial", "absent", "contradicted", "undecidable"),
    "factual": ("correct", "partly_correct", "incorrect", "unverifiable"),
    "specificity": ("specific", "moderate", "vague"),
    "endpoint": ("valid", "partly_valid", "invalid"),
}
AXES: Tuple[str, ...] = tuple(AXIS_VALUES)
REASON_MAX_WORDS = 60

RUBRIC_HEADER = """You are an expert biomedical knowledge-graph auditor. Evaluate the QUALITY OF
ONE RELATION extracted from a scientific paper into a knowledge graph, using ONLY the
materials below: the relation itself, the context of every entity involved, and the raw
source chunks retrieved from the paper. The entity descriptions are CONTEXT that helps you
interpret who/what the arguments are; do NOT verify the entity descriptions themselves.
Do not use outside knowledge.

Follow these steps IN ORDER, then emit the final JSON:
Step 1. State what the relation asserts: both arguments, the predicate, and its direction.
Step 2. Check the DIRECTION explicitly: the source must assert head -> tail. If the source
        asserts the opposite direction (source: X increases Y; the relation claims
        Y increases X), that is a REVERSED relation, not a direct one.
Step 3. Check the ENDPOINTS explicitly: the source must mention THIS head and THIS tail in
        THIS assertion. An endpoint that merely co-occurs in the same chunk/paper (a
        related but different entity) is not a valid endpoint.
Step 4. Commit to ONE label per axis BEFORE writing the justification ("commit-then-justify").
Step 5. Only then write a short reason (<= 60 words) stating WHAT the source chunks say about
        this relation; do not copy long excerpts.

Return one categorical label per axis (choose exactly one from each list):

- support (is the relation supported by the source chunks?):
    "direct"       = explicitly stated / fully supported by the chunks;
    "partial"      = the main proposition is supported, but an element is missing,
                     exaggerated, vague, or slightly wrong (e.g. correct pair, predicate
                     too general, or direction merely implied);
    "absent"       = the chunks do not support the relation and do not contradict it
                     (fabricated or over-generalised link);
    "contradicted" = the chunks explicitly contradict the relation (reversed direction,
                     negated effect, excluded link);
    "undecidable"  = materials are insufficient to decide. Prefer this over guessing.

- factual (is the statement factually correct per the chunks?):
    "correct" = consistent with the chunks; "partly_correct" = partly consistent;
    "incorrect" = inconsistent; "unverifiable" = chunks cannot verify it either way.

- specificity (how informative is the relation? STRICT boundary):
    "specific" = the predicate expresses a mechanism or causal relation
                 (causes / inhibits / upregulates / prevents / mediates / induces ...);
    "moderate" = a typed relation but generic (associated with / involved in / linked to);
    "vague"    = wholly uninformative ("related to", "has relation with").

- endpoint (are the arguments/entities right?):
    "valid" = both endpoints (all hyperedge members) are the right entities and plausible types;
    "partly_valid" = one endpoint is a broader/narrower concept than the source phrase;
    "invalid" = wrong endpoint/type, or reversed arguments.

Anchors (calibrate with these examples):
- support=partial: the pair is right but the predicate is stronger than the source
  (source says associated_with, the graph says causes).
- support=contradicted: the source asserts the relation in the OPPOSITE direction
  (source: X increases Y; graph: Y increases X), the effect is negated, or the link is excluded.
- support=absent: both entities appear in the chunk but no relation is asserted between them,
  or the claimed pair combines entities that the source never links in one assertion.
- endpoint=partly_valid: one endpoint is a broader concept than the source phrase.
- endpoint=invalid: an endpoint is a DIFFERENT entity that merely co-occurs in the same
  chunk/paper; the source must mention this exact entity for this assertion.
"""

RUBRIC_FOOTER = """TASK (repeated): evaluate the RELATION UNDER EVALUATION above, using the
ENTITY CONTEXT and SOURCE CHUNKS above. Return ONE JSON object and nothing else:

{
  "support": "direct | partial | absent | contradicted | undecidable",
  "factual": "correct | partly_correct | incorrect | unverifiable",
  "specificity": "specific | moderate | vague",
  "endpoint": "valid | partly_valid | invalid",
  "reason": "<= 60 words"
}

Requirements: all five fields are mandatory; labels must be exactly one of the listed values;
the reason must refer to what the source chunks state, not to outside knowledge; no markdown
fences, no extra keys, no numeric scores.
"""

PROMPT_TEMPLATE = RUBRIC_HEADER + "\n--- MATERIALS ---\n@@MATERIALS@@\n\n" + RUBRIC_FOOTER
MATERIALS_PLACEHOLDER = "@@MATERIALS@@"

#: 提示词的内容指纹（不是版本号）：只用来判断"是不是同一份提示词"。
PROMPT_SIGNATURE = "rq-" + hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:12]

REPAIR_MESSAGE = (
    "Your previous reply was not valid. Return ONE JSON object with exactly these keys: "
    '{"support": "direct|partial|absent|contradicted|undecidable", '
    '"factual": "correct|partly_correct|incorrect|unverifiable", '
    '"specificity": "specific|moderate|vague", '
    '"endpoint": "valid|partly_valid|invalid", '
    '"reason": "<= 60 words"}. '
    "No markdown, no other text."
)

_SYNONYMS: Dict[str, Dict[str, str]] = {
    "support": {
        "supported": "direct",
        "fully_supported": "direct",
        "partially_supported": "partial",
        "partial_support": "partial",
        "unsupported": "absent",
        "not_supported": "absent",
        "no_support": "absent",
        "contradict": "contradicted",
        "unknown": "undecidable",
        "unclear": "undecidable",
    },
    "factual": {
        "true": "correct",
        "partially_correct": "partly_correct",
        "partly_correct": "partly_correct",
        "partially_true": "partly_correct",
        "false": "incorrect",
        "unknown": "unverifiable",
        "undecidable": "unverifiable",
    },
    "specificity": {
        "specific_enough": "specific",
        "medium": "moderate",
        "generic": "vague",
        "uninformative": "vague",
    },
    "endpoint": {
        "partially_valid": "partly_valid",
        "partly_correct": "partly_valid",
        "invalid_endpoint": "invalid",
        "wrong": "invalid",
    },
}

@dataclass
class PromptBundle:
    """一条单元对应的一次判定输入。"""

    prompt: str
    rendered: RenderedContext
    prompt_signature: str = PROMPT_SIGNATURE
    max_chars: int = DEFAULT_MAX_CHARS

    def messages(self) -> List[Dict[str, str]]:
        return [{"role": "user", "content": self.prompt}]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_signature": self.prompt_signature,
            "char_count": self.rendered.char_count,
            "truncated": self.rendered.truncated,
            "truncation_notes": list(self.rendered.notes),
        }

def build_prompt(unit: EvalUnit, max_chars: int = DEFAULT_MAX_CHARS) -> PromptBundle:
    """渲染材料并套上 rubric 模板（任务→材料→任务/JSON）。"""
    rendered = render_context(unit, max_chars=max_chars)
    prompt = PROMPT_TEMPLATE.replace(MATERIALS_PLACEHOLDER, rendered.text)
    return PromptBundle(prompt=prompt, rendered=rendered, max_chars=max_chars)

# ------------------------------------------------------------------ 回复解析

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"\S+")

def _json_candidates(text: str) -> List[Dict[str, Any]]:
    """按"整段 → 围栏 → 花括号配平"的顺序收集所有含任一轴字段的 JSON 对象。"""
    found: List[Dict[str, Any]] = []

    def _add(raw: str) -> None:
        try:
            obj = json.loads(raw)
        except (ValueError, TypeError):
            return
        if isinstance(obj, dict) and any(axis in obj for axis in AXES):
            found.append(obj)

    stripped = text.strip()
    if stripped.startswith("{"):
        _add(stripped)
    for fenced in _FENCE_RE.finditer(text):
        _add(fenced.group(1))

    depth = 0
    start = -1
    for index, char in enumerate(text):
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                _add(text[start : index + 1])
                start = -1
    return found

def _normalise_label(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"[^a-z_]", "", text)
    return text

def _coerce_label(axis: str, value: Any) -> Optional[str]:
    raw = _normalise_label(value)
    if not raw:
        return None
    if raw in AXIS_VALUES[axis]:
        return raw
    return _SYNONYMS.get(axis, {}).get(raw)

def _truncate_reason(reason: Any) -> str:
    text = re.sub(r"\s+", " ", str(reason or "").strip())
    if not text:
        return ""
    words = _WORD_RE.findall(text)
    if len(words) <= REASON_MAX_WORDS:
        return text
    return " ".join(words[:REASON_MAX_WORDS])

def parse_reply(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """从裁判回复里取最后一个合法 JSON 判定。

    返回 ``(parsed, error)``。``parsed`` 为 ``None`` 时 ``error`` 说明原因
    （非法 JSON / 缺字段 / 非法取值），调用方按 ``unparsed`` 计。

    判定只含四轴标签与理由；不要求证据片段字段。
    """
    if not text or not str(text).strip():
        return None, "empty reply"

    candidates = _json_candidates(str(text))
    if not candidates:
        return None, "no JSON object with rubric axis fields"

    # 推理模型常先写草稿再给最终结论：取最后一个。
    data = candidates[-1]

    parsed: Dict[str, Any] = {}
    for axis in AXES:
        if axis not in data:
            return None, f"missing field: {axis}"
        label = _coerce_label(axis, data.get(axis))
        if label is None:
            return None, f"illegal {axis}: {data.get(axis)!r}"
        parsed[axis] = label

    if "reason" not in data:
        return None, "missing field: reason"
    reason = _truncate_reason(data.get("reason"))
    if not reason:
        return None, "empty reason"
    parsed["reason"] = reason
    return parsed, None

def validate_reply(data: Any) -> Optional[str]:
    """校验已解析的 dict（供测试/上层复用）；合法返回 ``None``。"""
    if not isinstance(data, dict):
        return "not a dict"
    for axis in AXES:
        if _coerce_label(axis, data.get(axis)) is None:
            return f"illegal {axis}"
    if not _truncate_reason(data.get("reason")):
        return "empty reason"
    return None

__all__ = [
    "AXES",
    "AXIS_VALUES",
    "MATERIALS_PLACEHOLDER",
    "PROMPT_SIGNATURE",
    "PROMPT_TEMPLATE",
    "PromptBundle",
    "REASON_MAX_WORDS",
    "REPAIR_MESSAGE",
    "RUBRIC_FOOTER",
    "RUBRIC_HEADER",
    "build_prompt",
    "parse_reply",
    "validate_reply",
]