"""agent/json_utils.py — Robust JSON extraction from LLM responses.

Handles nested objects, markdown code fences, trailing prose, and truncated
objects. This module is the single implementation; ``agent.reasoning.json_utils``
re-exports it so the two copies cannot drift apart again.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional


#: 本地小模型（qwen3 系）常把思维链一起吐到同一条消息里：`<think…>…</think>`、
#: `<thinking>…</thinking>` 或 DeepSeek 风格的 `<｜think▁>…<｜end▁of▁thinking｜>`。
#: 这些块里带花括号的推理文本会让"首个 { 到最后一个 }"的兜底截到错误范围。
_THINK_PAIR_RE = re.compile(
    r"<think(?:ing)?\b[^>]*>.*?</think(?:ing)?\s*>"
    r"|<[|｜][^>]*think[^>]*>.*?<[|｜]\s*end[^>]*>",
    re.DOTALL | re.IGNORECASE,
)
#: 只有开标记（说明输出被截断在推理阶段）的思维链：从开标记起到结尾整段丢弃。
#: 契约：未闭合即"模型没走出推理段"，其后出现的 JSON 是推理里的草稿，不是答案。
_THINK_OPEN_TAIL_RE = re.compile(
    r"<think(?:ing)?\b[^>]*>.*$|<[|｜][^>]*think[^>]*>.*$",
    re.DOTALL | re.IGNORECASE,
)


def strip_reasoning_blocks(text: str) -> str:
    """去掉思维链块（含被截断的未闭合块）；只删已知标记，正常文本不受影响。"""
    t = text or ""
    t = _THINK_PAIR_RE.sub("", t)
    return _THINK_OPEN_TAIL_RE.sub("", t).strip()


def strip_code_fence(text: str) -> str:
    """Remove a surrounding ```json ... ``` (or ``` ... ```) fence."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def slice_json_span(text: str) -> str:
    """取首个 ``{``/``[`` 到最后一个 ``}``/``]`` 的区间。

    只在截出来的片段本身是合法 JSON 时才收窄 —— JSON 后面若还跟着散文，散文里的
    括号会让"最后一个 }"落在正文里，直接采用会把本来完整的对象切坏。
    """
    t = (text or "").strip()
    if not t:
        return t
    starts = [i for i in (t.find("{"), t.find("[")) if i != -1]
    if not starts:
        return t
    start = min(starts)
    end = max(t.rfind("}"), t.rfind("]"))
    if end <= start:
        return t
    candidate = t[start : end + 1]
    try:
        json.loads(candidate)
    except ValueError:
        return t
    return candidate


def repair_json_text(text: str) -> str:
    """结构化输出修复三件套：去 think 块 → 剥 markdown 围栏 → 截首尾括号区间。

    纯函数、无新依赖，供本地小模型（不做 response_format 约束、会把推理和围栏一起
    输出）的解析路径复用。
    """
    return slice_json_span(strip_code_fence(strip_reasoning_blocks(text)))


def _find_outermost_object(text: str, start: int = 0) -> Optional[str]:
    """Return the first balanced top-level ``{...}`` block at/after ``start``.

    Supports nested objects (e.g. ``"relations": [{"head": "..."}]``).

    Only brace positions that begin at the top level are considered. Without that
    check, a truncated payload such as ``{"a": 1, "meta": {"n": 1}`` scanned on to
    the inner ``{`` and returned ``{"n": 1}`` as if it were the whole object, so the
    caller silently received a nested fragment instead of a parse failure.
    """
    text = strip_code_fence(text)
    idx = text.find("{", start)
    while idx != -1:
        prefix = text[:idx]
        if prefix.count("{") != prefix.count("}"):
            idx = text.find("{", idx + 1)
            continue

        depth = 0
        i = idx
        in_str = False
        escape = False
        while i < len(text):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[idx : i + 1]
                        try:
                            json.loads(candidate)
                        except json.JSONDecodeError:
                            # Balanced but not valid JSON; try the next top-level '{'.
                            break
                        return candidate
            i += 1
        idx = text.find("{", idx + 1)
    return None


def extract_json_object(content: str) -> Dict[str, Any]:
    """Extract a JSON object from an LLM response.

    Strategies, in order:
      1. Balanced outermost ``{...}`` scan (handles nesting).
      2. First ``{`` up to the last ``}`` (recovers some truncated payloads).
      3. Innermost ``{...}`` regex, but only when it is not nested inside an
         unclosed outer brace group.
    Returns ``{}`` on failure.
    """
    if not content:
        return {}

    # 思维链里的花括号会让下面"首个 { 到最后一个 }"的兜底截错范围，先整体去掉。
    content = strip_code_fence(strip_reasoning_blocks(content))

    # 1) outermost balanced object
    candidate = _find_outermost_object(content)
    if candidate is not None:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    # 2) first '{' to last '}' — a wider span is a better guess than a nested one
    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(content[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    # 3) innermost braces, only for genuinely top-level groups
    for match in re.finditer(r"\{[^{}]*\}", content, re.DOTALL):
        prefix = content[: match.start()]
        if prefix.count("{") != prefix.count("}"):
            continue  # nested inside an unclosed object -> would be a fragment
        try:
            data = json.loads(match.group())
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue

    return {}


__all__ = [
    "extract_json_object",
    "repair_json_text",
    "slice_json_span",
    "strip_code_fence",
    "strip_reasoning_blocks",
]
