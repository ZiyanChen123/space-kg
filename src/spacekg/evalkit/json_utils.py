"""从 LLM 回复中稳健提取 JSON。处理代码围栏、思维链块、嵌套对象和截断对象。"""

from __future__ import annotations

import json
import re
from itertools import permutations
from typing import Any, Dict, Iterator, Optional

def iter_jsonl(text: str) -> Iterator[str]:
    """逐条产出 JSONL 行，只按 ``\\n`` 切分。

    不能用 ``str.splitlines()``：它会把 JSON 字符串里合法的 U+2028/U+2029
    也当成换行，导致一条记录被拆成多个非法片段，读者再静默跳过整条。
    """
    for line in (text or "").split("\n"):
        line = line.strip().lstrip("\ufeff")
        if line:
            yield line

_THINK_PAIR_RE = re.compile(
    r"<think(?:ing)?\b[^>]*>.*?</think(?:ing)?\s*>"
    r"|<[|｜][^>]*think[^>]*>.*?<[|｜]\s*end[^>]*>",
    re.DOTALL | re.IGNORECASE,
)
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

def _repair_swapped_tail(text: str) -> Optional[Dict[str, Any]]:
    """Repair JSON with swapped trailing braces/brackets, e.g. ``["text"}]``.

    Only the trailing run of closing brackets is rearranged; the content is unchanged.
    """
    if not text:
        return None
    end = len(text)
    start = end
    while start > 0 and text[start - 1] in "}]":
        start -= 1
    tail = text[start:end]
    if len(tail) < 2 or len(tail) > 6:
        return None
    if len(set(tail)) < 2:
        return None
    body = text[:start]
    for perm in dict.fromkeys(permutations(tail)):
        if perm == tuple(tail):
            continue
        try:
            data = json.loads(body + "".join(perm))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None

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
      3. Reordered closing brackets at the tail (``...}]`` -> ``...]}``).
      4. Innermost ``{...}`` regex, but only when it is not nested inside an
         unclosed outer brace group.
    Returns ``{}`` on failure.
    """
    if not content:
        return {}

    content = strip_code_fence(strip_reasoning_blocks(content))

    candidate = _find_outermost_object(content)
    if candidate is not None:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(content[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    swapped = _repair_swapped_tail(content)
    if swapped:
        return swapped

    for match in re.finditer(r"\{[^{}]*\}", content, re.DOTALL):
        prefix = content[: match.start()]
        if prefix.count("{") != prefix.count("}"):
            continue
        try:
            data = json.loads(match.group())
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue

    return {}

__all__ = [
    "extract_json_object",
    "iter_jsonl",
    "repair_json_text",
    "slice_json_span",
    "strip_code_fence",
    "strip_reasoning_blocks",
]
