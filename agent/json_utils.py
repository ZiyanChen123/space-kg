"""agent/json_utils.py — Robust JSON extraction from LLM responses.

Handles nested objects, markdown code fences, trailing prose, and truncated
objects. This module is the single implementation; ``agent.reasoning.json_utils``
re-exports it so the two copies cannot drift apart again.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional


def strip_code_fence(text: str) -> str:
    """Remove a surrounding ```json ... ``` (or ``` ... ```) fence."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


# Kept as a private alias for callers that imported the old name.
_strip_code_fence = strip_code_fence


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
                        candidate = text[idx: i + 1]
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

    content = strip_code_fence(content)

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
            data = json.loads(content[start: end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    # 3) innermost braces, only for genuinely top-level groups
    for match in re.finditer(r"\{[^{}]*\}", content, re.DOTALL):
        prefix = content[:match.start()]
        if prefix.count("{") != prefix.count("}"):
            continue  # nested inside an unclosed object -> would be a fragment
        try:
            data = json.loads(match.group())
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue

    return {}


__all__ = ["extract_json_object", "strip_code_fence"]
