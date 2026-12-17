"""Shared helpers for the hypothesis pipeline."""
from __future__ import annotations

import re

def slug(text: str, limit: int = 40) -> str:
    """把方向名压成可用作文件名主干的形式。"""
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", str(text)).strip("_")
    return s[:limit] or "run"

def unique(items) -> list:
    """按出现顺序去重（大小写不敏感），保留原始写法。"""
    out, seen = [], set()
    for item in items:
        text = str(item or "").strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out
