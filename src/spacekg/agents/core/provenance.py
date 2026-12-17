"""Map text spans to source chunk identifiers."""

from __future__ import annotations

from typing import Any, Dict

def text_source_chunk_id(source: Dict[str, Any]) -> int:
    """返回该文本来源对应的原始块号；无父块号时退回 ``chunk_index``。"""
    parent = source.get("parent_chunk_index")
    if parent is not None:
        try:
            return int(parent)
        except (TypeError, ValueError):
            pass
    try:
        return int(source.get("chunk_index", -1))
    except (TypeError, ValueError):
        return -1

__all__ = ["text_source_chunk_id"]
