#!/usr/bin/env python
"""Shared chunk-cache helpers for the materialize and rebuild commands."""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from spacekg.agents.core.segmentation import segment_text
from spacekg.agents.text_clean import clean_full_text, expand_abbreviations

_STRICT_ENCODINGS = ("utf-8-sig", "utf-8")
_LEGACY_ENCODINGS = ("gb18030", "cp1252", "latin-1")

DEFAULT_CHUNK_SIZE = 3000
DEFAULT_MIN_CHUNK_SIZE = 200

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_MIN_CHUNK_SIZE",
    "build_chunk_payload",
    "clean_and_expand",
    "clean_and_segment",
    "decode_bytes",
    "read_pipeline_chunking",
    "segment_source",
    "write_chunks",
]

def _encoding_damage(text: str) -> int:
    """估算一段解码结果里"乱码/控制字符"的数量，供 legacy 编码择优。"""
    damage = text.count("\ufffd")
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in "\t\n\r":
            damage += 1
        elif ch in "\u00c2\u00c3\u00e2\u20ac":
            damage += 1
    return damage

def decode_bytes(data: bytes) -> str:
    """把 md 原始字节解码成 str（utf-8 优先，legacy 选损伤最小），与 IngestionAgent 一致。"""
    if not data:
        return ""
    for enc in _STRICT_ENCODINGS:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    candidates = []
    for enc in _LEGACY_ENCODINGS:
        try:
            candidates.append(data.decode(enc))
        except UnicodeDecodeError:
            continue
    if not candidates:
        return data.decode("utf-8", errors="ignore")
    return min(candidates, key=_encoding_damage)

def read_pipeline_chunking() -> Tuple[int, int]:
    """从 ``config/pipeline.yaml`` 读 ``(chunk_size, min_chunk_size)``；读不到就用默认值。"""
    cfg = ROOT / "config" / "pipeline.yaml"
    defaults = (DEFAULT_CHUNK_SIZE, DEFAULT_MIN_CHUNK_SIZE)
    if not cfg.exists():
        return defaults
    try:
        import yaml

        data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
        chunking = data.get("chunking") or {}
        return int(chunking.get("chunk_size", defaults[0])), int(
            chunking.get("min_chunk_size", defaults[1])
        )
    except Exception:
        return defaults

def clean_and_expand(text: str) -> str:
    """清洗 md 全文并展开缩写，返回分块前的正文（也与构建时记录的 text_length 对齐）。"""
    cleaned = clean_full_text(text)
    expanded, _ = expand_abbreviations(cleaned)
    return expanded

def segment_source(
    text: str, source_file: str, chunk_size: int, min_chunk_size: int
) -> List[Dict[str, Any]]:
    """对已清洗的正文切块，返回 ``agent.core.segmentation.segment_text`` 的 segments。"""
    return segment_text(text, {"source_file": source_file}, chunk_size, min_chunk_size)

def clean_and_segment(
    text: str, source_file: str, chunk_size: int, min_chunk_size: int
) -> Tuple[List[Dict[str, Any]], str]:
    """清洗 + 切块一步到位，返回 ``(segments, expanded)``。

    ``expanded`` 是展开缩写后的正文长度来源，供 ``rebuild_chunks.py`` 的
    ``--raw-check`` 比对构建时记录的 ``text_length``；不需要时直接丢弃即可。
    """
    expanded = clean_and_expand(text)
    return segment_source(expanded, source_file, chunk_size, min_chunk_size), expanded

def build_chunk_payload(
    source_file: str, suffix: str, segments: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """块缓存 JSON 的唯一格式定义：``source_file`` / ``cache_suffix`` / ``chunk_count`` / ``chunks``。"""
    return {
        "source_file": source_file,
        "cache_suffix": suffix,
        "chunk_count": len(segments),
        "chunks": segments,
    }

def write_chunks(
    dst: Path, source_file: str, suffix: str, segments: List[Dict[str, Any]]
) -> None:
    """按 :func:`build_chunk_payload` 的格式把块缓存写到 ``dst``（父目录自动创建）。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = build_chunk_payload(source_file, suffix, segments)
    dst.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")