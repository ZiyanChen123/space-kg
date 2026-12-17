"""纯函数文本分块与相似度工具。切分逻辑与 ChunkerAgent 一致，不依赖 LLM/langchain。"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional

HEADERS = sorted(
    [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4"), ("#####", "h5"), ("######", "h6")],
    key=lambda x: len(x[0]),
    reverse=True,
)

def is_valid_heading(line: str, sep: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith(sep):
        return False
    after_sep = stripped[len(sep):].strip()
    if not after_sep:
        return False
    if re.match(r"^[\d\s\.\-]+$", after_sep):
        return False
    if after_sep.lower().startswith("todo") or after_sep.lower().startswith("fixme"):
        return False
    return True

def split_by_headers(text: str, metadata: Optional[Dict[str, Any]] = None) -> List[str]:
    """按 Markdown 标题切段，返回去重后的段落文本（与 ChunkerAgent 一致）。"""
    lines = text.split("\n")
    paragraphs: List[str] = []
    seen_headers = set()
    seen_content_hashes = set()
    current_content: List[str] = []

    def flush() -> None:
        nonlocal current_content
        if not current_content:
            return
        content_str = "\n".join(current_content).strip()
        digest = hashlib.md5(content_str.encode()).hexdigest()
        if content_str and digest not in seen_content_hashes:
            seen_content_hashes.add(digest)
            paragraphs.append(content_str)
        current_content = []

    for line in lines:
        header_level = None
        header_data = None
        for sep, _name in HEADERS:
            if is_valid_heading(line, sep):
                header_level = len(sep)
                header_data = line.strip()[len(sep):].strip()
                break

        if header_level is not None:
            header_key = f"{header_level}_{header_data}"
            if header_key in seen_headers:
                continue
            seen_headers.add(header_key)
            flush()
            current_content.append(line)
        else:
            current_content.append(line)

    flush()
    return paragraphs

def split_long_paragraph(text: str, target_size: int) -> List[str]:
    """超长段落按句末/分号切成不超过 target_size 的片段（与 ChunkerAgent 一致）。"""
    if not text or len(text) <= target_size:
        return [text]

    sentence_endings = r"(?<=[。！？.!?])\s*"
    sentences = re.split(sentence_endings, text)

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        sent_len = len(sent)

        if sent_len > target_size:
            if current:
                chunks.append("".join(current))
                current, current_len = [], 0

            sub_parts = re.split(r"(?<=[,;，；])\s*", sent)
            for part in sub_parts:
                part = part.strip()
                if not part:
                    continue
                if len(part) > target_size:
                    for i in range(0, len(part), target_size):
                        chunks.append(part[i:i + target_size])
                else:
                    chunks.append(part)
            continue

        if current_len + sent_len > target_size and current:
            chunks.append("".join(current))
            current, current_len = [], 0

        current.append(sent)
        current_len += sent_len

    if current:
        chunks.append("".join(current))

    return chunks

def segment_text(
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
    chunk_size: int = 3000,
    min_chunk_size: int = 200,
) -> List[Dict[str, Any]]:
    """把清洗/缩写展开后的全文切成 segments（含 chunk_index，尚未打相关性分）。"""
    paragraphs = split_by_headers(text, metadata)
    segments: List[Dict[str, Any]] = []
    chunk_counter = 0
    buffer_parts: List[str] = []
    buffer_len = 0

    def append(text_value: str) -> None:
        nonlocal chunk_counter
        segments.append(
            {
                "text": text_value,
                "chunk_index": chunk_counter,
                "relevance_score": 0.0,
                "char_count": len(text_value),
            }
        )
        chunk_counter += 1

    for content in paragraphs:
        content = content.strip()
        if not content:
            continue

        if len(content) > chunk_size:
            if buffer_parts:
                append("".join(buffer_parts))
                buffer_parts, buffer_len = [], 0
            for sub_text in split_long_paragraph(content, chunk_size):
                sub_text = sub_text.strip()
                if len(sub_text) >= min_chunk_size:
                    append(sub_text)
            continue

        if buffer_len + len(content) >= chunk_size and buffer_parts:
            append("".join(buffer_parts))
            buffer_parts, buffer_len = [content], len(content)
        else:
            buffer_parts.append(content)
            buffer_len += len(content)

    if buffer_parts:
        tail = "".join(buffer_parts)
        if len(tail) >= min_chunk_size:
            append(tail)
        elif segments:
            segments[-1]["text"] = segments[-1]["text"] + "\n\n" + tail
            segments[-1]["char_count"] = len(segments[-1]["text"])

    return segments

__all__ = [
    "HEADERS",
    "is_valid_heading",
    "split_by_headers",
    "split_long_paragraph",
    "segment_text",
]
