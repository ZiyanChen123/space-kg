"""Render an evaluation unit into relation, entity and evidence context."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from .units import EVIDENCE_CHUNK_OCCURRENCE, EvalUnit

#: resolved 图的 evidence 里带 ``@[TYPE]$name$`` 实体标注；送审前还原成裸词，

_ANNOTATION_RE = re.compile(r"@\[([^\]]+)\]\$([^$]+)\$")
_LEGACY_ANNOTATION_RE = re.compile(r"@([A-Z][A-Z_]{2,})\$([^$]+)\$")

def strip_entity_markup(text: str) -> str:
    """把 ``@[PHENOTYPE]$poor sleep$`` 之类标注还原成 ``poor sleep``。"""
    if not text or "$" not in text:
        return str(text or "")
    out = str(text)
    for _ in range(5):
        before = out
        for pattern in (_ANNOTATION_RE, _LEGACY_ANNOTATION_RE):
            out = pattern.sub(r"\2", out)
        out = re.sub(r"@\[[^\]]*\]\s*(?!\$)", "", out)
        if out == before:
            break
    return out

DEFAULT_MAX_CHARS = 16_000
RELATION_MAX_CHARS = 2_000
ENTITY_BLOCK_MAX_CHARS = 6_000
PER_ENTITY_DESC_CHARS = 900

@dataclass
class RenderedContext:
    """渲染结果：分块文本 + 总文本 + 截断诊断。"""

    text: str
    relation_block: str = ""
    entity_block: str = ""
    source_block: str = ""
    truncated: bool = False
    char_count: int = 0
    notes: List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "char_count": self.char_count,
            "truncated": self.truncated,
            "notes": list(self.notes),
        }

def _clip(text: str, limit: int) -> tuple[str, bool]:
    text = str(text or "")
    if limit <= 0 or len(text) <= limit:
        return text, False
    return text[:limit].rstrip() + " …", True

def render_relation_block(unit: EvalUnit) -> str:
    """关系（或超边机制）本身：判定对象，放在材料最前面。"""
    lines: List[str] = ["--- RELATION UNDER EVALUATION ---"]
    if unit.kind == "binary":
        lines.append(
            f"Binary relation: ({unit.head}) --[{unit.relation}]--> ({unit.tail})"
        )
        lines.append(f"Head entity: {unit.head}")
        lines.append(f"Relation (predicate): {unit.relation}")
        lines.append(f"Tail entity: {unit.tail}")
    else:
        lines.append("Hyperedge (n-ary relation):")
        lines.append(f"Statement / mechanism: {unit.relation or '(not provided)'}")
        members = ", ".join(e.name for e in unit.entities if e.name)
        lines.append(f"Members ({len(unit.entities)}): {members or '(none)'}")

    if unit.evidence:
        lines.append("")
        lines.append(
            "Evidence sentence recorded by the graph builder "
            "(extracted span; may be incomplete):"
        )
        lines.append(strip_entity_markup(unit.evidence))
    else:
        origin_hint = (
            "This graph stores no evidence sentence; the raw source chunks below "
            "are the only evidence (evidence_origin=chunk_occurrence)."
            if unit.evidence_origin == EVIDENCE_CHUNK_OCCURRENCE
            else "No evidence sentence is recorded for this unit."
        )
        lines.append("")
        lines.append(origin_hint)
    return "\n".join(lines)

def _render_one_entity(index: int, ctx) -> str:
    name = str(ctx.name or "").strip()
    type_text = str(ctx.type or "").strip() or "unknown"
    lines = [f"{index}. Canonical name: {name}"]
    lines.append(f"   Type: {type_text}")

    aliases = ctx.prompt_aliases(limit=6)
    if aliases:
        lines.append("   Aliases: " + ", ".join(aliases))
    else:
        lines.append("   Aliases: (none recorded in this graph)")

    descriptions = ctx.prompt_descriptions()
    if descriptions:
        text, _ = _clip(" | ".join(descriptions), PER_ENTITY_DESC_CHARS)
        if ctx.description_kind == "merged":
            lines.append(
                "   Description (merged description, canonical.summary): " + text
            )
        else:
            lines.append("   Description (observed description): " + text)
    else:
        lines.append(
            "   Description: (this graph provides no entity description; "
            "judge from the name/type only)"
        )

    if ctx.missing_summary:
        lines.append(
            "   Note: merged entity without canonical.summary "
            "(observed description used instead; --allow-missing-summary)"
        )
    for note in ctx.notes or []:
        if note:
            lines.append(f"   Note: {note}")
    return "\n".join(lines)

def render_entity_block(unit: EvalUnit, max_chars: int = ENTITY_BLOCK_MAX_CHARS) -> tuple[str, bool]:
    """全部实体（二元关系 2 个端点 / 超边全部成员）的上下文。"""
    lines: List[str] = [
        "--- ENTITY CONTEXT (all entities involved; context only, not a claim to verify) ---"
    ]
    if not unit.entities:
        lines.append("(no entity record found for this unit)")
        return "\n".join(lines), False

    truncated = False
    for index, ctx in enumerate(unit.entities, 1):
        block = _render_one_entity(index, ctx)
        marker = "\n".join(lines) + "\n" + block
        if max_chars and len(marker) > max_chars:
            remaining = max_chars - len("\n".join(lines)) - 2
            if remaining > 200:
                clipped, _ = _clip(block, remaining)
                lines.append(clipped)
            lines.append("(more entities omitted: entity context budget reached)")
            truncated = True
            break
        lines.append(block)

    return "\n".join(lines), truncated

def render_source_block(unit: EvalUnit, max_chars: int) -> tuple[str, bool]:
    """来源文块：原文是唯一证据，预算内尽量多放。"""
    lines: List[str] = [
        "--- SOURCE CHUNKS (raw text retrieved from the paper; the only evidence) ---"
    ]
    if not unit.source_chunks:
        lines.append(
            "(no source chunk could be retrieved for this unit; if that leaves too "
            "little evidence, answer undecidable)"
        )
        return "\n".join(lines), False

    truncated = False
    for index, chunk in enumerate(unit.source_chunks, 1):
        header = f"[chunk {index}] {chunk.label()}"
        body = str(chunk.text or "").strip()
        block = header + "\n" + body
        used = len("\n".join(lines))
        remaining = max_chars - used - 2
        if max_chars > 0 and remaining <= 0:
            lines.append("(more source chunks omitted: source budget reached)")
            truncated = True
            break
        if max_chars > 0 and len(block) > remaining:
            clipped, _ = _clip(block, max(0, remaining))
            lines.append(clipped)
            lines.append("(source chunk truncated: source budget reached)")
            truncated = True
            break
        lines.append(block)
    return "\n".join(lines), truncated

def render_context(unit: EvalUnit, max_chars: int = DEFAULT_MAX_CHARS) -> RenderedContext:
    """渲染一条单元的全部材料，并保证总长度不超过 ``max_chars``。"""
    budget = int(max_chars) if max_chars else 0
    notes: List[str] = []
    truncated = False

    relation_block, clipped = _clip(render_relation_block(unit), RELATION_MAX_CHARS)
    if clipped:
        notes.append("relation block truncated")
        truncated = True

    entity_budget = ENTITY_BLOCK_MAX_CHARS
    if budget > 0:
        entity_budget = max(600, min(ENTITY_BLOCK_MAX_CHARS, budget - len(relation_block) - 400))
    entity_block, ent_trunc = render_entity_block(unit, entity_budget)
    if ent_trunc:
        notes.append("entity context truncated")
        truncated = True

    overhead = len(relation_block) + len(entity_block) + 8
    source_budget = (budget - overhead) if budget > 0 else 0
    if budget > 0 and source_budget <= 200:
        # 关系 + 实体已经把预算吃满：来源块只留一个提示，明确记录截断。
        source_block = (
            "--- SOURCE CHUNKS (raw text retrieved from the paper; the only evidence) ---\n"
            "(omitted: character budget reached; too little evidence to judge reliably)"
        )
        notes.append("source chunks omitted by budget")
        truncated = True
    else:
        source_block, src_trunc = render_source_block(unit, source_budget)
        if src_trunc:
            notes.append("source chunks truncated by budget")
            truncated = True

    text = "\n\n".join(
        block for block in (relation_block, entity_block, source_block) if block
    )
    if budget > 0 and len(text) > budget:
        text = text[:budget].rstrip()
        truncated = True
        notes.append("hard truncation at total character budget")

    return RenderedContext(
        text=text,
        relation_block=relation_block,
        entity_block=entity_block,
        source_block=source_block,
        truncated=truncated,
        char_count=len(text),
        notes=notes,
    )

__all__ = [
    "DEFAULT_MAX_CHARS",
    "ENTITY_BLOCK_MAX_CHARS",
    "PER_ENTITY_DESC_CHARS",
    "RELATION_MAX_CHARS",
    "RenderedContext",
    "render_context",
    "render_entity_block",
    "render_relation_block",
    "render_source_block",
    "strip_entity_markup",
]