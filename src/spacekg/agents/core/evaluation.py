"""抽取质量评估与修正智能体。按证据覆盖、类型和成员支持等信号打分并生成修正。"""
from __future__ import annotations

import asyncio
import re
import time
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, field_validator, model_validator
from langchain_core.messages import SystemMessage, HumanMessage

from ..base_agent import BaseAgent
from ..data_types import (
    IntermediateOutput,
    BinaryRelation,
    Hyperedge,
    KGEntity,
    QualityScore,
    source_chunk_ids as _chunk_ids_of,
)
from ..llm_factory import LLMFactory
from ..config import compute_quality_score, canonical_entity_type
from .rating import (
    clarity_label,
    fold_verdict_alias,
    label_key,
    judgement_label,
    labeled_mean,
    level_score,
    tier_from_judgement,
)

logger = logging.getLogger(__name__)

EVALUATION_VERSION = "eval-20261104-overlap3"

def _label_score(dimension: str, label: str, fallback: float) -> float:
    """把修正环节返回的三档标签换成 0/0.5/1；空值或认不出的值保留原分。"""
    canonical = label_key(dimension, label)
    if not canonical:
        return fallback
    return level_score(dimension, canonical)

_EVAL_KEYS = (
    "verdict",
    "verdict_missing",
    "clarity_level",
    "clarity_missing",
    "rating_samples",
    "verdict_reason",
    "member_support",
    "member_check_incomplete",
    "score_source",
    "evaluation_failed",
    "rating_partial",
    "tier",
)

def _strip_eval_keys(props: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(props or {})
    for key in _EVAL_KEYS:
        out.pop(key, None)
    return out

def _normalize_quote(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()

_ELLIPSIS_RE = re.compile(r"(?:\[{0,1}\s*(?:\.{3,}|…+)\s*\]{0,1})")

def _quote_in_source(quote: str, source_text: str) -> bool:
    """引用必须由原文片段按顺序组成；省略号表示中间被略去的原文。

    修正环节的模型可以凭空写一句"更好的证据"；不回源核对的话，下一轮评估
    会把它当成真实证据，把幻觉洗成 correct。只允许省略号分隔，不允许改写、
    拼句或调换顺序。
    """
    q = _normalize_quote(quote)
    if len(q) < 12:
        return False
    parts = []
    for part in _ELLIPSIS_RE.split(q):
        part = part.strip().strip(' .,;:()[]')
        if part:
            parts.append(part)
    if not parts or sum(len(p) for p in parts) < 12:
        return False
    if len(parts) > 1 and any(len(p) < 3 for p in parts):
        return False
    src = _normalize_quote(source_text)
    pos = 0
    for part in parts:
        idx = src.find(part, pos)
        if idx < 0:
            return False
        pos = idx + len(part)
    return True

def _content_tokens(text: str) -> List[str]:
    """去掉标点后的词元；大小写、标点差异不计入重合度。"""
    s = re.sub(r"[^0-9a-zA-Z一-鿿]+", " ", str(text or "").lower())
    return [t for t in s.split() if t]

def _lcs_ratio(a: List[str], b: List[str]) -> float:
    """a 在 b 中的最长公共子序列占 a 的比例（顺序敏感，标点/大小写不敏感）。"""
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for token in a:
        cur = [0]
        for j, other in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if token == other else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1] / len(a)

def evidence_overlap(new_evidence: str, source_text: str) -> float:
    """忽略标点的词元重合度，0–1；没有引文或原文时返回 0。"""
    if not str(new_evidence or "").strip() or not str(source_text or "").strip():
        return 0.0
    return round(_lcs_ratio(_content_tokens(new_evidence), _content_tokens(source_text)), 3)

def annotate_aliases(text: str, alias_map: Dict[str, List[str]]) -> str:
    """在证据/块文本里，把文章用的别名后面补上规范名。

    实体规范化会把 ``SANS`` 改写成全称、``T cells`` 改写成 ``T-cell``，而原文仍是旧写法。
    这里不做模糊匹配，只在文本中第一次出现别名时补一个括号注释：
    ``SANS (spaceflight-associated neuro-ocular syndrome)``。
    """
    if not text or not alias_map:
        return text
    out = text
    lowered = out.lower()
    for canonical, aliases in alias_map.items():
        if not canonical or canonical.lower() in lowered:
            continue
        for alias in aliases:
            if not alias or alias.strip().lower() == canonical.strip().lower():
                continue
            pattern = re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", re.IGNORECASE
            )
            if pattern.search(out):
                out = pattern.sub(lambda m: f"{m.group(0)} ({canonical})", out, count=1)
                break
    return out

class MemberSupport(BaseModel):
    """超边里单个成员是否被证据支持（逐项核对用）。"""

    member: str = Field(default="", description="Entity name as written in the hyperedge")
    supported: bool = Field(
        default=False,
        description="True only if the evidence names this entity or clearly denotes it "
        "(a synonym or an abbreviation spelled out in the evidence counts)",
    )

_VERDICT_MAP = {
    "correct": "correct",
    "supported": "correct",
    "true": "correct",
    "accurate": "correct",
    "valid": "correct",
    "faithful": "correct",
    "uncertain": "uncertain",
    "partial": "uncertain",
    "partially_correct": "uncertain",
    "partly_correct": "uncertain",
    "partially_supported": "uncertain",
    "partly_supported": "uncertain",
    "unsure": "uncertain",
    "unclear": "uncertain",
    "mixed": "uncertain",
    "ambiguous": "uncertain",
    "weak": "uncertain",
    "insufficient": "uncertain",
    "incorrect": "incorrect",
    "unsupported": "incorrect",
    "not_supported": "incorrect",
    "not supported": "incorrect",
    "false": "incorrect",
    "wrong": "incorrect",
    "contradicted": "incorrect",
    "invalid": "incorrect",
    "fabricated": "incorrect",
}

def _normalize_verdict_label(value: object) -> str:
    """把模型写出的 verdict 收进三档；认不出来（含空串）返回空串。

    只做一次归一，避免“before 归一成 uncertain”把真正的否定词
    （not supported / contradicted / fabricated）误软化成不确定。
    """
    s = str(value or "").strip().lower()
    if s in _VERDICT_MAP:
        return _VERDICT_MAP[s]
    if any(
        w in s
        for w in (
            "incorrect",
            "unsupported",
            "not supported",
            "wrong",
            "false",
            "contradict",
            "invalid",
            "fabricat",
            "absent",
            "not correct",
        )
    ):
        return "incorrect"
    if any(
        w in s
        for w in (
            "uncertain",
            "partial",
            "unclear",
            "mixed",
            "ambiguous",
            "weak",
            "insufficient",
            "unsure",
            "doubt",
        )
    ):
        return "uncertain"
    if any(w in s for w in ("correct", "support", "true", "accurate", "valid", "faithful")):
        return "correct"
    return ""

class TripleScore(BaseModel):
    """条目的两维离散判定：judgement（证据支持）+ clarity（措辞具体性）。

    Discrete labels are used instead of self-reported continuous scores, which do not discriminate between items.
    """

    verdict: str = Field(
        default="",
        description=(
            "'correct' = 事实正确且被证据完整支撑；"
            "'uncertain' = 部分正确、过度概括，或证据只是弱蕴含；"
            "'incorrect' = 关系错误、方向颠倒、凭空编造，或证据里根本没有"
        ),
    )
    clarity: str = Field(
        default="",
        description=(
            "'clear' = 指代明确的具体实体或关系；"
            "'so_so' = 可理解但宽泛的类别名；"
            "'vague' = 占位式表述，指不出具体是什么"
        ),
    )
    members: List[MemberSupport] = Field(
        default_factory=list,
        description="For a hyperedge: one entry per member, in the original order",
    )
    reason: str = Field(default="", description="One short sentence justifying the verdict")

    @field_validator("clarity", mode="before")
    @classmethod
    def _normalize_clarity(cls, v: object) -> str:
        return label_key("clarity", v)

    @field_validator("verdict")
    @classmethod
    def validate_verdict(cls, v: str) -> str:
        """把模型常见的同义/插值写法收敛到三分类；无法识别时留空。

        留空而不是默认 ``uncertain``：否则一次字段缺失会把全部条目送进修正队列。
        """
        return _normalize_verdict_label(v)

    @model_validator(mode="before")
    @classmethod
    def _alias_verdict(cls, data: object) -> object:
        return fold_verdict_alias(data)

class CorrectionOutput(BaseModel):
    action: str = Field(
        default="", description="Required: 'rewrite' to improve the item, or 'delete' to discard it"
    )
    judgement: str = Field(
        default="", description="'correct' | 'uncertain' | 'incorrect' after the rewrite"
    )
    clarity: str = Field(default="", description="'clear' | 'so_so' | 'vague' after the rewrite")
    evidence_sentence: str = Field(default="", description="Improved evidence sentence")
    relation: Optional[str] = Field(
        default=None, description="Improved relation phrase (binary only)"
    )
    description: Optional[str] = Field(
        default=None, description="Improved description (hyperedge only)"
    )
    name: Optional[str] = Field(default=None, description="Improved entity name (entity only)")
    entity_type: Optional[str] = Field(
        default=None, description="Improved entity type (entity only)"
    )
    entity_description: Optional[str] = Field(
        default=None, description="Improved entity description (entity only)"
    )
    reasoning: str = Field(default="", description="Reasoning for the chosen action")

class HyperedgeScore(BaseModel):
    """超边判定：``members`` 必须排在 ``verdict`` 之前。

    Field order follows autoregressive generation; members precede the verdict so each member is checked first.
    """

    members: List[MemberSupport] = Field(
        default_factory=list,
        description="One entry per member, in the original order; fill this BEFORE the verdict",
    )
    verdict: str = Field(
        default="",
        description=(
            "'correct' = 每个成员都被证据支持且描述成立；"
            "'uncertain' = 某个成员只是被弱指代，或描述只是概括；"
            "'incorrect' = 至少一个成员不在证据里，或描述不被证据支持"
        ),
    )
    clarity: str = Field(
        default="",
        description="'clear' | 'so_so' | 'vague' - how specific the description is",
    )
    reason: str = Field(default="", description="One short sentence, naming the unsupported member")

    @field_validator("verdict")
    @classmethod
    def validate_verdict(cls, v: str) -> str:
        return _normalize_verdict_label(v)

    @field_validator("clarity", mode="before")
    @classmethod
    def _normalize_clarity(cls, v: object) -> str:
        return label_key("clarity", v)

    @model_validator(mode="before")
    @classmethod
    def _alias_verdict(cls, data: object) -> object:
        return fold_verdict_alias(data)

_ENTITY_SYSTEM_PROMPT = (
    "You judge one entity extracted from a biomedical paper, on two independent three-level\n"
    "scales, and give a short reason.\n"
    "Do not judge whether the entity-type label is the most apt one; judge only whether the\n"
    "entity is real and whether the evidence supports the description.\n"
    "\n"
    "judgement:\n"
    "- 'correct': the evidence names it and states the role given in the description.\n"
    "- 'uncertain': named in the evidence, but the evidence says nothing about its role\n"
    "  (mentioned only in passing, or the description over-generalises).\n"
    "- 'incorrect': not in the evidence, contradicts it, or the name was invented.\n"
    "Be strict: 'uncertain' is the normal verdict when the entity is only mentioned.\n"
    "\n"
    "clarity - how specific the wording is (independent of truth):\n"
    "- 'clear': a specific named entity.\n"
    "- 'so_so': a category or collective noun that could be swapped for many others.\n"
    "- 'vague': a placeholder naming no particular thing.\n"
    "Give a one-sentence reason.\n"
)

_BINARY_SYSTEM_PROMPT = (
    "You judge one binary relation extracted from a biomedical paper, on two independent\n"
    "three-level scales, and give a short reason.\n"
    "\n"
    "judgement:\n"
    "- 'correct': the evidence states this relation between the two entities.\n"
    "- 'uncertain': both entities appear in the evidence, but the evidence does not state\n"
    "  the relation claimed (only implied, or over-generalised).\n"
    "- 'incorrect': absent from the evidence, contradicts it, or the action goes the other\n"
    "  way (the endpoints were swapped). Passive wording on its own is not an error.\n"
    "Be strict: 'uncertain' is the normal verdict when only co-occurrence is supported.\n"
    "\n"
    "clarity - how specific the relation wording is (independent of truth):\n"
    "- 'clear': a specific verb phrase.\n"
    "- 'so_so': a broad or hedged phrase.\n"
    "- 'vague': a phrase that states no real action.\n"
    "Give a one-sentence reason.\n"
)

_HYPEREDGE_SYSTEM_PROMPT = (
    "You verify a hyperedge extracted from one biomedical paper: several entities linked by\n"
    "one described mechanism.\n"
    "Work in two steps and report both.\n"
    'Step 1 - for EVERY member entity, in the original order, fill ``members`` with one entry of the form {"member": "<name>", "supported": true|false}.\n'
    "Copy the member name exactly as it appears in the hyperedge. A synonym, or an abbreviation\n"
    "spelled out in the evidence, counts as supported; a member that only appears elsewhere in\n"
    "the paper does NOT.\n"
    "Step 2 - give ONE verdict:\n"
    "- 'correct': every member is supported AND the description is carried by the evidence.\n"
    "- 'uncertain': one member is only loosely denoted, or the description is a generic summary\n"
    "  rather than a mechanism.\n"
    "- 'incorrect': at least one member is absent from the evidence, or the described mechanism\n"
    "  is not supported by it.\n"
    "Be strict: an unsupported member must not be waved through as 'correct'.\n"
    "Write ``members`` first and derive the verdict from it: if any member has supported=false,\n"
    "the verdict cannot be 'correct'.\n"
    "clarity - how specific the description is (independent of the verdict): 'clear' (a\n"
    "specific mechanism), 'so_so' (a generic summary), 'vague' (names no particular mechanism).\n"
    "Give a one-sentence reason naming the unsupported member or the missing mechanism."
)

@dataclass
class EvalResult:
    item: Any
    score: float
    tier: str
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    chunk_id: Optional[int] = None
    correction_failed: bool = False

class EvaluatorAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="EvaluatorAgent")
        self.graded_verdict = bool(config.get("graded_verdict", True))
        self.max_concurrent = max(1, int(config.get("max_concurrent", 4)))
        self.samples = max(1, int(config.get("samples", 2)))
        self._alias_map: Dict[str, List[str]] = {}
        self._stats = {
            "high": 0,
            "medium": 0,
            "low": 0,
            "corrected": 0,
            "deleted": 0,
            "failed": 0,
            "correction_failed": 0,
            "evaluation_failed": 0,
            "evaluation_unlabeled": 0,
            "evaluation_partial_samples": 0,
            "clarity_unlabeled": 0,
            "correction_evidence_low_overlap": 0,
        }

    async def _gather(self, func, items: List[Any]) -> List[Any]:
        """Run ``func`` over ``items`` concurrently, bounded by ``max_concurrent``."""
        if not items:
            return []
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def worker(item):
            async with semaphore:
                return await func(item)

        return await asyncio.gather(*(worker(item) for item in items))

    def _ensure_properties(self, item: Any) -> None:
        if hasattr(item, "properties"):
            if item.properties is None:
                item.properties = {}
            elif not isinstance(item.properties, dict):
                item.properties = {}

    def _aggregate(self, judgement: float, clarity: float) -> float:
        return compute_quality_score(judgement, clarity)

    def _get_tier(self, score: float, verdict: Optional[str] = None) -> str:
        """分级。有 verdict 时以 verdict 为准；没有标签时才用连续分兜底。

        The fallback uses the same 0.75/0.25 thresholds as the label path.
        """
        label = label_key("judgement", verdict)
        if label:
            return tier_from_judgement(level_score("judgement", label))
        return tier_from_judgement(score)

    def _aggregate_chunk_quality(self, io: IntermediateOutput) -> Dict[int, Dict[str, float]]:
        chunk_quality = {}

        entities = io.normalized_entities or io.entities
        for e in entities:
            for chunk_id in _chunk_ids_of(e):
                if chunk_id is not None and chunk_id >= 0:
                    if chunk_id not in chunk_quality:
                        chunk_quality[chunk_id] = {
                            "entity_scores": [],
                            "relation_scores": [],
                            "hyperedge_scores": [],
                            "entity_count": 0,
                            "relation_count": 0,
                            "hyperedge_count": 0,
                        }
                    chunk_quality[chunk_id]["entity_scores"].append(e.quality.aggregated())
                    chunk_quality[chunk_id]["entity_count"] += 1

        binary = io.aligned_binary or io.binary_relations
        for b in binary:
            for chunk_id in _chunk_ids_of(b):
                if chunk_id is not None and chunk_id >= 0:
                    if chunk_id not in chunk_quality:
                        chunk_quality[chunk_id] = {
                            "entity_scores": [],
                            "relation_scores": [],
                            "hyperedge_scores": [],
                            "entity_count": 0,
                            "relation_count": 0,
                            "hyperedge_count": 0,
                        }
                    chunk_quality[chunk_id]["relation_scores"].append(
                        self._aggregate(b.confidence, b.clarity)
                    )
                    chunk_quality[chunk_id]["relation_count"] += 1

        hyperedges = io.aligned_hyperedges or io.hyperedges
        for h in hyperedges:
            for chunk_id in _chunk_ids_of(h):
                if chunk_id is not None and chunk_id >= 0:
                    if chunk_id not in chunk_quality:
                        chunk_quality[chunk_id] = {
                            "entity_scores": [],
                            "relation_scores": [],
                            "hyperedge_scores": [],
                            "entity_count": 0,
                            "relation_count": 0,
                            "hyperedge_count": 0,
                        }
                    chunk_quality[chunk_id]["hyperedge_scores"].append(
                        self._aggregate(h.confidence, h.clarity)
                    )
                    chunk_quality[chunk_id]["hyperedge_count"] += 1

        for chunk_id, data in chunk_quality.items():
            data["entity_avg"] = sum(data["entity_scores"]) / max(1, len(data["entity_scores"]))
            data["relation_avg"] = sum(data["relation_scores"]) / max(
                1, len(data["relation_scores"])
            )
            data["hyperedge_avg"] = sum(data["hyperedge_scores"]) / max(
                1, len(data["hyperedge_scores"])
            )
            all_scores = data["entity_scores"] + data["relation_scores"] + data["hyperedge_scores"]
            data["overall"] = sum(all_scores) / max(1, len(all_scores))

        return chunk_quality

    def _analyze_issues(self, item: Any) -> Tuple[List[str], List[str]]:
        issues = []
        suggestions = []

        if isinstance(item, KGEntity):
            conf = item.quality.confidence
        else:
            conf = item.confidence

        if conf < 0.4:
            issues.append("low_confidence")
            suggestions.append("Verify with direct evidence from text.")

        if not item.evidence_sentence or len(item.evidence_sentence) < 10:
            issues.append("missing_evidence")
            suggestions.append("Quote exact sentence from source as evidence.")

        if isinstance(item, BinaryRelation) and item.relation.lower() in [
            "affects",
            "related",
            "associated",
            "involved",
            "influences",
            "modulates",
        ]:
            issues.append("vague_relation")
            suggestions.append("Replace vague relation words with specific ones.")

        if isinstance(item, (KGEntity, Hyperedge)) and (
            not item.description or len(item.description) < 10
        ):
            issues.append("missing_description")
            suggestions.append("Add a clear, concise description.")

        return issues, suggestions

    def _build_correction_prompt(self, result: EvalResult) -> str:
        item = result.item
        action_options = "Choose 'rewrite' to improve this item, or 'delete' if this item is completely wrong and should be removed from the KG."

        if isinstance(item, KGEntity):
            return "\n".join(
                [
                    "Correct or delete this biomedical entity based on the issues identified.",
                    "",
                    f"ENTITY: {item.name} ({item.entity_type})",
                    f"DESCRIPTION: {item.description}",
                    f"EVIDENCE: {item.evidence_sentence if item.evidence_sentence else 'Not provided'}",
                    f"SCORES: judgement={judgement_label(item.quality.confidence)}, clarity={clarity_label(item.quality.clarity)}",
                    f"ISSUES: {', '.join(result.issues)}",
                    f"SUGGESTIONS: {'; '.join(result.suggestions)}",
                    "",
                    f"{action_options}",
                    "",
                    "Output corrected JSON only:",
                    '{"action": "rewrite|delete", "name": "improved name", "entity_type": "improved type", "entity_description": "improved description", "judgement": "correct|uncertain|incorrect", "clarity": "clear|so_so|vague", "evidence_sentence": "improved quote", "reasoning": "why this action"}',
                ]
            )

        elif isinstance(item, BinaryRelation):
            return "\n".join(
                [
                    "Correct or delete this biomedical relationship based on the issues identified.",
                    "",
                    f"RELATIONSHIP: {item.head} --[{item.relation}]--> {item.tail}",
                    f"HEAD TYPE: {item.head_type}, TAIL TYPE: {item.tail_type}",
                    f"EVIDENCE: {item.evidence_sentence if item.evidence_sentence else 'Not provided'}",
                    f"SCORES: judgement={judgement_label(item.confidence)}, clarity={clarity_label(item.clarity)}",
                    f"ISSUES: {', '.join(result.issues)}",
                    f"SUGGESTIONS: {'; '.join(result.suggestions)}",
                    "",
                    f"{action_options}",
                    "",
                    "Output corrected JSON only:",
                    '{"action": "rewrite|delete", "relation": "improved relation word", "judgement": "correct|uncertain|incorrect", "clarity": "clear|so_so|vague", "evidence_sentence": "improved quote", "reasoning": "why this action"}',
                ]
            )

        else:
            entities_str = ", ".join(str(x) for x in item.entities)
            return "\n".join(
                [
                    "Correct or delete this biomedical hyperedge based on the issues identified.",
                    "",
                    f"HYPEREDGE: ({entities_str}) -> {item.description}",
                    f"EVIDENCE: {item.evidence_sentence if item.evidence_sentence else 'Not provided'}",
                    f"SCORES: judgement={judgement_label(item.confidence)}, clarity={clarity_label(item.clarity)}",
                    f"ISSUES: {', '.join(result.issues)}",
                    f"SUGGESTIONS: {'; '.join(result.suggestions)}",
                    "",
                    f"{action_options}",
                    "",
                    "Output corrected JSON only:",
                    '{"action": "rewrite|delete", "description": "improved description", "judgement": "correct|uncertain|incorrect", "clarity": "clear|so_so|vague", "evidence_sentence": "improved quote", "reasoning": "why this action"}',
                ]
            )

    async def _correct_item(
        self,
        result: EvalResult,
        item_type: str,
        source_text: str = "",
        chunk_texts: Dict[int, str] | None = None,
    ) -> Tuple[Optional[Any], str]:
        item = result.item
        prompt = self._build_correction_prompt(result)
        excerpt = self._correction_excerpt(item, chunk_texts or {}, source_text)
        if excerpt:
            prompt = (
                prompt
                + "\n\nSOURCE EXCERPT (copy evidence_sentence from here; use ... only to omit text):\n"
                + excerpt[:1500]
            )

        try:
            llm = self._build_llm(temperature=0.0)
            structured_llm = llm.with_structured_output(CorrectionOutput, include_raw=True)
            response = await self._call_llm(
                structured_llm,
                [
                    SystemMessage(
                        content=(
                            "You are a biomedical knowledge correction expert. Choose 'rewrite' "
                            "to improve the item or 'delete' to discard it."
                        )
                    ),
                    HumanMessage(content=prompt),
                ],
            )

            if response is None:
                return None, "failed"

            action = str(response.action or "").strip().lower()
            if action not in {"rewrite", "delete"}:
                return None, "failed"
            if action == "delete":
                return None, "deleted"

            new_evidence = str(response.evidence_sentence or "").strip()
            evidence_source = self._correction_source(item, chunk_texts or {}, source_text)
            overlap = evidence_overlap(new_evidence, evidence_source)
            if overlap >= 0.95 or _quote_in_source(new_evidence, evidence_source):
                evidence_state = "verbatim"
            elif overlap >= 0.6:
                evidence_state = "paraphrase"
            else:
                evidence_state = "low"
                if new_evidence:
                    self._stats["correction_evidence_low_overlap"] += 1

            if item_type == "entity":
                return KGEntity(
                    entity_id=item.entity_id,
                    name=response.name or item.name,
                    entity_type=response.entity_type or item.entity_type,
                    description=response.entity_description or item.description,
                    normalized_id="N/A",
                    normalized_name="",
                    quality=QualityScore(
                        confidence=_label_score("judgement", response.judgement, item.quality.confidence),
                        clarity=_label_score("clarity", response.clarity, item.quality.clarity),
                        source="corrected",
                        has_confidence=True,
                        has_clarity=True,
                    ),
                    evidence_sentence=response.evidence_sentence or item.evidence_sentence,
                    source_files=[dict(x) for x in item.source_files],
                    original_names=item.original_names,
                    properties={
                        **_strip_eval_keys(item.properties),
                        "correction_applied": True,
                        "correction_reasoning": response.reasoning,
                        "evidence_check": evidence_state,
                        "evidence_overlap": overlap,
                        "original_quality": item.quality.to_dict(),
                    },
                    corrected=True,
                    correction_attempts=item.correction_attempts + 1,
                ), "rewrite"

            elif item_type == "binary":
                return BinaryRelation(
                    id=item.id,
                    head=item.head,
                    relation=response.relation or item.relation,
                    tail=item.tail,
                    confidence=_label_score("judgement", response.judgement, item.confidence),
                    clarity=_label_score("clarity", response.clarity, item.clarity),
                    source="corrected",
                    evidence_sentence=response.evidence_sentence or item.evidence_sentence,
                    head_type=item.head_type,
                    tail_type=item.tail_type,
                    has_confidence=True,
                    has_clarity=True,
                    properties={
                        **_strip_eval_keys(item.properties),
                        "correction_applied": True,
                        "correction_reasoning": response.reasoning,
                        "evidence_check": evidence_state,
                        "evidence_overlap": overlap,
                        "original_quality": {
                            "confidence": item.confidence,
                            "clarity": item.clarity,
                        },
                    },
                    source_files=[dict(x) for x in item.source_files],
                    corrected=True,
                    correction_attempts=item.correction_attempts + 1,
                ), "rewrite"

            else:
                return Hyperedge(
                    id=item.id,
                    entities=item.entities,
                    entity_types=item.entity_types,
                    description=response.description or item.description,
                    confidence=_label_score("judgement", response.judgement, item.confidence),
                    clarity=_label_score("clarity", response.clarity, item.clarity),
                    source="corrected",
                    evidence_sentence=response.evidence_sentence or item.evidence_sentence,
                    has_confidence=True,
                    has_clarity=True,
                    properties={
                        **_strip_eval_keys(item.properties),
                        "correction_applied": True,
                        "correction_reasoning": response.reasoning,
                        "evidence_check": evidence_state,
                        "evidence_overlap": overlap,
                        "original_quality": {
                            "confidence": item.confidence,
                            "clarity": item.clarity,
                        },
                    },
                    source_files=[dict(x) for x in item.source_files],
                    corrected=True,
                    correction_attempts=item.correction_attempts + 1,
                ), "rewrite"

        except Exception as e:
            logger.warning(f"[{self.name}] Correction failed for {item_type}: {e}")
            return None, "failed"

    async def _llm_triple_score(self, prompt: str, kind: str = "generic") -> Optional["TripleScore"]:
        """返回完整判定（verdict + clarity + 理由）；调用或解析失败返回 ``None``。

        Return None on failure; a zero-valued object would be indistinguishable from a real score.

        ``kind="hyperedge"`` uses the member-by-member checking prompt.
        """
        system_prompt = {
            "hyperedge": _HYPEREDGE_SYSTEM_PROMPT,
            "binary": _BINARY_SYSTEM_PROMPT,
        }.get(kind, _ENTITY_SYSTEM_PROMPT)
        schema = HyperedgeScore if kind == "hyperedge" else TripleScore
        try:
            llm = self._build_llm(temperature=0.0)
            structured_llm = llm.with_structured_output(schema, include_raw=True)
            response = await self._call_llm(
                structured_llm,
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt),
                ],
            )
            return response
        except Exception as e:
            logger.warning(f"[{self.name}] LLM triple scoring failed: {e}")
            return None

    async def _evaluate_one(self, item: Any) -> EvalResult:
        self._ensure_properties(item)

        if isinstance(item, KGEntity):
            conf = item.quality.confidence
            clarity = item.quality.clarity
            has_complete = item.quality.has_confidence and item.quality.has_clarity
        else:
            conf = item.confidence
            clarity = item.clarity
            has_complete = hasattr(item, "is_complete") and item.is_complete()

        if (
            not has_complete
            or self.graded_verdict
            or conf < 0.3
            or clarity < 0.3
        ):
            evidence = annotate_aliases(
                item.evidence_sentence or "", getattr(self, "_alias_map", {})
            )
            if isinstance(item, KGEntity):
                prompt = (
                    f"Rate the following biomedical entity on judgement (is it supported by the evidence) and clarity (how specific the wording is).\n"
                    f"Entity: {item.name}\nDescription: {item.description}\nEvidence: {evidence if evidence else 'Not provided'}\n"
                    'Return JSON with keys "verdict" (correct|uncertain|incorrect), '
                    '"clarity" (clear|so_so|vague) and "reason".'
                )
            elif isinstance(item, BinaryRelation):
                prompt = (
                    f"Rate the following biomedical relationship on judgement (is it supported by the evidence) and clarity (how specific the relation wording is).\n"
                    f"Relationship: {item.head} -> {item.relation} -> {item.tail}\n"
                    f"Evidence: {evidence if evidence else 'Not provided'}\n"
                    'Return JSON with keys "verdict" (correct|uncertain|incorrect), '
                    '"clarity" (clear|so_so|vague) and "reason".'
                )
            else:
                entities_str = ", ".join(str(x) for x in item.entities)
                prompt = (
                    f"Rate the following biomedical hyperedge on judgement (is every member supported by the evidence) and clarity (how specific the description is).\n"
                    f"Entities: {entities_str}\nDescription: {item.description}\nEvidence: {evidence if evidence else 'Not provided'}\n"
                    "Check every member against the evidence first, then return JSON with keys "
                    '"members" (one {"member": "<name>", "supported": true|false} per entity, '
                    'in the original order), "verdict" (correct|uncertain|incorrect), '
                )

            kind = (
                "entity"
                if isinstance(item, KGEntity)
                else ("binary" if isinstance(item, BinaryRelation) else "hyperedge")
            )
            raw = await asyncio.gather(
                *(self._llm_triple_score(prompt, kind=kind) for _ in range(self.samples))
            )
            scored_list = [s for s in raw if s is not None]
            if scored_list and len(scored_list) < self.samples:
                item.properties["rating_partial"] = True
                self._stats["evaluation_partial_samples"] += 1
            j_avg = labeled_mean(scored_list, "verdict", "judgement")
            c_avg = labeled_mean(scored_list, "clarity", "clarity")
            if j_avg is not None or c_avg is not None:
                if isinstance(item, KGEntity):
                    if j_avg is not None:
                        item.quality.confidence = j_avg
                        item.quality.has_confidence = True
                    if c_avg is not None:
                        item.quality.clarity = c_avg
                        item.quality.has_clarity = True
                    conf, clarity = item.quality.confidence, item.quality.clarity
                else:
                    if j_avg is not None:
                        item.confidence = j_avg
                        item.has_confidence = True
                    if c_avg is not None:
                        item.clarity = c_avg
                        item.has_clarity = True
                    conf, clarity = item.confidence, item.clarity
                item.properties["score_source"] = "evaluator"
                if j_avg is not None:
                    item.properties["verdict"] = judgement_label(j_avg)
                else:
                    item.properties["verdict_missing"] = True
                    self._stats["evaluation_unlabeled"] += 1
                if c_avg is not None:
                    item.properties["clarity_level"] = clarity_label(c_avg)
                else:
                    item.properties["clarity_missing"] = True
                    self._stats["clarity_unlabeled"] += 1
                item.properties["rating_samples"] = [
                    {
                        "judgement": str(getattr(s, "verdict", "") or ""),
                        "clarity": str(getattr(s, "clarity", "") or ""),
                    }
                    for s in scored_list
                ]
                item.properties["verdict_reason"] = str(
                    getattr(scored_list[0], "reason", "") or ""
                )[:200]
                _members = getattr(scored_list[0], "members", None) or []
                if kind == "hyperedge" and len(_members) != len(item.entities):
                    item.properties["member_check_incomplete"] = True
                if _members:
                    item.properties["member_support"] = [
                        {"member": str(getattr(m, "member", "") or ""), "supported": bool(getattr(m, "supported", False))}
                        for m in _members
                    ]
            else:
                item.properties["evaluation_failed"] = True
                self._stats["evaluation_failed"] += 1

        score = self._aggregate(conf, clarity)
        _verdict = (item.properties or {}).get("verdict") if self.graded_verdict else None
        if self.graded_verdict and _verdict:
            tier = tier_from_judgement(level_score("judgement", _verdict))
        else:
            tier = self._get_tier(score, None)

        issues, suggestions = self._analyze_issues(item) if tier in ("medium", "low") else ([], [])
        _v = (item.properties or {}).get("verdict") if self.graded_verdict else None
        if _v in ("uncertain", "incorrect") and tier in ("medium", "low"):
            issues.insert(0, f"verdict_{_v}")
            _reason = str((item.properties or {}).get("verdict_reason") or "").strip()
            if _reason:
                suggestions.insert(0, _reason)

        chunk_id = None
        _ids = _chunk_ids_of(item)
        if _ids:
            chunk_id = _ids[0]

        return EvalResult(
            item=item,
            score=score,
            tier=tier,
            issues=issues,
            suggestions=suggestions,
            chunk_id=chunk_id,
        )

    def _chunk_texts(self, io: IntermediateOutput) -> Dict[int, str]:
        """按原始块号聚合可引用文本（摘要/标注/原文）。"""
        from .provenance import text_source_chunk_id

        buckets: Dict[int, List[str]] = {}
        for src in (
            list(io.summaries or [])
            + list(io.annotated_segments or [])
            + list(io.relevant_segments or [])
            + list(io.segments or [])
        ):
            text = str((src or {}).get("text") or (src or {}).get("summary") or "").strip()
            chunk_id = text_source_chunk_id(src) if isinstance(src, dict) else -1
            if text and chunk_id >= 0:
                buckets.setdefault(int(chunk_id), []).append(text)
        return {k: "\n".join(v) for k, v in buckets.items()}

    def _correction_source(
        self, item: Any, chunk_texts: Dict[int, str], fallback: str = ""
    ) -> str:
        parts = []
        for chunk_id in _chunk_ids_of(item):
            text = chunk_texts.get(int(chunk_id))
            if text:
                parts.append(text)
        return "\n".join(parts).strip() or fallback

    def _correction_excerpt(
        self, item: Any, chunk_texts: Dict[int, str], fallback: str = ""
    ) -> str:
        return self._correction_source(item, chunk_texts, fallback)
    def _source_text(self, io: IntermediateOutput) -> str:
        """把本篇所有可引用文本拼成一份，用于校验修正环节的新引文。"""
        parts: List[str] = []
        for src in (
            list(io.summaries or [])
            + list(io.annotated_segments or [])
            + list(io.relevant_segments or [])
            + list(io.segments or [])
        ):
            text = str((src or {}).get("text") or (src or {}).get("summary") or "").strip()
            if text:
                parts.append(text)
        return "\n".join(parts)

    def _tally(self, io: IntermediateOutput) -> Dict[str, Any]:
        """Count tier distribution over retained units; removed units are excluded."""
        out: Dict[str, Any] = {"entity": {}, "binary": {}, "hyperedge": {}}
        totals = {"high": 0, "medium": 0, "low": 0, "unlabeled": 0}
        for kind, items in (
            ("entity", io.entities),
            ("binary", io.all_binary),
            ("hyperedge", io.all_hyperedges),
        ):
            counts = {"high": 0, "medium": 0, "low": 0, "unlabeled": 0}
            for item in items:
                verdict = label_key("judgement", (getattr(item, "properties", {}) or {}).get("verdict"))
                tier = tier_from_judgement(level_score("judgement", verdict)) if verdict else "unlabeled"
                counts[tier] += 1
                totals[tier] += 1
            counts["rows"] = len(items)
            out[kind] = counts
        out.update(totals)
        out["rows"] = totals["high"] + totals["medium"] + totals["low"] + totals["unlabeled"]
        return out

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()
        binary = io.aligned_binary or io.binary_relations
        hyperedges = io.aligned_hyperedges or io.hyperedges
        entities = io.normalized_entities or io.entities

        enable_correction = io.metadata.get("enable_correction", False)
        source_text = self._source_text(io)
        chunk_texts = self._chunk_texts(io)

        if not enable_correction:
            for item in list(entities) + list(binary) + list(hyperedges):
                self._ensure_properties(item)
                item.properties = _strip_eval_keys(item.properties)

        self._alias_map = {}
        for e in entities:
            canonical = getattr(e, "name", "") or ""
            variants = {getattr(e, "normalized_name", "") or ""}
            variants.update(getattr(e, "original_names", None) or [])
            variants.discard("")
            variants.discard(canonical)
            if canonical and variants:
                self._alias_map[canonical] = sorted(variants)

        self._stats = {
            "high": 0,
            "medium": 0,
            "low": 0,
            "corrected": 0,
            "deleted": 0,
            "failed": 0,
            "correction_failed": 0,
            "evaluation_failed": 0,
            "evaluation_unlabeled": 0,
            "evaluation_partial_samples": 0,
            "clarity_unlabeled": 0,
            "correction_evidence_low_overlap": 0,
        }

        entity_results = await self._gather(self._evaluate_one, entities)
        for r in entity_results:
            self._stats[r.tier] += 1

        binary_results = await self._gather(self._evaluate_one, binary)
        for r in binary_results:
            self._stats[r.tier] += 1

        hyper_results = await self._gather(self._evaluate_one, hyperedges)
        for r in hyper_results:
            self._stats[r.tier] += 1

        if enable_correction:
            def _needs_correction(result: EvalResult) -> bool:
                if result.tier == "medium":
                    return True
                return (
                    self.graded_verdict
                    and result.tier == "low"
                    and not isinstance(result.item, KGEntity)
                )

            to_correct = [
                r for r in entity_results + binary_results + hyper_results if _needs_correction(r)
            ]
            n_medium = sum(1 for r in to_correct if r.tier == "medium")
            n_low = len(to_correct) - n_medium

            if to_correct:
                logger.info(
                    f"[{self.name}] Correction enabled: correcting {len(to_correct)} items "
                    f"(medium={n_medium}, incorrect={n_low})"
                )

                def _item_type(result: EvalResult) -> str:
                    if isinstance(result.item, KGEntity):
                        return "entity"
                    if isinstance(result.item, BinaryRelation):
                        return "binary"
                    return "hyperedge"

                corrections = await self._gather(
                    lambda r: self._correct_item(r, _item_type(r), source_text, chunk_texts),
                    to_correct,
                )

                corrected_map = {}
                for r, (corrected, action) in zip(to_correct, corrections):
                    if corrected is not None:
                        self._stats["corrected"] += 1
                        corrected_map[id(r.item)] = corrected
                    elif action == "deleted":
                        self._stats["deleted"] += 1
                        corrected_map[id(r.item)] = None
                    else:
                        self._stats["failed"] += 1
                        self._stats["correction_failed"] += 1
                        r.item.properties["correction_failed"] = True
                        r.item.properties["correction_failed_reason"] = action
                        corrected_map[id(r.item)] = r.item
                        r.correction_failed = True

                final_entities = []
                for r in entity_results:
                    item = r.item
                    item_id = id(item)
                    if item_id in corrected_map:
                        corrected = corrected_map[item_id]
                        if corrected is not None:
                            final_entities.append(corrected)
                    else:
                        final_entities.append(item)

                final_binary = []
                for r in binary_results:
                    item = r.item
                    item_id = id(item)
                    if item_id in corrected_map:
                        corrected = corrected_map[item_id]
                        if corrected is not None:
                            final_binary.append(corrected)
                    else:
                        final_binary.append(item)

                final_hyper = []
                for r in hyper_results:
                    item = r.item
                    item_id = id(item)
                    if item_id in corrected_map:
                        corrected = corrected_map[item_id]
                        if corrected is not None:
                            final_hyper.append(corrected)
                    else:
                        final_hyper.append(item)

                io.entities = final_entities
                io.normalized_entities = final_entities
                io.final_binary = final_binary
                io.aligned_binary = final_binary
                io.binary_relations = final_binary
                io.final_hyperedges = final_hyper
                io.aligned_hyperedges = final_hyper
                io.hyperedges = final_hyper

            else:
                logger.info(f"[{self.name}] Correction enabled: no medium items to correct")

        else:
            logger.info(f"[{self.name}] Correction disabled: keeping medium items unchanged")

        io.chunk_quality = self._aggregate_chunk_quality(io)
        final_stats = self._tally(io)
        final_stats["actions"] = {
            k: self._stats[k]
            for k in (
                "corrected",
                "deleted",
                "failed",
                "correction_failed",
                "correction_evidence_low_overlap",
            )
        }
        io.metadata["evaluation_stats"] = final_stats
        _cum_keys = (
            "corrected",
            "deleted",
            "failed",
            "correction_failed",
            "evaluation_failed",
            "evaluation_unlabeled",
        )
        _prev_cum = io.metadata.get("evaluation_stats_cumulative") or {}
        io.metadata["evaluation_stats_cumulative"] = {
            k: int(_prev_cum.get(k, 0)) + int(self._stats.get(k, 0)) for k in _cum_keys
        }
        io.metadata["final_entity_count"] = len(io.entities)
        io.metadata["final_binary_count"] = len(io.all_binary)
        io.metadata["final_hyper_count"] = len(io.all_hyperedges)

        elapsed = time.time() - t_start
        logger.info(
            f"[{self.name}] correction_enabled={enable_correction}, HIGH={self._stats['high']}, MEDIUM={self._stats['medium']}, "
            f"LOW={self._stats['low']}, corrected={self._stats['corrected']}, deleted={self._stats['deleted']}, "
            f"failed={self._stats['failed']}, correction_failed={self._stats['correction_failed']}, "
            f"evaluation_failed={self._stats['evaluation_failed']}, "
            f"evaluation_unlabeled={self._stats['evaluation_unlabeled']}, "
            f"clarity_unlabeled={self._stats['clarity_unlabeled']}, "
            f"evidence_low_overlap={self._stats['correction_evidence_low_overlap']}, "
            f"corrected_cum={io.metadata['evaluation_stats_cumulative']['corrected']}"
        )
        self._log_step(
            io,
            f"kept {len(io.all_binary) + len(io.all_hyperedges)}, corrected {self._stats['corrected']}, deleted {self._stats['deleted']}, correction_failed={self._stats['correction_failed']}",
            elapsed,
        )
        return io
