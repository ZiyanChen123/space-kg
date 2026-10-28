# pyright: reportAttributeAccessIssue=false
import asyncio
import time
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, field_validator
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

logger = logging.getLogger(__name__)


class TripleScore(BaseModel):
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Factual confidence")
    clarity: float = Field(default=0.0, ge=0.0, le=1.0, description="Clarity of the relationship")
    relevance: float = Field(default=0.0, ge=0.0, le=1.0, description="Relevance to space biology")


class CorrectionOutput(BaseModel):
    action: str = Field(
        default="rewrite", description="'rewrite' to improve the item, or 'delete' to discard it"
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    clarity: float = Field(default=0.0, ge=0.0, le=1.0)
    relevance: float = Field(default=0.0, ge=0.0, le=1.0)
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

    @field_validator("action")
    @classmethod
    def validate_action(cls, v: str) -> str:
        v = (v or "").lower().strip()
        if v not in ["rewrite", "delete"]:
            return "rewrite"
        return v

    @field_validator("entity_type")
    @classmethod
    def validate_entity_type(cls, v: Optional[str]) -> Optional[str]:
        """把修正后的实体类型收敛到合法类型键（未知 → 兜底类别 ``Other``）。

        **这是"越界实体类型"泄漏进 KG 的那个口子**：本字段原先没有校验，LLM 在修正
        MEDIUM 项时直接吐回 ``TIME_POINT`` / ``MeasurementMethod`` / ``organic_substrate``
        这类体系外的词，被 ``_correct_item`` 原样写进 `entity_type`。留空（``None``）
        表示"没改类型"，由调用方保留原值。
        """
        v = (v or "").strip()
        if not v:
            return None
        return canonical_entity_type(v)


@dataclass
class EvalResult:
    item: Any
    score: float
    tier: str
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    chunk_id: Optional[int] = None
    correction_failed: bool = False  # 新增：标记修正是否失败


class EvaluatorAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="EvaluatorAgent")
        self.high_threshold = config.get("high_threshold", 0.6)
        self.medium_threshold = config.get("medium_threshold", 0.35)
        self.max_correction_attempts = config.get("max_correction_attempts", 2)
        self.enable_deletion = config.get("enable_deletion", True)
        # Every item that scores below 0.3 (or is incomplete) costs one LLM call.
        # These were awaited one at a time, so a paper with 500 such items took 500
        # sequential round-trips. 4 matches the documented LM Studio concurrency.
        self.max_concurrent = max(1, int(config.get("max_concurrent", 4)))
        self._stats = {
            "high": 0,
            "medium": 0,
            "low": 0,
            "corrected": 0,
            "deleted": 0,
            "failed": 0,
            "correction_failed": 0,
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

    def _aggregate(self, c: float, cl: float, r: float) -> float:
        return compute_quality_score(c, cl, r)

    def _get_tier(self, score: float) -> str:
        if score >= self.high_threshold:
            return "high"
        if score >= self.medium_threshold:
            return "medium"
        return "low"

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
                        (b.confidence + b.clarity + b.relevance) / 3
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
                        (h.confidence + h.clarity + h.relevance) / 3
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
                    f"SCORES: confidence={item.quality.confidence:.2f}, clarity={item.quality.clarity:.2f}, relevance={item.quality.relevance:.2f}",
                    f"ISSUES: {', '.join(result.issues)}",
                    f"SUGGESTIONS: {'; '.join(result.suggestions)}",
                    "",
                    f"{action_options}",
                    "",
                    "Output corrected JSON only:",
                    '{"action": "rewrite|delete", "name": "improved name", "entity_type": "improved type", "entity_description": "improved description", "confidence": 0.0-1.0, "clarity": 0.0-1.0, "relevance": 0.0-1.0, "evidence_sentence": "improved quote", "reasoning": "why this action"}',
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
                    f"SCORES: confidence={item.confidence:.2f}, clarity={item.clarity:.2f}, relevance={item.relevance:.2f}",
                    f"ISSUES: {', '.join(result.issues)}",
                    f"SUGGESTIONS: {'; '.join(result.suggestions)}",
                    "",
                    f"{action_options}",
                    "",
                    "Output corrected JSON only:",
                    '{"action": "rewrite|delete", "relation": "improved relation word", "confidence": 0.0-1.0, "clarity": 0.0-1.0, "relevance": 0.0-1.0, "evidence_sentence": "improved quote", "reasoning": "why this action"}',
                ]
            )

        else:
            entities_str = ", ".join(item.entities[:5])
            if len(item.entities) > 5:
                entities_str += f" ... (+{len(item.entities) - 5} more)"
            return "\n".join(
                [
                    "Correct or delete this biomedical hyperedge based on the issues identified.",
                    "",
                    f"HYPEREDGE: ({entities_str}) -> {item.description}",
                    f"EVIDENCE: {item.evidence_sentence if item.evidence_sentence else 'Not provided'}",
                    f"SCORES: confidence={item.confidence:.2f}, clarity={item.clarity:.2f}, relevance={item.relevance:.2f}",
                    f"ISSUES: {', '.join(result.issues)}",
                    f"SUGGESTIONS: {'; '.join(result.suggestions)}",
                    "",
                    f"{action_options}",
                    "",
                    "Output corrected JSON only:",
                    '{"action": "rewrite|delete", "description": "improved description", "confidence": 0.0-1.0, "clarity": 0.0-1.0, "relevance": 0.0-1.0, "evidence_sentence": "improved quote", "reasoning": "why this action"}',
                ]
            )

    async def _correct_item(self, result: EvalResult, item_type: str) -> Tuple[Optional[Any], str]:
        item = result.item
        prompt = self._build_correction_prompt(result)

        try:
            llm = self._build_llm(temperature=0.0)
            structured_llm = llm.with_structured_output(CorrectionOutput, include_raw=True)
            response = await self._call_llm(
                structured_llm,
                [
                    SystemMessage(
                        content="You are a biomedical knowledge correction expert. Choose 'rewrite' to improve the item or 'delete' to discard it."
                    ),
                    HumanMessage(content=prompt),
                ],
            )

            if response is None:
                return None, "failed"

            if response.action == "delete":
                return None, "deleted"

            if item_type == "entity":
                return KGEntity(
                    entity_id=item.entity_id,
                    name=response.name or item.name,
                    entity_type=response.entity_type or item.entity_type,
                    description=response.entity_description or item.description,
                    normalized_id="N/A",
                    normalized_name="",
                    quality=QualityScore(
                        confidence=response.confidence or item.quality.confidence,
                        clarity=response.clarity or item.quality.clarity,
                        relevance=response.relevance or item.quality.relevance,
                        source="corrected",
                        has_confidence=True,
                        has_clarity=True,
                        has_relevance=True,
                    ),
                    evidence_sentence=response.evidence_sentence or item.evidence_sentence,
                    source_files=[dict(x) for x in item.source_files],
                    original_names=item.original_names,
                    properties={
                        **item.properties,
                        "correction_applied": True,
                        "correction_reasoning": response.reasoning,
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
                    confidence=response.confidence or item.confidence,
                    clarity=response.clarity or item.clarity,
                    relevance=response.relevance or item.relevance,
                    source="corrected",
                    evidence_sentence=response.evidence_sentence or item.evidence_sentence,
                    head_type=item.head_type,
                    tail_type=item.tail_type,
                    has_confidence=True,
                    has_clarity=True,
                    has_relevance=True,
                    properties={
                        **item.properties,
                        "correction_applied": True,
                        "correction_reasoning": response.reasoning,
                        "original_quality": {
                            "confidence": item.confidence,
                            "clarity": item.clarity,
                            "relevance": item.relevance,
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
                    confidence=response.confidence or item.confidence,
                    clarity=response.clarity or item.clarity,
                    relevance=response.relevance or item.relevance,
                    source="corrected",
                    evidence_sentence=response.evidence_sentence or item.evidence_sentence,
                    has_confidence=True,
                    has_clarity=True,
                    has_relevance=True,
                    properties={
                        **item.properties,
                        "correction_applied": True,
                        "correction_reasoning": response.reasoning,
                        "original_quality": {
                            "confidence": item.confidence,
                            "clarity": item.clarity,
                            "relevance": item.relevance,
                        },
                    },
                    source_files=[dict(x) for x in item.source_files],
                    corrected=True,
                    correction_attempts=item.correction_attempts + 1,
                ), "rewrite"

        except Exception as e:
            logger.warning(f"[{self.name}] Correction failed for {item_type}: {e}")
            return None, "failed"

    async def _llm_triple_score(self, prompt: str) -> Optional[Tuple[float, float, float]]:
        """返回 (confidence, clarity, relevance)；调用或解析失败返回 ``None``。

        失败时**不要**返回 ``(0.0, 0.0, 0.0)``：那会把 0 当成真实评分写进条目、
        同时把 has_* 标成 True，"评过但是 0 分"和"根本没评上"就再也分不开了。
        """
        try:
            llm = self._build_llm(temperature=0.0)
            structured_llm = llm.with_structured_output(TripleScore, include_raw=True)
            response = await self._call_llm(
                structured_llm,
                [
                    SystemMessage(
                        content="You are a quality scoring expert. Return confidence, clarity, and relevance scores between 0.0 and 1.0."
                    ),
                    HumanMessage(content=prompt),
                ],
            )
            return response.confidence, response.clarity, response.relevance
        except Exception as e:
            logger.warning(f"[{self.name}] LLM triple scoring failed: {e}")
            return None

    async def _evaluate_one(self, item: Any) -> EvalResult:
        self._ensure_properties(item)

        if isinstance(item, KGEntity):
            conf = item.quality.confidence
            clarity = item.quality.clarity
            relevance = item.quality.relevance
            has_complete = (
                item.quality.has_confidence
                and item.quality.has_clarity
                and item.quality.has_relevance
            )
        else:
            conf = item.confidence
            clarity = item.clarity
            relevance = item.relevance
            has_complete = hasattr(item, "is_complete") and item.is_complete()

        if not has_complete or conf < 0.3 or clarity < 0.3 or relevance < 0.3:
            if isinstance(item, KGEntity):
                prompt = (
                    f"Rate the following biomedical entity on confidence (factual correctness), clarity (how clear the entity is), and relevance to space biology.\n"
                    f"Entity: {item.name} ({item.entity_type})\nDescription: {item.description}\nEvidence: {item.evidence_sentence if item.evidence_sentence else 'Not provided'}\n"
                    "Return three scores between 0 and 1."
                )
            elif isinstance(item, BinaryRelation):
                prompt = (
                    f"Rate the following biomedical relationship on confidence (factual correctness), clarity (how clear the relation is), and relevance to space biology.\n"
                    f"Relationship: {item.head} -> {item.relation} -> {item.tail}\n"
                    f"Evidence: {item.evidence_sentence if item.evidence_sentence else 'Not provided'}\n"
                    "Return three scores between 0 and 1."
                )
            else:
                entities_str = ", ".join(item.entities[:10])
                prompt = (
                    f"Rate the following biomedical hyperedge on confidence (factual correctness), clarity (how clear the description is), and relevance to space biology.\n"
                    f"Entities: {entities_str}\nDescription: {item.description}\nEvidence: {item.evidence_sentence if item.evidence_sentence else 'Not provided'}\n"
                    "Return three scores between 0 and 1."
                )

            scored = await self._llm_triple_score(prompt)
            # 只有真拿到分数才写回。调用失败时保持原值，下一轮还能重评。
            if scored is not None:
                new_conf, new_clar, new_rel = scored
                if isinstance(item, KGEntity):
                    item.quality.confidence = new_conf
                    item.quality.clarity = new_clar
                    item.quality.relevance = new_rel
                    item.quality.has_confidence = True
                    item.quality.has_clarity = True
                    item.quality.has_relevance = True
                else:
                    item.confidence = new_conf
                    item.clarity = new_clar
                    item.relevance = new_rel
                    item.has_confidence = True
                    item.has_clarity = True
                    item.has_relevance = True
                conf, clarity, relevance = new_conf, new_clar, new_rel
                item.properties["score_source"] = "evaluator"

        score = self._aggregate(conf, clarity, relevance)
        tier = self._get_tier(score)

        issues, suggestions = self._analyze_issues(item) if tier == "medium" else ([], [])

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

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        t_start = time.time()
        binary = io.aligned_binary or io.binary_relations
        hyperedges = io.aligned_hyperedges or io.hyperedges
        entities = io.normalized_entities or io.entities

        enable_correction = io.metadata.get("enable_correction", False)

        self._stats = {
            "high": 0,
            "medium": 0,
            "low": 0,
            "corrected": 0,
            "deleted": 0,
            "failed": 0,
            "correction_failed": 0,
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
            all_medium = [
                r for r in entity_results + binary_results + hyper_results if r.tier == "medium"
            ]

            if all_medium:
                logger.info(
                    f"[{self.name}] Correction enabled: correcting {len(all_medium)} medium items"
                )

                def _item_type(result: EvalResult) -> str:
                    if isinstance(result.item, KGEntity):
                        return "entity"
                    if isinstance(result.item, BinaryRelation):
                        return "binary"
                    return "hyperedge"

                corrections = await self._gather(
                    lambda r: self._correct_item(r, _item_type(r)), all_medium
                )

                corrected_map = {}
                for r, (corrected, action) in zip(all_medium, corrections):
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
                        r.item.properties["correction_failed_reason"] = (
                            "LLM correction returned None or failed"
                        )
                        corrected_map[id(r.item)] = r.item  # 保留原 item，但标记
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
            logger.info(
                f"[{self.name}] Correction disabled: keeping all items with penalty for medium"
            )
            for r in entity_results + binary_results + hyper_results:
                if r.tier == "medium":
                    if isinstance(r.item, KGEntity):
                        r.item.quality.confidence = max(r.item.quality.confidence * 0.8, 0.0)
                        r.item.properties["direct_mode_penalty"] = True
                    elif hasattr(r.item, "confidence"):
                        r.item.confidence = max(r.item.confidence * 0.8, 0.0)
                        r.item.properties["direct_mode_penalty"] = True

        io.chunk_quality = self._aggregate_chunk_quality(io)
        io.metadata["evaluation_stats"] = self._stats
        io.metadata["final_entity_count"] = len(io.entities)
        io.metadata["final_binary_count"] = len(io.final_binary)
        io.metadata["final_hyper_count"] = len(io.final_hyperedges)

        elapsed = time.time() - t_start
        logger.info(
            f"[{self.name}] correction_enabled={enable_correction}, HIGH={self._stats['high']}, MEDIUM={self._stats['medium']}, "
            f"LOW={self._stats['low']}, corrected={self._stats['corrected']}, deleted={self._stats['deleted']}, failed={self._stats['failed']}, correction_failed={self._stats['correction_failed']}"
        )
        self._log_step(
            io,
            f"kept {len(io.final_binary) + len(io.final_hyperedges)}, corrected {self._stats['corrected']}, deleted {self._stats['deleted']}, correction_failed={self._stats['correction_failed']}",
            elapsed,
        )
        return io
