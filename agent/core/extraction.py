import asyncio
import time
import logging
import hashlib
from typing import Dict, List, Any, Optional, Tuple

from pydantic import BaseModel, Field, ConfigDict, field_validator, ValidationError
from langchain_core.messages import SystemMessage, HumanMessage

from ..base_agent import BaseAgent
from ..data_types import (
    IntermediateOutput,
    KGEntity,
    QualityScore,
    merge_into,
    source_chunk_ids as _chunk_ids_of,
)
from ..llm_factory import LLMFactory
from ..config import PipelineConfig, get_config

logger = logging.getLogger(__name__)


def _get_allowed_entity_types() -> Dict[str, str]:
    return get_config().entity_definitions


_TYPE_KEYS = _get_allowed_entity_types()
_TYPE_BY_UPPER = {k.upper(): k for k in _TYPE_KEYS}
if "OTHER" not in _TYPE_BY_UPPER:
    _TYPE_BY_UPPER["OTHER"] = "Other"
_ALLOWED_TYPES = set(_TYPE_BY_UPPER.keys())


class EntityModel(BaseModel):
    name: str = Field(default="", max_length=100)
    type: str = Field(default="Other", max_length=30)
    description: str = Field(default="")
    properties: Optional[Dict[str, Any]] = Field(default_factory=dict)
    evidence_sentence: str = Field(default="", max_length=500)
    confidence: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    clarity: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    relevance: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)

    model_config = ConfigDict(extra="forbid")

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        v = (v or "").upper().strip()
        if v in _ALLOWED_TYPES:
            return _TYPE_BY_UPPER[v]
        return "Other"


class EntityListModel(BaseModel):
    entities: List[EntityModel] = Field(default_factory=list)


class EntityCorrectionModel(BaseModel):
    corrected_name: str = Field(default="")
    corrected_type: str = Field(default="Other")
    corrected_description: str = Field(default="")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    clarity: float = Field(default=0.0, ge=0.0, le=1.0)
    relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning: str = Field(default="")

    model_config = ConfigDict(extra="forbid")

    @field_validator("corrected_type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        v = (v or "").upper().strip()
        if v in _ALLOWED_TYPES:
            return _TYPE_BY_UPPER[v]
        return "Other"


def _load_entity_config():
    cfg = PipelineConfig()
    entity_cfg = cfg.entity_extraction
    return {
        "model": entity_cfg.get("model"),
        "temperature": entity_cfg.get("temperature", 0.0),
        "llm_timeout": cfg.get_llm_timeout(),
        "chunk_timeout": entity_cfg.get("chunk_timeout", 300.0),
    }


def _build_type_prompt_block() -> str:
    types = _get_allowed_entity_types()
    return "\n".join([f"  - {k}: {v}" for k, v in types.items()])


def build_entity_prompt(text: str, feedback_context: str = "", diagnosis: str = "") -> str:
    types_block = _build_type_prompt_block()
    feedback_section = f"\nFEEDBACK:\n{feedback_context}\n" if feedback_context else ""
    diagnosis_section = (
        f"\n## DIAGNOSIS FROM PREVIOUS EXTRACTION\n{diagnosis}\nPlease address these issues in your re-extraction.\n"
        if diagnosis
        else ""
    )

    scope_constraint = """
Extraction scope:
- Extract only entities that are directly relevant to biomedical research.
- Do not extract administrative metadata: author names, affiliations, institutions,
  cities, countries, dates, journal names, publishers, grant numbers.
- Do not extract standard laboratory equipment (centrifuge, pipette, microscope) unless
  it carries a specific biological finding.
- Do not extract generic statistical terms (p-value, mean, standard deviation) unless
  they are attached to a specific biological finding.
- If an entity does not fit one of the 12 types below, do not extract it.
- Missing a borderline entity is better than extracting noise.
"""

    return f"""Extract scientific entities from the text below.

{scope_constraint}

Valid types (use exactly these strings, case-sensitive):
{types_block}

{feedback_section}
{diagnosis_section}

Each entity has: name, type (from the list above), description, evidence_sentence,
confidence (0-1), clarity (0-1), relevance (0-1).

Text:
{text}

Output a single JSON object with this schema:
{{"entities": [
    {{"name":"", "type":"", "description":"", "evidence_sentence":"", 
      "confidence":0.0, "clarity":0.0, "relevance":0.0, "properties":{{}}}}
]}}

Rules:
- If the text holds no entities, return {{"entities": []}}
- All scores are between 0.0 and 1.0
- The evidence sentence is a direct quote from the text
- The description is a short definition or contextual explanation
- Output the JSON object only, with no explanation, markdown or other text
- Do not extract entities from clearly negated contexts
- Do not extract administrative or metadata entities"""


def build_entity_correction_prompt(entity: KGEntity, chunk_text: str) -> str:
    types = ", ".join(sorted(_ALLOWED_TYPES))
    return f"""Correct entity. Use EXACT types: {types}

ORIGINAL: {entity.name} ({entity.entity_type})
Desc: {entity.description}
Evidence: {entity.evidence_sentence}
Score: {entity.quality.confidence:.2f}

TEXT:
{chunk_text[:1000]}

OUTPUT FORMAT REQUIREMENT:
Return ONLY a valid JSON object with this exact schema:
{{"corrected_name":"", "corrected_type":"", "corrected_description":"", 
  "confidence":0.0, "clarity":0.0, "relevance":0.0, "reasoning":""}}

Do NOT include any text outside the JSON object."""


async def extract_entities_from_chunk(
    chunk_text: str,
    llm_factory: LLMFactory,
    feedback_context: str = "",
    diagnosis: str = "",
    temperature: float = 0.0,
    chunk_timeout: float = 300.0,
    chunk_index: int = -1,
) -> Tuple[List[Dict], int, bool]:
    config = _load_entity_config()
    timeout = chunk_timeout or config["chunk_timeout"]

    MAX_INPUT = 8000
    if len(chunk_text) > MAX_INPUT:
        chunk_text = chunk_text[:MAX_INPUT] + "...[truncated]"

    llm = llm_factory.create(
        model=config["model"],
        temperature=temperature,
        timeout=timeout,
    )
    structured_llm = llm.with_structured_output(EntityListModel)

    prompt = build_entity_prompt(chunk_text, feedback_context, diagnosis)

    # No retry loop here on purpose: EntityExtractionAgent.extract_one already retries
    # max_retries_per_chunk times with backoff, and _RetryingChat adds transport-level
    # retries; a nested loop would multiply the worst-case call count.
    try:
        result = await asyncio.wait_for(
            structured_llm.ainvoke(
                [
                    SystemMessage(
                        content="Entity extraction expert. Extract biomedical entities only, ignore administrative metadata."
                    ),
                    HumanMessage(content=prompt),
                ]
            ),
            timeout=timeout,
        )
    except asyncio.TimeoutError as exc:
        raise TimeoutError(f"Timeout after {timeout}s") from exc

    entities = []
    dropped = 0
    for e in getattr(result, "entities", None) or []:
        data = e.model_dump()
        # An entity without a name has no usable identity: its id would be the md5
        # of the empty string, so every unnamed entity collapsed onto one node.
        if not (data.get("name") or "").strip():
            dropped += 1
            continue
        entities.append(data)
    if dropped > 0:
        logger.warning(f"[Chunk {chunk_index}] Dropped {dropped} entities with an empty name")
    logger.debug(f"[Chunk {chunk_index}] Extracted {len(entities)} entities, dropped {dropped}")
    return entities, dropped, True


async def correct_entity(
    entity: KGEntity,
    chunk_text: str,
    llm_factory: LLMFactory,
    temperature: float = 0.0,
    timeout: float = 60.0,
) -> Optional[KGEntity]:
    try:
        llm = llm_factory.create(temperature=temperature, timeout=timeout)
        structured_llm = llm.with_structured_output(EntityCorrectionModel)
        prompt = build_entity_correction_prompt(entity, chunk_text)

        response = await asyncio.wait_for(
            structured_llm.ainvoke(
                [
                    SystemMessage(content="Entity normalization expert."),
                    HumanMessage(content=prompt),
                ]
            ),
            timeout=timeout,
        )

        if response.confidence < 0.35 or response.relevance < 0.35:
            return None

        new_name = response.corrected_name.strip() or entity.name
        new_id = f"ent_{hashlib.md5(new_name.lower().encode()).hexdigest()[:12]}"

        return KGEntity(
            entity_id=new_id,
            name=new_name,
            entity_type=response.corrected_type,
            description=response.corrected_description[:500],
            normalized_id="N/A",
            normalized_name="",
            quality=QualityScore(
                confidence=response.confidence,
                clarity=response.clarity,
                relevance=response.relevance,
                source=f"{entity.quality.source}_corrected",
                has_confidence=True,
                has_clarity=True,
                has_relevance=True,
            ),
            evidence_sentence=entity.evidence_sentence,
            source_file=entity.source_file,
            source_files=[dict(x) for x in entity.source_files],
            original_names=entity.original_names,
            properties={
                **entity.properties,
                "correction_applied": True,
                "original_id": entity.entity_id,
                "original_name": entity.name,
                "original_type": entity.entity_type,
            },
            corrected=True,
            correction_attempts=entity.correction_attempts + 1,
        )
    except (asyncio.TimeoutError, ValidationError, ValueError) as e:
        logger.warning(f"[EntityCorrection] Failed: {e}")
        return None
    except Exception as e:
        logger.warning(f"[EntityCorrection] Error: {e}")
        return None


class EntityExtractionAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="EntityExtractionAgent")
        cfg = PipelineConfig()
        entity_cfg = cfg.entity_extraction
        self.temperature = config.get("temperature", entity_cfg.get("temperature", 0.0))
        self.chunk_timeout = config.get("chunk_timeout", entity_cfg.get("chunk_timeout", 300.0))
        self.max_chunks = config.get("max_chunks", entity_cfg.get("max_chunks", 50))
        self.max_concurrent_chunks = config.get(
            "max_concurrent_chunks", entity_cfg.get("max_concurrent_chunks", 4)
        )
        self.max_retries_per_chunk = config.get("max_retries_per_chunk", 3)
        self.high_threshold = 0.6
        self.medium_threshold = 0.35
        self._feedback_context = ""
        self._total_dropped = 0
        self._diagnosis = ""

    def set_diagnosis(self, diagnosis: str):
        self._diagnosis = diagnosis

    def clear_diagnosis(self):
        self._diagnosis = ""

    def _entity_aggregated_score(self, entity: KGEntity) -> float:
        return entity.quality.aggregated()

    def _get_grade(self, score: float) -> str:
        if score >= self.high_threshold:
            return "high"
        if score >= self.medium_threshold:
            return "medium"
        return "low"

    async def process(
        self,
        io: IntermediateOutput,
        target_chunk_ids: Optional[List[int]] = None,
        diagnosis: Optional[str] = None,
    ) -> IntermediateOutput:
        t_start = time.time()
        enable_correction = io.metadata.get("enable_correction", False)
        self._total_dropped = 0

        if diagnosis:
            self._diagnosis = diagnosis

        cfg = PipelineConfig()
        text_sources = io.get_text_sources(use_summary=cfg.is_summarizer_enabled())

        if not text_sources:
            raise RuntimeError(f"[{self.name}] No text sources")

        if target_chunk_ids is not None:
            text_sources = [s for s in text_sources if s.get("chunk_index", -1) in target_chunk_ids]
            if not text_sources:
                logger.info(
                    f"[{self.name}] No chunks to process for target_chunk_ids={target_chunk_ids}"
                )
                return io

        if len(text_sources) > self.max_chunks:
            text_sources = text_sources[: self.max_chunks]

        chunks = []
        for i, s in enumerate(text_sources):
            if isinstance(s, dict):
                content = s.get("text") or s.get("content") or s.get("summary") or ""
                chunk_index = s.get("chunk_index", i)
            else:
                content = str(s) if s else ""
                chunk_index = i
            if content and len(content) >= 20:
                chunks.append({"content": content, "index": chunk_index})

        if not chunks:
            raise RuntimeError(f"[{self.name}] No valid chunks")

        semaphore = asyncio.Semaphore(self.max_concurrent_chunks)

        async def extract_one(chunk: Dict) -> Tuple[List[KGEntity], int, bool]:
            content = chunk["content"]
            chunk_index = chunk["index"]
            last_error: Optional[Exception] = None
            for attempt in range(self.max_retries_per_chunk):
                try:
                    entity_dicts, dropped, ok = await extract_entities_from_chunk(
                        content,
                        self.llm_factory,
                        feedback_context=self._feedback_context,
                        diagnosis=self._diagnosis,
                        temperature=self.temperature,
                        chunk_timeout=self.chunk_timeout,
                        chunk_index=chunk_index,
                    )
                    if ok:
                        converted = [
                            self._convert(d, chunk_index, io.source_file) for d in entity_dicts
                        ]
                        return converted, dropped, False
                except Exception as e:
                    last_error = e
                    if attempt < self.max_retries_per_chunk - 1:
                        await asyncio.sleep(2 ** (attempt + 1))
            logger.error(
                f"[{self.name}] Chunk {chunk_index} entity extraction failed after "
                f"{self.max_retries_per_chunk} attempts: {last_error}"
            )
            return [], 0, True

        from ..logging_utils import make_progress

        pbar = make_progress("Entity extraction", len(chunks), "chunk")

        async def worker(chunk: Dict) -> Tuple[List[KGEntity], int, bool]:
            async with semaphore:
                result = await extract_one(chunk)
            if pbar is not None:
                pbar.update(1)
            return result

        all_entities = []
        failed_chunks = []
        total_dropped = 0
        chunk_results = await asyncio.gather(*(worker(c) for c in chunks), return_exceptions=True)
        if pbar is not None:
            pbar.close()

        for chunk, result in zip(chunks, chunk_results):
            if isinstance(result, BaseException):
                logger.warning(f"[{self.name}] Chunk {chunk['index']} extraction failed: {result}")
                failed_chunks.append(chunk["index"])
                continue
            entities, dropped, failed = result
            all_entities.extend(entities)
            total_dropped += dropped
            if failed:
                failed_chunks.append(chunk["index"])

        if total_dropped > 0:
            logger.warning(
                f"[{self.name}] Total {total_dropped} entities dropped due to validation failure"
            )
            io.metadata["entity_validation_dropped"] = total_dropped
        self._total_dropped = total_dropped

        if target_chunk_ids is not None:
            existing_entities = []
            for e in io.normalized_entities or io.entities:
                if not any(cid in target_chunk_ids for cid in _chunk_ids_of(e)):
                    existing_entities.append(e)
            all_entities = self._dedup(all_entities)
            io.entities = existing_entities + all_entities
            io.normalized_entities = existing_entities + all_entities
        else:
            io.entities = self._dedup(all_entities)
            io.normalized_entities = io.entities

        if enable_correction and all_entities:
            corrected_entities = []
            stats = {"high": 0, "medium": 0, "low": 0, "corrected": 0, "failed": 0}

            for entity in all_entities:
                score = self._entity_aggregated_score(entity)
                grade = self._get_grade(score)

                if grade == "high":
                    corrected_entities.append(entity)
                    stats["high"] += 1
                elif grade == "medium":
                    chunk_text = self._find_chunk_text(chunks, _chunk_ids_of(entity))
                    corrected = await correct_entity(entity, chunk_text, self.llm_factory)
                    if (
                        corrected
                        and self._entity_aggregated_score(corrected) >= self.high_threshold
                    ):
                        corrected_entities.append(corrected)
                        stats["corrected"] += 1
                    else:
                        entity.properties["correction_attempted"] = True
                        corrected_entities.append(entity)
                        stats["failed"] += 1
                else:
                    stats["low"] += 1

            all_entities = corrected_entities
            # 故意不把 corrected_entities 写回 io：写回会替换原实体，并且走 else 分支的
            # 低分实体会被直接丢掉，而它们可能仍被二元关系/超边引用（悬空引用）。
            # 消融实验要求迭代臂各篇行为一致，因此保持原状。
            io.metadata["entity_correction_stats"] = stats

        if failed_chunks:
            io.metadata["entity_extraction_failed_chunks"] = failed_chunks

        if not io.entities and not failed_chunks:
            raise RuntimeError(f"[{self.name}] No entities extracted")

        if diagnosis:
            self.clear_diagnosis()

        self._log_step(io, f"Extracted {len(io.entities)} entities", time.time() - t_start)
        return io

    def _find_chunk_text(self, chunks: List[Dict], chunk_ids: List[int]) -> str:
        for chunk in chunks:
            if chunk.get("index") in chunk_ids:
                return chunk.get("content", "")
        return ""

    def _convert(self, e_dict: Dict, chunk_idx: int, source_file: str = None) -> KGEntity:
        name = (e_dict.get("name") or "").strip()
        entity_id = f"ent_{hashlib.md5(name.lower().encode()).hexdigest()[:12]}"

        has_conf = e_dict.get("confidence") is not None
        has_clar = e_dict.get("clarity") is not None
        has_rel = e_dict.get("relevance") is not None

        description = e_dict.get("description", "")
        if len(description) > 1000:
            description = description[:1000] + "...[truncated]"
            logger.debug(
                f"[{self.name}] Truncated description for {name} from {len(description)} to 1000 chars"
            )

        return KGEntity(
            entity_id=entity_id,
            name=name,
            entity_type=e_dict.get("type", "Other"),
            description=description,
            properties=e_dict.get("properties", {}),
            quality=QualityScore(
                confidence=e_dict.get("confidence", 0.0) if has_conf else 0.0,
                clarity=e_dict.get("clarity", 0.0) if has_clar else 0.0,
                relevance=e_dict.get("relevance", 0.0) if has_rel else 0.0,
                source=self.name,
                has_confidence=has_conf,
                has_clarity=has_clar,
                has_relevance=has_rel,
            ),
            evidence_sentence=e_dict.get("evidence_sentence", ""),
            source_file=source_file,
            source_chunk_ids=[chunk_idx] if chunk_idx >= 0 else [],
            original_names=[e_dict.get("name", "")],
        )

    def _dedup(self, entities: List[KGEntity]) -> List[KGEntity]:
        seen = {}
        for e in entities:
            key = (e.name.lower(), e.entity_type.upper())
            if key in seen:
                existing = seen[key]
                if e.quality.aggregated() > existing.quality.aggregated():
                    merge_into(e, existing)
                    e.original_names = list(set(e.original_names + existing.original_names))
                    if not e.description and existing.description:
                        e.description = existing.description
                    if not e.evidence_sentence and existing.evidence_sentence:
                        e.evidence_sentence = existing.evidence_sentence
                    seen[key] = e
                else:
                    merge_into(existing, e)
                    existing.original_names = list(set(existing.original_names + e.original_names))
            else:
                seen[key] = e
        return list(seen.values())
