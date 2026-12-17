"""实体抽取智能体。按配置的实体类型从分块中抽取实体、描述和证据句。"""
from __future__ import annotations

import asyncio
import re
import time
import logging
import hashlib
from typing import Dict, List, Any, Optional, Tuple

from pydantic import BaseModel, Field, ConfigDict, field_validator
from langchain_core.messages import SystemMessage, HumanMessage

from ..base_agent import BaseAgent
from ..text_clean import sanitize_surface_name
from ..data_types import (
    IntermediateOutput,
    KGEntity,
    QualityScore,
    merge_into,
    source_chunk_ids as _chunk_ids_of,
    keep_after_dropping_chunks,
    merge_evidence_text,
)
from ..llm_factory import LLMFactory
from ..config import PipelineConfig, get_config
from .provenance import text_source_chunk_id

logger = logging.getLogger(__name__)

def _get_allowed_entity_types() -> Dict[str, str]:
    return get_config().entity_definitions

_TYPE_KEYS = _get_allowed_entity_types()
_TYPE_BY_UPPER = {k.upper(): k for k in _TYPE_KEYS}
if "OTHER" not in _TYPE_BY_UPPER:
    _TYPE_BY_UPPER["OTHER"] = "Other"
_ALLOWED_TYPES = set(_TYPE_BY_UPPER.keys())

EVIDENCE_MAX_CHARS = 4000

class EntityModel(BaseModel):
    """抽取阶段的实体记录：只描述"文本里有什么"，不给自己打分。

    质量分由独立的评估智能体（``EvaluatorAgent``）在抽取之后统一给出；
    抽取模型同时自评会让"证据支持"与"模型自信"混为一谈。
    """

    name: str = Field(default="", max_length=100)
    type: str = Field(default="Other", max_length=30)
    description: str = Field(default="")
    properties: Optional[Dict[str, Any]] = Field(default_factory=dict)
    evidence_sentence: str = Field(default="", max_length=EVIDENCE_MAX_CHARS)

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
- Do not extract administrative metadata: author names, affiliations, funders, grant
  numbers, journal names, publishers, cities, countries, dates.
- ORGANIZATION is reserved for space agencies or research programmes that operate the
  experiment (for example NASA, ESA, CNSA, ISS). Do not use it for authors' affiliations,
  universities or funding bodies.
- Do not extract standard laboratory equipment (centrifuge, pipette, microscope) unless
  it carries a specific biological finding.
- Do not extract generic statistical terms (p-value, mean, standard deviation) unless
  they are attached to a specific biological finding.
- If an entity does not fit one of the 12 types below, do not extract it.
- Missing a borderline entity is better than extracting noise.
"""

    prompt = f"""Extract scientific entities from the text below.

{scope_constraint}

Valid types (use exactly these strings, case-sensitive):
{types_block}

Typing rules:
- Peptide/protein molecules are PROTEIN: cytokines, chemokines, interleukins (IL-2, IL-6),
  growth factors, receptors, enzymes. Do not file them under CHEMICAL_OR_DRUG.
- CHEMICAL_OR_DRUG is for non-peptide small molecules, drugs, metabolites and ions
  (e.g. cAMP, Fe3O4, dexamethasone).
- A virus or bacterium is ORGANISM, not CHEMICAL_OR_DRUG.

{feedback_section}
{diagnosis_section}

Each entity has: name, type (from the list above), description, evidence_sentence and
properties.

Evidence rules:
- The evidence sentence is a direct quote from the text.
- It must contain the entity name exactly as it is written in the text. An entity whose
  own evidence sentence does not name it is not accepted.
- If the entity name and the statement supporting its description sit in different
  sentences, join the two spans with an ellipsis ("...", e.g. "IL-6 was elevated ...
  STAT3 phosphorylation increased"). The ellipsis is an omission mark inside the quote,
  not a licence to paraphrase or to write a sentence the paper does not contain.

Text:
{text}

Output a single JSON object with this schema:
{{"entities": [
    {{"name":"", "type":"", "description":"", "evidence_sentence":"", "properties":{{}}}}
]}}

Rules:
- If the text holds no entities, return {{"entities": []}}
- The description is a short definition or contextual explanation
- Output the JSON object only, with no explanation, markdown or other text
- Do not extract entities from clearly negated contexts"""
    return re.sub(r"\n{3,}", "\n\n", prompt)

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
    structured_llm = llm.with_structured_output(EntityListModel, method="json_mode")

    prompt = build_entity_prompt(chunk_text, feedback_context, diagnosis)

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
        if not (data.get("name") or "").strip():
            dropped += 1
            continue
        entities.append(data)
    if dropped > 0:
        logger.warning(f"[Chunk {chunk_index}] Dropped {dropped} entities with an empty name")
    logger.debug(f"[Chunk {chunk_index}] Extracted {len(entities)} entities, dropped {dropped}")
    return entities, dropped, True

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
        self._feedback_context = ""
        self._total_dropped = 0
        self._diagnosis = ""

    def set_diagnosis(self, diagnosis: str):
        self._diagnosis = diagnosis

    def clear_diagnosis(self):
        self._diagnosis = ""

    async def process(
        self,
        io: IntermediateOutput,
        target_chunk_ids: Optional[List[int]] = None,
        diagnosis: Optional[str] = None,
    ) -> IntermediateOutput:
        t_start = time.time()
        self._total_dropped = 0

        if diagnosis:
            self._diagnosis = diagnosis

        cfg = PipelineConfig()
        text_sources = io.get_text_sources(use_summary=cfg.is_summarizer_enabled())
        evidence_source = (
            "summary" if cfg.is_summarizer_enabled() and io.summaries else "original"
        )

        if not text_sources:
            raise RuntimeError(f"[{self.name}] No text sources")

        if target_chunk_ids is not None:
            text_sources = [
                s for s in text_sources if text_source_chunk_id(s) in target_chunk_ids
            ]
            if not text_sources:
                logger.info(
                    f"[{self.name}] No chunks to process for target_chunk_ids={target_chunk_ids}"
                )
                return io

        if len(text_sources) > self.max_chunks:
            io.metadata["chunk_truncated"] = {
                "stage": "entity",
                "kept": int(self.max_chunks),
                "total": len(text_sources),
            }
            text_sources = text_sources[: self.max_chunks]

        chunks = []
        for i, s in enumerate(text_sources):
            if isinstance(s, dict):
                content = s.get("text") or s.get("content") or s.get("summary") or ""
                chunk_index = text_source_chunk_id(s)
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
                            self._convert(d, chunk_index, io.source_file, evidence_source)
                            for d in entity_dicts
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
        reextracted_chunks = set()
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
            else:
                reextracted_chunks.add(chunk["index"])

        if total_dropped > 0:
            logger.warning(
                f"[{self.name}] Total {total_dropped} entities dropped due to validation failure"
            )
            io.metadata["entity_validation_dropped"] = total_dropped
        self._total_dropped = total_dropped

        if target_chunk_ids is not None:
            target = {int(x) for x in reextracted_chunks}
            existing_entities = [
                e
                for e in (io.normalized_entities or io.entities)
                if keep_after_dropping_chunks(e, target)
            ]
            io.entities = self._dedup(
                all_entities + existing_entities, io.metadata.get("alias_expansions")
            )
            io.normalized_entities = io.entities
        else:
            io.entities = self._dedup(all_entities, io.metadata.get("alias_expansions"))
            io.normalized_entities = io.entities

        if failed_chunks:
            io.metadata["entity_extraction_failed_chunks"] = failed_chunks

        if not io.entities and not failed_chunks:
            raise RuntimeError(f"[{self.name}] No entities extracted")

        if diagnosis:
            self.clear_diagnosis()

        self._log_step(io, f"Extracted {len(io.entities)} entities", time.time() - t_start)
        return io

    def _convert(
        self,
        e_dict: Dict,
        chunk_idx: int,
        source_file: str = None,
        evidence_source: str = "original",
    ) -> KGEntity:
        name = sanitize_surface_name((e_dict.get("name") or "").strip())
        entity_id = f"ent_{hashlib.md5(name.lower().encode()).hexdigest()[:12]}"

        description = e_dict.get("description", "")
        original_len = len(description)
        if original_len > 1000:
            description = description[:1000] + "...[truncated]"
            logger.debug(
                f"[{self.name}] Truncated description for {name} from {original_len} to 1000 chars"
            )

        properties = dict(e_dict.get("properties") or {})
        properties["evidence_source"] = evidence_source

        return KGEntity(
            entity_id=entity_id,
            name=name,
            entity_type=e_dict.get("type", "Other"),
            description=description,
            properties=properties,
            quality=QualityScore(source=self.name),
            evidence_sentence=e_dict.get("evidence_sentence", ""),
            source_files=(
                [{"file": str(source_file), "chunk_ids": [chunk_idx] if chunk_idx >= 0 else []}]
                if source_file else []
            ),
            original_names=[e_dict.get("name", "")],
        )

    def _dedup(self, entities: List[KGEntity], expansions: Dict[str, str] | None = None) -> List[KGEntity]:
        """抽取后的实体合并：同名同类型按篇内一个义项的策略聚合。

        全称在单篇内视为单义直接合并；只有缩写（论文未定义展开的）才按描述
        相似度保守拆分——依据见 ``agent/entity_identity.cluster_by_sense``。
        """
        from ..config import PipelineConfig
        from ..entity_identity import cluster_by_sense, entity_identity_text, make_entity_id

        threshold = float(
            PipelineConfig().get_nested("deduplication.entity_sense_merge_threshold", 0.9)
        )
        out: List[KGEntity] = []
        used_ids = set()
        for group in cluster_by_sense(entities, threshold=threshold, expansions=expansions):
            canonical = max(
                group,
                key=lambda x: (
                    len(_chunk_ids_of(x)),
                    len(x.description or ""),
                    len(x.name or ""),
                    x.name or "",
                ),
            )
            for other in group:
                if other is canonical:
                    continue
                merge_into(canonical, other)
                canonical.evidence_sentence = merge_evidence_text(
                    canonical.evidence_sentence, other.evidence_sentence
                )
                canonical.original_names = list(
                    dict.fromkeys(canonical.original_names + other.original_names)
                )
                if not canonical.description and other.description:
                    canonical.description = other.description
                if not canonical.evidence_sentence and other.evidence_sentence:
                    canonical.evidence_sentence = other.evidence_sentence
            types = sorted({x.entity_type for x in group if x.entity_type})
            if len(types) > 1:
                canonical.properties["type_candidates"] = types
                canonical.properties["type_conflict"] = True
            base_id = make_entity_id(
                canonical.name,
                canonical.entity_type,
                entity_identity_text(canonical),
            )
            eid = base_id
            suffix = 1
            while eid in used_ids:
                suffix += 1
                eid = f"{base_id}_{suffix}"
            used_ids.add(eid)
            canonical.entity_id = eid
            out.append(canonical)
        return out
