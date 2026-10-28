import os
import re
import json
import yaml
import tempfile
import asyncio
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput, KGEntity
from ..llm_factory import LLMFactory
from ..config import PipelineConfig, get_bioportal_api_key, normalize_entity_type

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).parent.parent.parent

ENV_PATH = ROOT_DIR / "config" / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=False)

BIOPORTAL_API_KEY = get_bioportal_api_key()
BIOPORTAL_BASE_URL = os.getenv("BIOPORTAL_BASE_URL", "https://data.bioontology.org")
BIOPORTAL_TIMEOUT = float(os.getenv("BIOPORTAL_TIMEOUT", "30.0"))
BIOPORTAL_RATE_LIMIT = int(os.getenv("BIOPORTAL_RATE_LIMIT", "15"))

MAX_CANDIDATES = 5
USE_LLM_VERIFICATION = True
_cfg: Dict[str, Any] = {}

config_path = ROOT_DIR / "config" / "pipeline.yaml"
if config_path.exists():
    with open(config_path, "r", encoding="utf-8") as f:
        _cfg = yaml.safe_load(f) or {}
        BIOPORTAL_API_KEY = get_bioportal_api_key()
        MAX_CANDIDATES = _cfg.get("normalization", {}).get("max_candidates", MAX_CANDIDATES)
        USE_LLM_VERIFICATION = _cfg.get("normalization", {}).get(
            "use_llm_verification", USE_LLM_VERIFICATION
        )


#: 实体类型归一化**只有一份实现**（``agent/config.py`` 的 ``normalize_entity_type``，
#: 已在上方 import）。本模块以前自建了一份"全大写"版本，而 config 版返回的是配置里的
#: 规范键（兜底项是驼峰 ``Other``），两份语义不一致 —— 本地版会把 ``Other`` 判成非法类型。


MIN_REQUEST_INTERVAL = 1.0 / BIOPORTAL_RATE_LIMIT
MAX_CONCURRENT_REQUESTS = 10

# ============================================================
# 归一化磁盘缓存配置
# ============================================================
# 归一化结果只依赖 (entity_name, entity_type)，与消融配置无关，
# 因此所有配置共享同一份磁盘缓存。
# 若将来修改归一化 prompt 或本体选择策略，请升级版本号以失效旧缓存。
NORMALIZATION_CACHE_DIR = ROOT_DIR / "cache" / "normalization"
NORMALIZATION_CACHE_FILE = NORMALIZATION_CACHE_DIR / "results.json"
NORMALIZATION_CACHE_VERSION = "v1"
NORMALIZATION_FLUSH_EVERY = 200  # 每 N 次写入 flush 一次


LLM_JUDGE_PROMPT = """You are a biomedical entity normalization expert.

Your task: Determine if the candidate term from an ontology is the SAME CONCEPT as the original entity.

ORIGINAL ENTITY:
- Name: "{entity_name}"
- Type: "{entity_type}"
- Description: "{description}"
- Evidence from text: "{evidence}"

CANDIDATE TERM:
- Preferred label: "{pref_label}"
- Ontology source: {source}
- Definition: "{definition}"

Question: Is "{pref_label}" the same concept as "{entity_name}"?
- Answer "true" only if they refer to the EXACT SAME real-world concept
- Answer "false" if they are different (gene vs disease, different organisms, different conditions)
- If uncertain, answer "false"

Return ONLY JSON:
{{"same_concept": true/false, "confidence": 0.0-1.0, "reasoning": "brief explanation"}}"""


LLM_JUDGE_BATCH_PROMPT = """You are a biomedical entity normalization expert.

Below is ONE original entity and a list of candidate terms from ontologies.
For EVERY candidate decide whether it is the SAME CONCEPT as the original entity.

ORIGINAL ENTITY:
- Name: "{entity_name}"
- Type: "{entity_type}"
- Description: "{description}"
- Evidence from text: "{evidence}"

CANDIDATE TERMS:
{candidates_block}

Rules:
- For each candidate, answer "true" ONLY if it refers to the EXACT SAME real-world concept
- Answer "false" if they differ (gene vs disease, different organisms, different conditions)
- If uncertain, answer "false"
- Judge every candidate independently; produce one entry per candidate_index.

Return ONLY JSON:
{{"results": [{{"candidate_index": <int>, "same_concept": true/false, "confidence": 0.0-1.0, "reasoning": "brief explanation"}}]}}"""


def extract_source_from_id(ontology_id: str) -> str:
    if not ontology_id:
        return "unknown"

    match = re.search(r"/obo/([A-Z]+)_", ontology_id)
    if match:
        return match.group(1)

    match = re.search(r"/ontology/([^/]+)/", ontology_id)
    if match:
        return match.group(1)

    match = re.search(r"/([A-Z]{2,})_\d+$", ontology_id)
    if match:
        return match.group(1)

    match = re.search(r"/obo/NCBIGene_(\d+)", ontology_id)
    if match:
        return "NCBIGene"

    if "Thesaurus.owl" in ontology_id or "EVS/Thesaurus" in ontology_id:
        return "NCIT"

    if "mesh" in ontology_id.lower():
        return "MESH"

    known_ontologies = [
        "MESH",
        "SNOMEDCT",
        "LNC",
        "NCIT",
        "NDF-RT",
        "MEDDRA",
        "OMIM",
        "EFO",
        "BAO",
        "MI",
        "MP",
        "HGNC",
        "PR",
        "CL",
        "CHEBI",
        "GO",
        "DOID",
        "HP",
        "UBERON",
        "FMA",
        "OBI",
        "NCBIGene",
        "IDOMAL",
        "MDM",
    ]
    path_parts = ontology_id.split("/")
    for part in path_parts:
        if part in known_ontologies:
            return part

    return "unknown"


def extract_definition(match: Dict) -> str:
    definition = match.get("definition", "")
    if isinstance(definition, list) and definition:
        if isinstance(definition[0], dict):
            return definition[0].get("@value", "")
        return definition[0]
    return definition if isinstance(definition, str) else ""


class AsyncBioPortalClient:
    def __init__(self, api_key: str = None, proxy: str = None):
        self.api_key = api_key or BIOPORTAL_API_KEY
        if not self.api_key:
            raise ValueError("BioPortal API Key not set")

        self.base_url = BIOPORTAL_BASE_URL
        self.timeout = BIOPORTAL_TIMEOUT
        self.proxy = proxy

        self._memory_cache: Dict[str, List[Dict]] = {}
        self._last_request_time = 0
        self._lock = asyncio.Lock()
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            timeout_config = httpx.Timeout(self.timeout, connect=10.0)
            kwargs = {
                "timeout": timeout_config,
                "follow_redirects": True,
                "limits": httpx.Limits(max_keepalive_connections=10),
            }
            if self.proxy:
                kwargs["proxy"] = self.proxy
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _rate_limit(self):
        async with self._lock:
            now = time.time()
            elapsed = now - self._last_request_time
            if elapsed < MIN_REQUEST_INTERVAL:
                await asyncio.sleep(MIN_REQUEST_INTERVAL - elapsed)
            self._last_request_time = time.time()

    async def _request(self, endpoint: str, params: Dict = None) -> Optional[Dict]:
        await self._rate_limit()
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        params = params or {}
        params["apikey"] = self.api_key

        client = await self._get_client()
        for attempt in range(3):
            try:
                resp = await client.get(url, params=params)
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 429:
                    await asyncio.sleep(2**attempt)
                    continue
                else:
                    return None
            except Exception:
                if attempt == 2:
                    return None
                await asyncio.sleep(0.5)
        return None

    async def search_term(self, term: str, max_results: int = 20) -> List[Dict]:
        cache_key = f"{term.lower().strip()}|all"

        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]

        params = {
            "q": term,
            "pagesize": max_results,
            "include": "prefLabel,synonym,definition,cui",
        }

        result = await self._request("search", params)
        if not result or "collection" not in result:
            return []

        matches = result["collection"]
        self._memory_cache[cache_key] = matches
        return matches


class Judgment(BaseModel):
    same_concept: bool = Field(default=False)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning: str = Field(default="")


class CandidateJudgment(BaseModel):
    candidate_index: int = Field(default=0)
    same_concept: bool = Field(default=False)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning: str = Field(default="")


class BatchJudgment(BaseModel):
    results: List[CandidateJudgment] = Field(default_factory=list)


class ItemJudgment(BaseModel):
    entity_index: int = Field(default=0)
    candidate_index: int = Field(default=0)
    same_concept: bool = Field(default=False)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning: str = Field(default="")


class AllJudgments(BaseModel):
    results: List[ItemJudgment] = Field(default_factory=list)


class LLMVerifier:
    def __init__(self, llm_factory=None):
        self.llm_factory = llm_factory
        self._llm = None

    def _get_llm(self):
        if self._llm is None and self.llm_factory:
            self._llm = self.llm_factory.create(temperature=0.0)
        return self._llm

    async def judge(
        self,
        entity_name: str,
        entity_type: str,
        description: str,
        evidence_sentence: str,
        pref_label: str,
        source: str,
        definition: str = "",
    ) -> Tuple[bool, float, str]:
        llm = self._get_llm()
        if llm is None:
            return False, 0.0, "LLM not available"

        prompt = LLM_JUDGE_PROMPT.format(
            entity_name=entity_name[:200],
            entity_type=entity_type,
            description=description[:500] if description else "Not available",
            evidence=evidence_sentence[:500] if evidence_sentence else "Not available",
            pref_label=pref_label,
            source=source if source != "unknown" else "BioPortal",
            definition=definition[:500] if definition else "Not available",
        )

        try:
            structured_llm = llm.with_structured_output(Judgment)
            response = await structured_llm.ainvoke(
                [
                    SystemMessage(content="You are a biomedical entity normalization expert."),
                    HumanMessage(content=prompt),
                ]
            )
            return response.same_concept, response.confidence, response.reasoning
        except Exception as e:
            return False, 0.0, f"LLM error: {e}"

    async def judge_candidates(
        self,
        entity_name: str,
        entity_type: str,
        description: str,
        evidence_sentence: str,
        candidates: List[Dict],
    ) -> List[Tuple[bool, float, str]]:
        if not candidates:
            return []
        llm = self._get_llm()
        if llm is None:
            return [(False, 0.0, "LLM not available") for _ in candidates]

        lines = []
        for i, c in enumerate(candidates):
            lines.append(
                f"[Candidate {i}]\n"
                f"- Preferred label: {c.get('pref_label', '')}\n"
                f"- Ontology source: {c.get('source', '')}\n"
                f"- Definition: {c.get('definition', '') or 'Not available'}"
            )
        prompt = LLM_JUDGE_BATCH_PROMPT.format(
            entity_name=entity_name[:200],
            entity_type=entity_type,
            description=description[:500] if description else "Not available",
            evidence=evidence_sentence[:500] if evidence_sentence else "Not available",
            candidates_block="\n".join(lines),
        )

        try:
            structured_llm = llm.with_structured_output(BatchJudgment)
            response = await structured_llm.ainvoke(
                [
                    SystemMessage(content="You are a biomedical entity normalization expert."),
                    HumanMessage(content=prompt),
                ]
            )
            out = {
                r.candidate_index: (r.same_concept, r.confidence, r.reasoning)
                for r in (response.results or [])
            }
            return [out.get(i, (False, 0.0, "")) for i in range(len(candidates))]
        except Exception as e:
            logger.warning(f"Batch judge failed ({e}); falling back to per-candidate judge")
            out = []
            for c in candidates:
                same, conf, rea = await self.judge(
                    entity_name,
                    entity_type,
                    description,
                    evidence_sentence,
                    c.get("pref_label", ""),
                    c.get("source", ""),
                    c.get("definition", ""),
                )
                out.append((same, conf, rea))
            return out

    async def judge_entity_items(
        self,
        entity_items: List[Dict],
    ) -> List[List[Tuple[bool, float, str]]]:
        if not entity_items:
            return []
        llm = self._get_llm()
        if llm is None:
            return [
                [(False, 0.0, "LLM not available")] * len(it["candidates"]) for it in entity_items
            ]

        blocks = []
        for i, it in enumerate(entity_items):
            lines = [
                f"[Entity {i + 1}]",
                f"- Name: {it['entity_name'][:200]}",
                f"- Type: {it['entity_type']}",
                f"- Description: {it['description'][:500] if it.get('description') else 'Not available'}",
                f"- Evidence: {it['evidence'][:500] if it.get('evidence') else 'Not available'}",
            ]
            for j, c in enumerate(it["candidates"]):
                lines.append(
                    f'  Candidate {j}: "{c.get("pref_label", "")}" '
                    f"({c.get('source', '')}) Definition: {c.get('definition', '') or 'Not available'}"
                )
            blocks.append("\n".join(lines))

        prompt = """You are a biomedical entity normalization expert.

Below are N original entities. Each entity has its OWN list of candidate ontology terms.
For EVERY candidate decide whether it is the SAME CONCEPT as ITS OWN entity.

{entities_block}

Rules:
- For each candidate, answer "true" ONLY if it refers to the EXACT SAME real-world concept as its own entity
- Answer "false" if they differ (gene vs disease, different organisms, different conditions)
- If uncertain, answer "false"
- Judge every candidate independently; produce one entry per (entity, candidate).

Return ONLY JSON:
{{"results": [{{"entity_index": <1-based entity number>, "candidate_index": <0-based candidate number>, "same_concept": true/false, "confidence": 0.0-1.0, "reasoning": "brief explanation"}}]}}""".format(
            entities_block="\n\n".join(blocks)
        )

        try:
            structured_llm = llm.with_structured_output(AllJudgments)
            response = await structured_llm.ainvoke(
                [
                    SystemMessage(content="You are a biomedical entity normalization expert."),
                    HumanMessage(content=prompt),
                ]
            )
            grouped = {}
            for r in response.results or []:
                grouped.setdefault(r.entity_index, {})[r.candidate_index] = (
                    r.same_concept,
                    r.confidence,
                    r.reasoning,
                )
            out = []
            for i, it in enumerate(entity_items):
                g = grouped.get(i + 1, {})
                out.append([g.get(j, (False, 0.0, "")) for j in range(len(it["candidates"]))])
            return out
        except Exception as e:
            logger.warning(f"Multi-entity batch judge failed ({e}); falling back per-entity")
            out = []
            for it in entity_items:
                out.append(
                    await self.judge_candidates(
                        it["entity_name"],
                        it["entity_type"],
                        it.get("description", ""),
                        it.get("evidence", ""),
                        it["candidates"],
                    )
                )
            return out


@dataclass
class NormalizationResult:
    normalized_name: Optional[str] = None
    status: str = "unmapped"  # "mapped", "unmapped", "disabled"
    source: str = "none"
    ontology_id: str = ""
    cui: str = ""
    confidence: float = 0.0
    matched_term: str = ""
    verification_reasoning: str = ""
    match_type: str = "none"

    def to_dict(self) -> Dict:
        return {
            "normalized_name": self.normalized_name,
            "status": self.status,
            "source": self.source,
            "ontology_id": self.ontology_id,
            "cui": self.cui,
            "confidence": self.confidence,
            "matched_term": self.matched_term,
            "verification_reasoning": self.verification_reasoning,
            "match_type": self.match_type,
        }


class AsyncEntityNormalizer:
    def __init__(
        self,
        bioportal_client: AsyncBioPortalClient = None,
        proxy: str = None,
        llm_factory=None,
    ):
        self.bioportal_client = bioportal_client or AsyncBioPortalClient(proxy=proxy)
        self._result_cache: Dict[str, NormalizationResult] = {}
        self._llm_verifier = LLMVerifier(llm_factory) if llm_factory else None
        self._use_llm = llm_factory is not None and USE_LLM_VERIFICATION
        self._max_candidates = MAX_CANDIDATES

        # 内存 LRU 上限
        self._max_cache_size = 10000

        # ================= 磁盘缓存 =================
        self._disk_cache: Dict[str, dict] = {}
        self._disk_dirty = 0
        self._load_disk_cache()

    # ------------------------------------------------------------------
    # 磁盘缓存读写
    # ------------------------------------------------------------------
    def _load_disk_cache(self) -> None:
        if not NORMALIZATION_CACHE_FILE.exists():
            return
        try:
            with open(NORMALIZATION_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("version") != NORMALIZATION_CACHE_VERSION:
                logger.info("[Normalizer] Disk cache version mismatch, ignoring old cache")
                self._disk_cache = {}
                return
            self._disk_cache = data.get("results", {}) or {}
            logger.info(f"[Normalizer] Loaded {len(self._disk_cache)} results from disk cache")
        except Exception as e:
            logger.warning(f"[Normalizer] Failed to load disk cache: {e}")
            self._disk_cache = {}

    def _flush_disk_cache(self) -> None:
        if not self._disk_dirty:
            return
        try:
            NORMALIZATION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": NORMALIZATION_CACHE_VERSION,
                "results": self._disk_cache,
            }
            tmp_fd, tmp_path = tempfile.mkstemp(dir=str(NORMALIZATION_CACHE_DIR), suffix=".tmp")
            try:
                with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False)
                os.replace(tmp_path, NORMALIZATION_CACHE_FILE)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            self._disk_dirty = 0
            logger.info(f"[Normalizer] Flushed {len(self._disk_cache)} results to disk cache")
        except Exception as e:
            logger.warning(f"[Normalizer] Failed to save disk cache: {e}")

    def _lookup_cache(self, cache_key: str) -> Optional[NormalizationResult]:
        result = self._result_cache.get(cache_key)
        if result is not None:
            return result
        raw = self._disk_cache.get(cache_key)
        if raw is None:
            return None
        try:
            result = NormalizationResult(**raw)
        except Exception:
            return None
        self._result_cache[cache_key] = result
        self._trim_cache()
        return result

    def _store_result(self, cache_key: str, result: NormalizationResult) -> None:
        self._result_cache[cache_key] = result
        self._disk_cache[cache_key] = result.to_dict()
        self._disk_dirty += 1
        self._trim_cache()
        if self._disk_dirty >= NORMALIZATION_FLUSH_EVERY:
            self._flush_disk_cache()

    # ------------------------------------------------------------------
    def _get_cache_key(self, name: str, entity_type: str) -> str:
        return f"{name.lower().strip()}|{entity_type.upper().strip()}"

    def _trim_cache(self):
        if len(self._result_cache) > self._max_cache_size:
            to_remove = list(self._result_cache.keys())[:1000]
            for k in to_remove:
                del self._result_cache[k]
            logger.debug(
                f"Normalizer cache trimmed by {len(to_remove)} entries, current size: {len(self._result_cache)}"
            )

    async def normalize_entities_batch_voting(
        self,
        entities: List[Dict],
    ) -> List[Optional[NormalizationResult]]:
        results: List[Optional[NormalizationResult]] = [None] * len(entities)
        sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

        need = []
        for i, e in enumerate(entities):
            normalized_type = normalize_entity_type(e.get("type", ""))
            if normalized_type is None:
                continue
            cache_key = self._get_cache_key(e.get("name", ""), normalized_type)
            cached = self._lookup_cache(cache_key)
            if cached is not None:
                results[i] = cached
            else:
                need.append((i, e, normalized_type))
        if not need:
            return results

        async def search_one(e: Dict, normalized_type: str):
            async with sem:
                matches = await self.bioportal_client.search_term(
                    e.get("name", ""), max_results=self._max_candidates * 2
                )
            candidates = []
            for match in matches[: self._max_candidates]:
                pref_label = match.get("prefLabel", "")
                if not pref_label:
                    continue
                candidates.append(
                    {
                        "match": match,
                        "pref_label": pref_label,
                        "source": extract_source_from_id(match.get("@id", "")),
                        "definition": extract_definition(match),
                    }
                )
            return candidates

        searched = await asyncio.gather(*(search_one(e, t) for _i, e, t in need))

        if not self._use_llm:
            for (i, e, t), cands in zip(need, searched):
                result = NormalizationResult(
                    normalized_name=e.get("name", ""),
                    status="unmapped",
                    source="none",
                    verification_reasoning="LLM not available",
                    match_type="none",
                )
                self._store_result(self._get_cache_key(e.get("name", ""), t), result)
                results[i] = result
            return results

        entity_items = []
        keep_idx = []
        for n, ((i, e, t), cands) in enumerate(zip(need, searched)):
            cache_key = self._get_cache_key(e.get("name", ""), t)
            if not cands:
                result = NormalizationResult(
                    normalized_name=e.get("name", ""),
                    status="unmapped",
                    source="none",
                    verification_reasoning="No search results",
                    match_type="none",
                )
                self._store_result(cache_key, result)
                results[i] = result
                continue
            entity_items.append(
                {
                    "entity_name": e.get("name", ""),
                    "entity_type": t,
                    "description": e.get("description", ""),
                    "evidence": e.get("evidence_sentence", ""),
                    "candidates": cands,
                }
            )
            keep_idx.append(n)

        if not entity_items:
            return results

        judgments = await self._llm_verifier.judge_entity_items(entity_items)

        for entity_idx, n in enumerate(keep_idx):
            i, e, t = need[n]
            cands = searched[n]
            cache_key = self._get_cache_key(e.get("name", ""), t)
            jlist = judgments[entity_idx]
            for j, (is_match, conf, rea) in enumerate(jlist):
                if is_match:
                    cand = cands[j]
                    result = NormalizationResult(
                        normalized_name=cand["pref_label"],
                        status="mapped",
                        source=cand["source"] if cand["source"] != "unknown" else "BioPortal",
                        ontology_id=cand["match"].get("@id", ""),
                        confidence=conf,
                        matched_term=e.get("name", ""),
                        verification_reasoning=rea,
                        match_type="llm",
                    )
                    self._store_result(cache_key, result)
                    results[i] = result
                    break
            else:
                result = NormalizationResult(
                    normalized_name=e.get("name", ""),
                    status="unmapped",
                    source="none",
                    verification_reasoning=f"LLM rejected all {len(cands)} candidates",
                    match_type="none",
                )
                self._store_result(cache_key, result)
                results[i] = result

        return results

    async def close(self):
        # 进程退出前把内存里的结果刷到磁盘
        try:
            self._flush_disk_cache()
        except Exception as e:
            logger.warning(f"[Normalizer] Flush on close failed: {e}")
        await self.bioportal_client.close()


class NormalizationAgent(BaseAgent):
    def __init__(self, llm_factory: LLMFactory, config: Dict[str, Any]):
        super().__init__(llm_factory, config, name="NormalizationAgent")

        api_key = get_bioportal_api_key()
        if not api_key:
            logger.warning(
                "BioPortal API key not set. Normalization will be disabled (entities will be marked as 'disabled')."
            )
            self.enabled = False
            self.normalizer = None
            return

        self.enabled = True
        self.max_concurrent = config.get("max_concurrent", 5)
        self.unmapped_penalty = config.get("unmapped_confidence_penalty", 1.0)

        try:
            self.normalizer = AsyncEntityNormalizer(
                bioportal_client=AsyncBioPortalClient(api_key=api_key),
                llm_factory=llm_factory,
            )
            logger.info(
                f"[{self.name}] Normalizer initialized (LLM: ON, max_concurrent={self.max_concurrent}, unmapped_penalty={self.unmapped_penalty})"
            )
        except Exception as e:
            raise RuntimeError(f"[{self.name}] Normalizer init failed: {e}") from e

    async def process(self, io: IntermediateOutput) -> IntermediateOutput:
        if not self.enabled:
            logger.info(
                f"[{self.name}] Normalization disabled by missing API key. Marking all entities as 'disabled'."
            )
            for e in io.entities:
                if isinstance(e, KGEntity):
                    if e.properties is None:
                        e.properties = {}
                    e.normalized_id = "N/A"
                    e.normalized_name = e.name
                    e.properties["normalization_status"] = "disabled"
                    e.properties["normalization_reason"] = "BioPortal API key not configured"
            io.normalized_entities = io.entities
            return io

        t_start = time.time()
        entities = io.entities
        if not entities:
            raise RuntimeError(f"[{self.name}] No entities to normalize")

        if self.normalizer is None:
            raise RuntimeError(f"[{self.name}] Normalizer is None, cannot process")

        normalized = await self._normalize(entities)

        io.normalized_entities = normalized
        elapsed = time.time() - t_start
        self._log_step(io, f"Normalized {len(normalized)} entities", elapsed)
        return io

    async def _normalize(self, entities: List[Any]) -> List[Any]:
        entity_dicts = []
        for entity in entities:
            if isinstance(entity, KGEntity):
                entity_dicts.append(
                    {
                        "name": entity.name,
                        "type": entity.entity_type,
                        "properties": entity.properties,
                        "description": entity.description,
                        "evidence_sentence": entity.evidence_sentence or "",
                    }
                )
            else:
                entity_dicts.append(entity)

        from ..logging_utils import make_progress

        cfg = PipelineConfig()
        batch_size = int(
            cfg.get_nested("normalization.batch_size", self.config.get("batch_size", 10))
        )
        batch_concurrency = int(
            cfg.get_nested(
                "normalization.batch_concurrency", self.config.get("batch_concurrency", 3)
            )
        )

        semaphore = asyncio.Semaphore(batch_concurrency)
        pbar = make_progress("Normalization", len(entity_dicts), "entity")

        def chunks(lst, n):
            for i in range(0, len(lst), n):
                yield lst[i : i + n]

        groups = list(chunks(entity_dicts, batch_size))

        async def process_batch(batch):
            async with semaphore:
                try:
                    res = await self.normalizer.normalize_entities_batch_voting(batch)
                except Exception as e:
                    logger.warning(f"[{self.name}] normalization batch failed: {e}")
                    res = [None] * len(batch)
            if pbar is not None:
                pbar.update(len(batch))
            return res

        results = await asyncio.gather(*(process_batch(g) for g in groups))
        if pbar is not None:
            pbar.close()

        flat: List = []
        for res in results:
            for r in res:
                flat.append(r)

        output = []
        for idx, entity in enumerate(entities):
            if isinstance(entity, KGEntity):
                if entity.properties is None:
                    entity.properties = {}
                elif not isinstance(entity.properties, dict):
                    entity.properties = {}

                result = (
                    flat[idx] if idx < len(flat) and not isinstance(flat[idx], Exception) else None
                )

                if result and result.status == "mapped":
                    entity.normalized_name = result.normalized_name or entity.name
                    entity.normalized_id = result.ontology_id or result.source or "N/A"
                    entity.properties["normalization_status"] = "mapped"
                    entity.properties["normalization_source"] = result.source or "N/A"
                    entity.properties["normalization_confidence"] = result.confidence or 0.0
                    entity.properties["normalization_reasoning"] = (
                        result.verification_reasoning or ""
                    )
                    entity.properties["normalization_match_type"] = result.match_type or "none"

                else:
                    if self.enabled:
                        if entity.properties.get("normalization_penalized"):
                            # 惩罚只施加一次：迭代模式下归一化会按轮次重复执行，
                            # 重复相乘会让分数指数级衰减且无法还原。
                            logger.debug(
                                f"[{self.name}] Entity '{entity.name}' 已罚过，跳过重复惩罚"
                                f"（confidence={entity.quality.confidence:.3f}）"
                            )
                        elif self.unmapped_penalty < 1.0:
                            # 惩罚默认关闭（factor=1.0）：映射失败只记 unmapped，不再改置信度。
                            # 抽取置信度与映射质量是两个指标，混在一起会让跨组比较被映射率牵着走。
                            original_conf = entity.quality.confidence
                            entity.quality.confidence = max(
                                0.0, original_conf * self.unmapped_penalty
                            )
                            entity.properties["normalization_penalized"] = True
                            entity.properties["original_confidence"] = original_conf
                            entity.properties["penalty_factor"] = self.unmapped_penalty
                            logger.debug(
                                f"[{self.name}] Entity '{entity.name}' unmapped, "
                                f"confidence penalized: {original_conf:.3f} -> {entity.quality.confidence:.3f}"
                            )
                        entity.properties["normalization_status"] = "unmapped"
                    else:
                        entity.properties["normalization_status"] = "disabled"
                        entity.properties["normalization_reason"] = (
                            "BioPortal API key not configured"
                        )

                    entity.normalized_name = entity.name
                    entity.normalized_id = "N/A"
                    if result:
                        entity.properties["normalization_reasoning"] = (
                            result.verification_reasoning or "No result"
                        )

                output.append(entity)
            else:
                output.append(entity)

        return output

    async def shutdown(self):
        if hasattr(self, "normalizer") and self.normalizer:
            await self.normalizer.close()

    def __del__(self):
        if hasattr(self, "normalizer") and self.normalizer:
            try:
                logger.debug(f"[{self.name}] Normalizer will be closed when event loop ends.")
            except Exception:
                pass
