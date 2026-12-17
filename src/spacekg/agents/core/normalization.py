"""实体归一化。检索 BioPortal 候选并用 LLM 判定映射，提供异步批量调用与判定缓存。"""
from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import os
import re
import json
import yaml
import hashlib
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

from ..base_agent import BaseAgent
from ..data_types import IntermediateOutput, KGEntity
from ..entity_identity import sense_hash
from spacekg.evalkit.json_utils import extract_json_object
from ..llm_factory import LLMFactory, usage_scope
from ..config import PipelineConfig, get_bioportal_api_key, normalize_entity_type
from .cache_identity import model_tag

logger = logging.getLogger(__name__)

ROOT_DIR = ROOT

ENV_PATH = ROOT_DIR / "config" / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=False)

BIOPORTAL_API_KEY = get_bioportal_api_key()
BIOPORTAL_BASE_URL = os.getenv("BIOPORTAL_BASE_URL", "https://data.bioontology.org")
BIOPORTAL_TIMEOUT = float(os.getenv("BIOPORTAL_TIMEOUT", "30.0"))
BIOPORTAL_RATE_LIMIT = max(1, int(os.getenv("BIOPORTAL_RATE_LIMIT", "15")))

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

MIN_REQUEST_INTERVAL = 1.0 / BIOPORTAL_RATE_LIMIT
MAX_CONCURRENT_REQUESTS = 10

NORMALIZATION_CACHE_DIR = ROOT_DIR / "cache" / "normalization"
NORMALIZATION_CACHE_FILE = NORMALIZATION_CACHE_DIR / "results.json"
NORMALIZATION_CACHE_VERSION = "v2"
NORMALIZATION_FLUSH_EVERY = 200

DECISION_SIGNATURE = "decide-v2"  # 不透明缓存签名（不是版本号）
DECISION_CACHE_FILE = ROOT_DIR / "cache" / "normalization" / "decisions.jsonl"
EMPTY_CANDIDATES_REASON = "candidate cache has no matches"

_norm_cfg: Dict[str, Any] = _cfg.get("normalization", {}) or {}
DECISION_CONCURRENCY = int(_norm_cfg.get("concurrency", 24) or 24)
DECISION_RETRIES = max(0, int(_norm_cfg.get("decision_retries", 2) or 0))
DECISION_ABORT_AFTER = max(1, int(_norm_cfg.get("abort_after_failures", 12) or 12))
CONTEXT_RELATIONS = max(0, int(_norm_cfg.get("context_relations", 4) or 0))
USE_RELATIONS = bool(_norm_cfg.get("use_relations", True))
USE_SYNONYMS = bool(_norm_cfg.get("use_synonyms", True))
CACHE_BY_DESCRIPTION = bool(_norm_cfg.get("cache_by_description", True))

DECISION_SYSTEM_PROMPT = """You are a biomedical ontology curator. You map mentions extracted from scientific papers to ontology terms.

For each mention you receive: the surface form, its extracted entity type, the sentence it came from, how the mention is used in the paper (relation context, may be absent), and a short ranked list of candidate terms retrieved from BioPortal.

Pick the SINGLE candidate that denotes the same real-world concept as the mention, or reject all of them.

Hard rules:
1. Same concept only. The same word denoting a different thing is NOT a match.
2. The extracted type is a hint, not a filter: prefer candidates whose ontology and definition agree with the type; if the best candidate clearly disagrees with the type, lower the confidence instead of silently ignoring it.
3. Abbreviations and acronyms must be resolved to the concept they stand for (an acronym of a syndrome is that syndrome, not the letters themselves).
4. Relation context exists only to disambiguate. Never pick a candidate merely because a relation sounds related.
5. A wrong mapping damages the graph more than a missing one. When every candidate is a different concept, return candidate_index = -1.
6. Answer with one JSON object and nothing else."""

DECISION_USER_TEMPLATE = """MENTION
- Surface form: {name}
- Extracted type: {etype}
- Extraction description: {description}
- Source sentence: {evidence}

RELATION CONTEXT (how this mention is used in the paper):
{relations}

CANDIDATES (ranked by lexical retrieval score):
{candidates}

Decide. Return JSON only:
{{"candidate_index": <0-{last_index} or -1>, "confidence": <0.0-1.0>, "reason": "<at most 20 words>", "expansion": "<full form if the surface form is an abbreviation, otherwise empty string>"}}"""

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
    def __init__(
        self, api_key: str = None, proxy: str = None, trust_env: bool = True
    ):
        self.api_key = api_key or BIOPORTAL_API_KEY
        if not self.api_key:
            raise ValueError("BioPortal API Key not set")

        self.base_url = BIOPORTAL_BASE_URL
        self.timeout = BIOPORTAL_TIMEOUT
        self.proxy = proxy
        self.trust_env = bool(trust_env)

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
                "trust_env": self.trust_env,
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

    async def search_term(
        self,
        term: str,
        max_results: int = 20,
        raise_on_error: bool = False,
    ) -> List[Dict]:
        """Search BioPortal.

        ``raise_on_error`` is for the cache-building step: a failed HTTP call
        used to collapse into ``[]`` exactly like a legitimate "no match", so a
        network outage produced a cache that looked complete but contained only
        empty rows.  The judge path keeps the silent ``[]`` behaviour and lets
        its own retry/decision cache handle it.
        """
        cache_key = f"{term.lower().strip()}|{max_results}"

        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]

        params = {
            "q": term,
            "pagesize": max_results,
            "include": "prefLabel,synonym,definition,cui",
        }

        result = await self._request("search", params)
        if result is None:
            if raise_on_error:
                raise RuntimeError(f"BioPortal search failed for {term!r}")
            return []
        if "collection" not in result:
            if raise_on_error:
                raise RuntimeError(f"BioPortal response has no 'collection' for {term!r}")
            return []

        matches = result["collection"]
        self._memory_cache[cache_key] = matches
        return matches

class LLMVerifier:
    def __init__(self, llm_factory=None):
        self.llm_factory = llm_factory
        self._llm = None

    def _get_llm(self):
        if self._llm is None and self.llm_factory:
            self._llm = self.llm_factory.create(temperature=0.0)
        return self._llm

@dataclass
class NormalizationResult:
    normalized_name: Optional[str] = None
    status: str = "unmapped"
    source: str = "none"
    ontology_id: str = ""
    cui: str = ""
    confidence: float = 0.0
    matched_term: str = ""
    verification_reasoning: str = ""
    match_type: str = "none"
    expansion: str = ""
    tokens: Optional[Dict[str, Any]] = None
    from_cache: bool = False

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
            "expansion": self.expansion,
            "tokens": self.tokens,
        }

def candidate_view(c: Dict[str, Any]) -> Dict[str, Any]:
    """把两种候选形状抹平成一种。

    本地候选缓存（``CandidateTable``）返回 BioPortal 原生形状
    （``prefLabel`` / ``definition: [...]`` / ``synonym`` / ``@id``）；
    旧包装层返回 ``{match, pref_label, source, definition}``。
    旧路径只用后者的前三个字段，**synonyms 和 ontology id 被整段丢掉**——
    而这两个恰恰是缩写消歧（SANS / CF / RP）最有效的信号。
    """
    if not isinstance(c, dict):
        return {}
    if c.get("pref_label"):
        match = c.get("match") or {}
        synonyms = match.get("synonym") or []
        if isinstance(synonyms, str):
            synonyms = [synonyms]
        return {
            "label": str(c.get("pref_label") or "").strip(),
            "source": str(c.get("source") or "").strip() or "unknown",
            "ontology_id": str(match.get("@id") or ""),
            "definition": extract_definition(match) or str(c.get("definition") or ""),
            "synonyms": list(synonyms),
        }
    synonyms = c.get("synonym") or c.get("synonyms") or []
    if isinstance(synonyms, str):
        synonyms = [synonyms]
    return {
        "label": str(c.get("prefLabel") or c.get("label") or "").strip(),
        "source": str(c.get("ontology") or extract_source_from_id(str(c.get("@id") or ""))).strip()
        or "unknown",
        "ontology_id": str(c.get("@id") or c.get("id") or ""),
        "definition": extract_definition(c) or str(c.get("definition") or ""),
        "synonyms": list(synonyms),
    }

def format_candidates(candidates: List[Dict[str, Any]]) -> str:
    lines = []
    for i, raw in enumerate(candidates):
        c = candidate_view(raw)
        head = f'[{i}] "{c["label"]}" — ontology: {c["source"]}'
        if c["ontology_id"]:
            head += f" ({c['ontology_id']})"
        lines.append(head)
        definition = c["definition"] if isinstance(c["definition"], str) else ""
        definition = definition.strip().replace("\n", " ")
        lines.append(f'    definition: {definition[:300] if definition else "not available"}')
        if USE_SYNONYMS and c["synonyms"]:
            syns = [str(s).strip() for s in c["synonyms"][:5] if str(s).strip()]
            if syns:
                lines.append(f"    synonyms: {', '.join(syns)[:200]}")
    return "\n".join(lines)

def format_relations(relations: List[Dict[str, Any]], limit: int = CONTEXT_RELATIONS) -> str:
    """把「这个实体在文中怎么用」写成几行。没有关系时返回 ``none``。"""
    if not relations or limit <= 0:
        return "none"
    lines = []
    for r in relations[:limit]:
        head = str(r.get("head") or "").strip()
        rel = str(r.get("relation") or "").strip()
        tail = str(r.get("tail") or "").strip()
        if not (head and rel and tail):
            continue
        line = f"- {head} --[{rel}]--> {tail}"
        evidence = str(r.get("evidence_sentence") or "").strip().replace("\n", " ")
        if evidence:
            line += f'   (evidence: "{evidence[:120]}")'
        lines.append(line)
    return "\n".join(lines) if lines else "none"

def decision_key(
    name: str,
    entity_type: str,
    description: str = "",
    evidence: str = "",
) -> str:
    """缓存键带上 prompt 版本与模型身份：换提示词或换模型都等于换一把新钥匙。

    ``CACHE_BY_DESCRIPTION`` 打开时还带上归一化后的描述/证据签名，避免同名同类型
    但实际不同义项的实体复用同一个映射。模型只取名字/路径/端点主机，
    **不含端口**（env.sh 每个 array task 的端口都不同）。
    """
    base = f"{str(name).lower().strip()}|{str(entity_type).upper().strip()}"
    tag = f"{DECISION_SIGNATURE}|{model_tag()}"
    if CACHE_BY_DESCRIPTION:
        return f"{base}|{sense_hash(name, entity_type, f'{description} {evidence}')}|{tag}"
    return f"{base}|{tag}"

class DecisionCache:
    """append-only JSONL 判定缓存。

    旧的 ``results.json`` 是「整文件读进来、整文件 json.dump 写回去」：
    3.5k 实体时每次 flush 要重写几 MB，而且 stage2 里 8 个数组任务共用同一个文件，
    后写的直接把先写的覆盖掉。改成每算完一条追加一行，多进程并发写也只是各写各的行。
    """

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or DECISION_CACHE_FILE)
        self._data: Dict[str, Dict[str, Any]] = {}
        self._fh = None
        self.hits = 0
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = row.get("k")
                    value = row.get("v") or {}
                    if not key or not value:
                        continue
                    if (
                        value.get("status") == "unmapped"
                        and value.get("verification_reasoning") == "No search results"
                    ):
                        continue
                    self._data[str(key)] = value
        except OSError as exc:
            logger.warning(f"[DecisionCache] load failed: {exc}")
            return
        logger.info(f"[DecisionCache] {len(self._data)} decisions loaded from {self.path}")

    def get(self, key: str) -> Optional[NormalizationResult]:
        raw = self._data.get(key)
        if raw is None:
            return None
        self.hits += 1
        try:
            return NormalizationResult(**raw)
        except Exception:
            return None

    def put(self, key: str, result: NormalizationResult, context_hash: str = "") -> None:
        payload = result.to_dict()
        self._data[key] = payload
        if self._fh is None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = open(self.path, "a", encoding="utf-8")
            except OSError as exc:
                logger.warning(f"[DecisionCache] cannot open {self.path}: {exc}")
                return
        try:
            self._fh.write(
                json.dumps(
                    {"k": key, "pv": DECISION_SIGNATURE, "ctx": context_hash, "v": payload},
                    ensure_ascii=False,
                )
                + "\n"
            )
            self._fh.flush()
        except OSError as exc:
            logger.warning(f"[DecisionCache] append failed: {exc}")

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def __len__(self) -> int:
        return len(self._data)

def parse_decision(
    payload: Dict[str, Any], n_candidates: int
) -> Tuple[Optional[int], float, str, str]:
    """把模型输出收成 (index, confidence, reason, expansion)。

    index=-1 是模型明确拒绝全部候选；None 表示输出格式坏了（缺字段/越界），
    调用方应当重试，不应将解析失败记为 unmapped。
    """
    if not isinstance(payload, dict):
        return None, 0.0, "unparsable output", ""
    reason = str(payload.get("reason") or payload.get("reasoning") or "").strip()[:200]
    expansion = str(payload.get("expansion") or "").strip()[:120]
    try:
        confidence = float(payload.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = min(1.0, max(0.0, confidence))

    raw_index = payload.get("candidate_index", payload.get("best_index", payload.get("index")))
    if isinstance(raw_index, bool) or raw_index is None:
        return None, confidence, reason or "no candidate_index", expansion
    try:
        index = int(raw_index)
    except (TypeError, ValueError):
        return None, confidence, reason or f"bad candidate_index {raw_index!r}", expansion

    if index == -1:
        return -1, confidence, reason or "rejected all candidates", expansion
    if index < 0 or index >= n_candidates:
        return None, confidence, reason or f"candidate_index out of range: {index}", expansion
    return index, confidence, reason, expansion

class AsyncEntityNormalizer:
    def __init__(
        self,
        bioportal_client: AsyncBioPortalClient = None,
        proxy: str = None,
        llm_factory=None,
        decision_cache_path: str | Path | None = None,
    ):
        self.bioportal_client = bioportal_client or AsyncBioPortalClient(proxy=proxy)
        self._result_cache: Dict[str, NormalizationResult] = {}
        self._llm_verifier = LLMVerifier(llm_factory) if llm_factory else None
        self._use_llm = llm_factory is not None and USE_LLM_VERIFICATION
        self._max_candidates = MAX_CANDIDATES

        self._max_cache_size = 10000

        self._disk_cache: Dict[str, dict] = {}
        self._disk_dirty = 0
        self._load_disk_cache()

        self.decision_failures = 0
        self.decision_attempted = 0
        self._consecutive_failures = 0
        self._abort_reason = ""
        self.search_misses = 0
        self.search_errors = 0
        self._decisions: Optional[DecisionCache] = None
        if self._use_llm:
            self._decisions = DecisionCache(decision_cache_path)
            logger.info(
                "[Normalizer] decide 模式：concurrency=%d retries=%d relations<=%d "
                "synonyms=%s cache=%d",
                DECISION_CONCURRENCY,
                DECISION_RETRIES,
                CONTEXT_RELATIONS if USE_RELATIONS else 0,
                USE_SYNONYMS,
                len(self._decisions),
            )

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

    def _get_cache_key(self, name: str, entity_type: str) -> str:
        return f"{name.lower().strip()}|{entity_type.upper().strip()}|{model_tag()}"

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
        if self._use_llm:
            return await self.normalize_entities_concurrent(entities)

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

    async def normalize_entities_concurrent(
        self,
        entities: List[Dict[str, Any]],
        relations_for=None,
        concurrency: int | None = None,
    ) -> List[Optional[NormalizationResult]]:
        """并发规范化整张实体表。

        与 ``normalize_entities_batch_voting`` 的区别：
          · 先把实体按 (name, type) 去重再判定——同一实体出现在多篇论文里只问一次；
          · 一个实体一个请求，请求之间并发，单次输出只有一条判定（~80 tokens）；
          · 单条失败只重试单条，不牵连别的实体。

        ``relations_for(name, type)`` 返回该实体参与的关系列表（可为 None）。
        """
        results: List[Optional[NormalizationResult]] = [None] * len(entities)
        self.decision_failures = 0
        self.decision_attempted = 0
        self.search_misses = 0
        self.search_errors = 0
        self._consecutive_failures = 0
        self._abort_reason = ""

        slots: Dict[str, Dict[str, Any]] = {}
        for i, e in enumerate(entities):
            name = str(e.get("name") or "").strip()
            etype = normalize_entity_type(e.get("type", ""))
            if not name or etype is None:
                continue
            desc = str(e.get("description") or "")
            evid = str(e.get("evidence_sentence") or "")
            key = decision_key(name, etype, desc, evid)
            slot = slots.get(key)
            if slot is None:
                slots[key] = {
                    "key": key,
                    "name": name,
                    "type": etype,
                    "description": desc,
                    "evidence": evid,
                    "relations": [],
                    "candidates": None,
                    "idx": [i],
                }
            else:
                slot["idx"].append(i)
                if len(desc) > len(slot["description"]):
                    slot["description"] = desc
                if len(evid) > len(slot["evidence"]):
                    slot["evidence"] = evid

        if not slots:
            return results

        pending: List[Dict[str, Any]] = []
        cached_n = 0
        for slot in slots.values():
            hit = self._decisions.get(slot["key"]) if self._decisions else None
            if hit is not None:
                hit.from_cache = True
                cached_n += 1
                for i in slot["idx"]:
                    results[i] = hit
            else:
                pending.append(slot)
        logger.info(
            "[decide] unique=%d cached=%d pending=%d concurrency=%d",
            len(slots),
            cached_n,
            len(pending),
            int(concurrency or DECISION_CONCURRENCY),
        )
        if not pending:
            return results

        concurrency = max(1, int(concurrency or DECISION_CONCURRENCY))
        _llm_url = os.getenv("LLM_BASE_URL", "").lower()
        if ":1234" in _llm_url or "lmstudio" in _llm_url or "lm-studio" in _llm_url:
            local_cap = max(1, int(os.getenv("LOCAL_NORMALIZE_CONCURRENCY", "2") or 2))
            if concurrency > local_cap:
                logger.info(
                    "[decide] LM Studio endpoint detected; concurrency %d -> %d",
                    concurrency,
                    local_cap,
                )
                concurrency = local_cap
        sem = asyncio.Semaphore(concurrency)
        t0 = time.time()

        if relations_for is not None and USE_RELATIONS and CONTEXT_RELATIONS > 0:
            for slot in pending:
                try:
                    slot["relations"] = list(relations_for(slot["name"], slot["type"]) or [])
                except Exception as exc:
                    logger.debug("[decide] relations_for failed for %s: %s", slot["name"], exc)
                    slot["relations"] = []

        async def _search(slot: Dict[str, Any]):
            async with sem:
                try:
                    is_known = getattr(self.bioportal_client, "is_known", None)
                    if callable(is_known) and not is_known(slot["name"]):
                        self.search_misses += 1
                        return slot, None
                    return slot, await self.bioportal_client.search_term(
                        slot["name"], max_results=self._max_candidates * 2
                    )
                except Exception as exc:
                    self.search_errors += 1
                    logger.warning("[decide] search failed for %s: %s", slot["name"], exc)
                    return slot, None

        searched = await asyncio.gather(*(_search(s) for s in pending))
        todo: List[Dict[str, Any]] = []
        for slot, matches in searched:
            if matches is None:
                result = NormalizationResult(
                    normalized_name=slot["name"],
                    status="unmapped",
                    source="none",
                    verification_reasoning="candidate lookup unavailable",
                    match_type="none",
                )
                for i in slot["idx"]:
                    results[i] = result
                continue
            candidates = [
                m
                for m in list(matches or [])[: self._max_candidates]
                if candidate_view(m).get("label")
            ]
            slot["candidates"] = candidates
            if not candidates:
                result = NormalizationResult(
                    normalized_name=slot["name"],
                    status="unmapped",
                    source="none",
                    verification_reasoning=EMPTY_CANDIDATES_REASON,
                    match_type="none",
                )
                self._store_decision(slot, result)
                for i in slot["idx"]:
                    results[i] = result
                continue
            todo.append(slot)

        if not todo:
            return results

        if not self._use_llm or self._llm_verifier is None:
            raise RuntimeError(
                "decide-mode normalization requires an LLM judge; "
                "check the decision cache and the normalization config."
            )

        total = len(todo)
        self.decision_attempted = total
        step = max(1, total // 20)
        done = 0
        mapped = 0

        async def _one(slot: Dict[str, Any]):
            nonlocal done, mapped
            async with sem:
                result, cacheable = await self._decide_one(slot)
            if not cacheable:
                self.decision_failures += 1
            if cacheable:
                self._store_decision(slot, result)
            if result.status == "mapped":
                mapped += 1
            done += 1
            if done % step == 0 or done == total:
                elapsed = max(1e-6, time.time() - t0)
                logger.info(
                    "[decide] %d/%d mapped=%d %.1f/s elapsed=%.0fs",
                    done,
                    total,
                    mapped,
                    done / elapsed,
                    time.time() - t0,
                )
            return slot, result

        for slot, result in await asyncio.gather(*(_one(s) for s in todo)):
            for i in slot["idx"]:
                results[i] = result

        logger.info(
            "[decide] done in %.1fs (unique=%d, llm_calls=%d, mapped=%d)",
            time.time() - t0,
            len(slots),
            total,
            mapped,
        )
        return results

    def _store_decision(self, slot: Dict[str, Any], result: NormalizationResult) -> None:
        if self._decisions is None:
            return
        context_hash = ""
        if slot.get("relations"):
            context_hash = hashlib.sha1(
                format_relations(slot["relations"]).encode("utf-8")
            ).hexdigest()[:12]
        self._decisions.put(slot["key"], result, context_hash)

    def _build_decision_prompt(self, slot: Dict[str, Any]) -> str:
        relations = format_relations(slot.get("relations") or [])
        return DECISION_USER_TEMPLATE.format(
            name=str(slot["name"])[:200],
            etype=slot["type"],
            description=(slot.get("description") or "not available")[:400],
            evidence=(slot.get("evidence") or "not available")[:400],
            relations=relations,
            candidates=format_candidates(slot["candidates"]),
            last_index=len(slot["candidates"]) - 1,
        )

    def _result_from_decision(
        self,
        slot: Dict[str, Any],
        index: int,
        confidence: float,
        reason: str,
        expansion: str,
    ) -> NormalizationResult:
        note = reason.strip()
        if index < 0 or index >= len(slot["candidates"]):
            return NormalizationResult(
                normalized_name=slot["name"],
                status="unmapped",
                source="none",
                confidence=confidence,
                verification_reasoning=note or f"rejected all {len(slot['candidates'])} candidates",
                match_type="none",
                expansion=expansion,
            )
        raw = slot["candidates"][index]
        view = candidate_view(raw)
        raw_cui = raw.get("cui") or (raw.get("match") or {}).get("cui") or ""
        if isinstance(raw_cui, (list, tuple)):
            raw_cui = next((str(x).strip() for x in raw_cui if str(x).strip()), "")
        cui = str(raw_cui or "").strip()
        return NormalizationResult(
            normalized_name=view.get("label") or slot["name"],
            status="mapped",
            source=view.get("source") if view.get("source") != "unknown" else "BioPortal",
            ontology_id=view.get("ontology_id") or "",
            cui=cui,
            confidence=confidence,
            matched_term=slot["name"],
            verification_reasoning=note,
            match_type="llm-decide",
            expansion=expansion,
        )

    @property
    def abort_reason(self) -> str:
        """连续失败导致的中止原因；空串表示正常。"""
        return self._abort_reason

    async def _decide_one(self, slot: Dict[str, Any]) -> Tuple[NormalizationResult, bool]:
        """返回 (结果, 是否可写缓存)。异常不往外抛，只降级成 unmapped。"""
        if self._abort_reason:
            return (
                NormalizationResult(
                    normalized_name=slot["name"],
                    status="unmapped",
                    source="none",
                    verification_reasoning=f"aborted: {self._abort_reason}",
                    match_type="none",
                ),
                False,
            )
        prompt = self._build_decision_prompt(slot)
        last_error = ""
        llm = self._llm_verifier._get_llm() if self._llm_verifier else None
        if llm is None:
            return (
                NormalizationResult(
                    normalized_name=slot["name"],
                    status="unmapped",
                    source="none",
                    verification_reasoning="LLM not available",
                    match_type="none",
                ),
                False,
            )
        usage_total = {"prompt": 0, "completion": 0, "total": 0, "calls": 0,
                       "estimated_calls": 0}
        for attempt in range(DECISION_RETRIES + 1):
            try:
                with usage_scope() as attempt_usage:
                    response = await llm.ainvoke(
                        [
                            SystemMessage(content=DECISION_SYSTEM_PROMPT),
                            HumanMessage(content=prompt),
                        ]
                    )
                for _key in usage_total:
                    usage_total[_key] += int(attempt_usage.get(_key, 0) or 0)
                content = getattr(response, "content", "") or ""
                if isinstance(content, list):
                    content = "".join(
                        str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content
                    )
                payload = extract_json_object(str(content))
                if not payload:
                    last_error = "no JSON in response"
                    if attempt < DECISION_RETRIES:
                        continue
                    break
                index, confidence, reason, expansion = parse_decision(
                    payload, len(slot["candidates"])
                )
                if index is None:
                    last_error = f"invalid decision: {reason}"
                    if attempt < DECISION_RETRIES:
                        continue
                    break
                result = self._result_from_decision(slot, index, confidence, reason, expansion)
                result.tokens = dict(usage_total)
                self._consecutive_failures = 0
                return result, True
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < DECISION_RETRIES:
                    await asyncio.sleep(min(2**attempt, 8))
        self._consecutive_failures += 1
        if not self._abort_reason and self._consecutive_failures >= DECISION_ABORT_AFTER:
            self._abort_reason = (
                f"连续 {self._consecutive_failures} 次判定失败（最后一次：{last_error}）；"
                "判定服务不可用时不再逐条重试"
            )
            logger.error("[decide] %s", self._abort_reason)
        logger.warning("[decide] %s 放弃判定：%s", slot["name"], last_error)
        return (
            NormalizationResult(
                normalized_name=slot["name"],
                status="unmapped",
                source="none",
                verification_reasoning=f"llm-error: {last_error}",
                match_type="none",
                tokens=dict(usage_total),
            ),
            False,
        )

    @property
    def decision_cache_size(self) -> int:
        return len(self._decisions) if self._decisions is not None else 0

    async def close(self):
        if self._decisions is not None:
            self._decisions.close()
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
            io.metadata["normalization"] = "disabled"
            io.metadata["normalization_reason"] = "BioPortal API key not configured"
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

        if getattr(self.normalizer, "_use_llm", False):
            pbar = make_progress("Normalization", len(entity_dicts), "entity")
            try:
                flat = await self.normalizer.normalize_entities_concurrent(entity_dicts)
            except Exception as e:
                logger.warning(f"[{self.name}] concurrent normalization failed: {e}")
                flat = [None] * len(entity_dicts)
            if pbar is not None:
                pbar.update(len(entity_dicts))
                pbar.close()
            return self._apply_results(entities, flat)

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

        return self._apply_results(entities, flat)

    def _apply_results(self, entities: List[Any], flat: List[Any]) -> List[Any]:
        """Write per-item decisions back to KGEntity."""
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
                            logger.debug(
                                f"[{self.name}] Entity '{entity.name}' 已罚过，跳过重复惩罚"
                                f"（confidence={entity.quality.confidence:.3f}）"
                            )
                        elif self.unmapped_penalty < 1.0:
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
