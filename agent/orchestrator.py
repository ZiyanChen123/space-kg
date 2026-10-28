import os
import sys
import json
import time
import logging
import asyncio
from pathlib import Path
from typing import Dict, List, Any, Optional, Type, TYPE_CHECKING

from dotenv import load_dotenv, find_dotenv

from .data_types import (
    IntermediateOutput,
    KGEntity,
    BinaryRelation,
    Hyperedge,
    QualityScore,
    PIPELINE_VERSION,
    code_revision,
)
from .config import PipelineConfig
from .logging_utils import silence_noisy_libs
from .core.resolution import ConflictResolutionAgent
from .core.verdict_cache import get_verdict_cache
from src.kgstore import SQLiteKGStore, is_db_path, load_kg

if TYPE_CHECKING:
    from .base_agent import BaseAgent as BaseAgentType

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

silence_noisy_libs()

logger = logging.getLogger(__name__)
load_dotenv(find_dotenv())

_AGENT_REGISTRY: Dict[str, Type["BaseAgentType"]] = {}
_registry_initialized = False


def _ensure_registry():
    global _registry_initialized
    if _registry_initialized:
        return
    try:
        from .core.ingestion import IngestionAgent
        from .core.chunking import ChunkerAgent
        from .core.summarizer import SummarizerAgent
        from .core.annotator import AnnotatorAgent
        from .core.extraction import EntityExtractionAgent
        from .core.normalization import NormalizationAgent
        from .core.relations import RelationExtractionAgent
        from .core.schema import SchemaAlignmentAgent
        from .core.evaluation import EvaluatorAgent
        from .core.dedup import DedupAgent
        from .core.neo4j import Neo4jImportAgent
        from .core.resolution import ConflictResolutionAgent

        _AGENT_REGISTRY.update(
            {
                "ingestion": IngestionAgent,
                "chunker": ChunkerAgent,
                "summarizer": SummarizerAgent,
                "annotator": AnnotatorAgent,
                "entity_extraction": EntityExtractionAgent,
                "normalization": NormalizationAgent,
                "relation_extraction": RelationExtractionAgent,
                "schema_alignment": SchemaAlignmentAgent,
                "evaluator": EvaluatorAgent,
                "dedup": DedupAgent,
                "neo4j_import": Neo4jImportAgent,
                "conflict_resolution": ConflictResolutionAgent,
            }
        )
        _registry_initialized = True
    except ImportError as e:
        logger.error(f"Failed to import agents: {e}")
        raise


class KGOrchestrator:
    def __init__(
        self,
        kg_global_path: str = None,
        strict_mode: bool = True,
    ):
        from .llm_factory import LLMFactory

        self.config = PipelineConfig()
        self.llm_factory = LLMFactory()
        self.agents: Dict[str, Any] = {}
        self.agent_sequence: List[str] = []

        if kg_global_path is None:
            kg_global_path = os.getenv("KG_GLOBAL_PATH") or str(self.config.path("final_kg"))
        self.kg_global_path = Path(kg_global_path)
        self._global_kg: Dict[str, Any] = {
            "knowledge_nodes": [],
            "binary_relations": [],
            "hyperedges": [],
        }
        self._global_kg_loaded = False

        self._total_runs = 0
        self._total_time = 0.0
        self._pipeline_failures = 0
        self._pipeline_failure_threshold = 3

        self.max_iterations = self.config.quality_scoring.get("max_retries", 2)
        self.high_threshold = self.config.evaluator.get("high_threshold", 0.6)

        self._strict_mode = strict_mode

        self._no_summarizer = False
        self._no_annotator = False

        # 不在这里构造智能体：构造 DedupAgent 会读取整个
        # cache/embeddings/embeddings.json，而「只命中单篇缓存」的重建场景
        # （100 篇 × 每篇一个 orchestrator）根本用不到任何智能体。
        # 真正需要时由 _ensure_agents() 构造，见 run_pipeline / _run_global_dedup。
        logger.info(
            f"KGOrchestrator initialized: global_kg={self.kg_global_path}, "
            f"strict_mode={self._strict_mode}（智能体按需构造）"
        )

    def _ensure_agents(self) -> None:
        """按需构造智能体集合（幂等）。"""
        if not self.agents:
            self._init_agents()

    def _load_global_kg(self):
        if self.kg_global_path.exists():
            try:
                self._global_kg = load_kg(self.kg_global_path)
                self._global_kg_loaded = True
            except Exception as e:
                logger.warning(f"Failed to load global KG: {e}")
                self._global_kg = {
                    "knowledge_nodes": [],
                    "binary_relations": [],
                    "hyperedges": [],
                }
                self._global_kg_loaded = True
        else:
            self._global_kg = {
                "knowledge_nodes": [],
                "binary_relations": [],
                "hyperedges": [],
            }
            self._global_kg_loaded = True

    async def _save_global_kg(self):
        self.kg_global_path.parent.mkdir(parents=True, exist_ok=True)
        # 记录构建溯源信息：cache_suffix 决定分块/摘要缓存的文件名
        # (data/processed/chunks/{stem}{_suffix}_chunks.json)，此前从未写入 KG，
        # 导致同一篇文档在 12 个消融配置下的多份缓存无法区分，原文回溯失效。
        self._stamp_global_metadata()
        try:
            if is_db_path(self.kg_global_path):
                with SQLiteKGStore(self.kg_global_path) as store:
                    store.replace_all(self._global_kg)
            else:
                with open(self.kg_global_path, "w", encoding="utf-8") as f:
                    json.dump(self._global_kg, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save global KG: {e}")

    def _stamp_global_metadata(self) -> None:
        """把构建配置写入全局 KG 的 metadata（供原文回溯定位缓存文件）。

        同时写 ``metadata.properties``：打开文件即可判断它是哪版代码、用什么方式产出的
        （``rebuild_source`` 区分"逐篇抽取"与"从逐篇缓存重建"）。全部用 setdefault，
        因为 ``_run_global_dedup`` 是在**另一个** orchestrator 上跑的，先写下的值不能被抹掉。
        """
        from datetime import datetime

        metadata = self._global_kg.setdefault("metadata", {})
        cache_suffix = os.environ.get("CACHE_SUFFIX", "") or ""
        # 不能直接赋值：_run_global_dedup 在**另一个** orchestrator 上跑，那里
        # CACHE_SUFFIX 未必设过，直接写会把批处理路径（pipeline.py）先写好的真实
        # 后缀抹成空串 —— 下游分块回溯就只能靠猜，忠实度核验会对错原文块。
        if cache_suffix and not metadata.get("cache_suffix"):
            metadata["cache_suffix"] = cache_suffix
        metadata.setdefault("cache_suffix", "")
        from .data_types import PROVENANCE_SCHEMA_VERSION

        metadata["provenance_schema"] = PROVENANCE_SCHEMA_VERSION

        properties = metadata.setdefault("properties", {})
        properties.setdefault("pipeline_version", PIPELINE_VERSION)
        properties.setdefault("code_revision", code_revision())
        properties.setdefault("built_at", datetime.now().isoformat(timespec="seconds"))
        properties.setdefault("rebuild_source", "per_paper_extraction")
        if cache_suffix:
            properties.setdefault("cache_suffix", cache_suffix)

        try:
            from .config import PipelineConfig

            cfg = PipelineConfig()
            metadata.setdefault("chunk_size", cfg.get_nested("chunking.chunk_size"))
            metadata.setdefault("min_chunk_size", cfg.get_nested("chunking.min_chunk_size"))
        except Exception:
            pass
        metadata.setdefault("global_kg_path", str(self.kg_global_path))
        metadata.setdefault("built_at", datetime.now().isoformat(timespec="seconds"))

    #: Metadata keys produced by the ingestion stage. These are what the ingestion
    #: cache stores; the run-control keys (mode, ablation flags, ...) are owned by
    #: run_pipeline and must never be restored from a cache file.
    _DOCUMENT_METADATA_KEYS = (
        "input_path",
        "text_length",
        "file_type",
        "llm_metadata",
        "llm_doi",
        "title",
        "authors",
        "journal",
        "pub_date",
        "doi",
        "abstract",
    )

    def _get_stage_files(self, stem: str) -> Dict[str, Path]:
        cache_suffix = os.environ.get("CACHE_SUFFIX", "")
        suffix = f"_{cache_suffix}" if cache_suffix else ""
        return {
            "ingested": self.config.path("processed_ingested") / f"{stem}_ingested.json",
            "chunks": self.config.path("processed_chunks") / f"{stem}{suffix}_chunks.json",
            "summaries": self.config.path("processed_summaries") / f"{stem}{suffix}_summaries.json",
            "entities": self.config.path("processed_entities") / f"{stem}{suffix}_entities.json",
            "normalized": self.config.path("processed_normalized")
            / f"{stem}{suffix}_entities_normalized.json",
            "annotated": self.config.path("processed_annotated") / f"{stem}{suffix}_annotated.json",
            "binary_relations": self.config.path("processed_binary")
            / f"{stem}{suffix}_binary.json",
            "hyperedges": self.config.path("processed_hyper") / f"{stem}{suffix}_hyper.json",
            "kg": self.config.path("final") / f"{stem}{suffix}_kg.json",
        }

    def _save_stage_result(self, file_path: Path, data: Dict):
        if not data:
            logger.warning(f"[Orchestrator] Skipping save of empty data to {file_path}")
            return

        if "chunks" in data and not data["chunks"]:
            logger.warning(f"[Orchestrator] Skipping save of empty chunks to {file_path}")
            return

        if "entities" in data and not data["entities"]:
            logger.warning(f"[Orchestrator] Skipping save of empty entities to {file_path}")
            return

        file_path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(data)
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save stage result to {file_path}: {e}")

    def _load_stage_result(self, file_path: Path, stage_name: str, io: IntermediateOutput) -> bool:
        if not file_path.exists():
            return False

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if stage_name == "chunks":
                io.segments = data.get("chunks", [])
                threshold = self.config.relevance_threshold
                io.relevant_segments = [
                    s for s in io.segments if s.get("relevance_score", 0) > threshold
                ]
                return True

            elif stage_name == "ingested":
                io.raw_text = data.get("raw_text", "")
                for key, value in (data.get("metadata") or {}).items():
                    if key in self._DOCUMENT_METADATA_KEYS:
                        io.metadata[key] = value
                return True

            elif stage_name == "summaries":
                io.summaries = data.get("summaries", [])
                return True

            elif stage_name == "annotated_segments":
                io.annotated_segments = data.get("annotated_segments", [])
                return True

            elif stage_name == "entities":
                entities = data.get("entities", [])
                io.entities = []
                for e in entities:
                    if isinstance(e, dict):
                        kg_e = KGEntity.from_dict(e)
                        kg_e.quality = self._quality_from_dict(e, "EntityExtractionAgent")
                        io.entities.append(kg_e)
                return True

            elif stage_name == "normalized":
                entities = data.get("entities", [])
                io.normalized_entities = []
                for e in entities:
                    if isinstance(e, dict):
                        kg_e = KGEntity.from_dict(e)
                        kg_e.quality = self._quality_from_dict(e, "NormalizationAgent")
                        io.normalized_entities.append(kg_e)
                return True

            elif stage_name == "binary_relations":
                binary_data = data.get("binary_relations", [])
                io.binary_relations = []
                for b in binary_data:
                    if isinstance(b, dict):
                        io.binary_relations.append(BinaryRelation.from_dict(b))
                    else:
                        io.binary_relations.append(b)
                return True

            elif stage_name == "hyperedges":
                hyper_data = data.get("hyperedges", [])
                io.hyperedges = []
                for h in hyper_data:
                    if isinstance(h, dict):
                        io.hyperedges.append(Hyperedge.from_dict(h))
                    else:
                        io.hyperedges.append(h)
                return True

            return False
        except Exception as e:
            logger.warning(f"Failed to load {stage_name} from {file_path}: {e}")
            return False

    @staticmethod
    def _quality_from_dict(entry: Dict, default_source: str) -> QualityScore:
        """Rebuild a QualityScore from a cached entity dict.

        The serialised form stores quality under ``quality`` (with the has_* flags)
        and mirrors the three scores at the top level. Reading the top level only
        lost the flags, so every cache-loaded entity looked "incomplete" and the
        evaluator re-scored all of them with an LLM call on each rerun.
        """
        nested = entry.get("quality") or {}
        return QualityScore(
            confidence=nested.get("confidence", entry.get("confidence", 0.0)),
            clarity=nested.get("clarity", entry.get("clarity", 0.0)),
            relevance=nested.get("relevance", entry.get("relevance", 0.0)),
            source=nested.get("source") or default_source,
            has_confidence=bool(nested.get("has_confidence", entry.get("confidence") is not None)),
            has_clarity=bool(nested.get("has_clarity", entry.get("clarity") is not None)),
            has_relevance=bool(nested.get("has_relevance", entry.get("relevance") is not None)),
        )

    def _is_cache_valid(self, cache_file: Path, min_entries: int = 1) -> bool:
        if not cache_file.exists():
            return False
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 关系阶段缓存单独判断：空列表也是合法结果（这篇论文确实没有抽到关系），
            # 文件可能只有几十字节，所以**不能**走下面的体积下限与条目数判断，
            # 否则这些论文每次重跑都会重抽一遍。
            if "binary_relations" in data or "hyperedges" in data:
                return True

            if cache_file.stat().st_size < 100:
                return False

            if "chunks" in data:
                chunks = data.get("chunks", [])
                if len(chunks) < min_entries:
                    return False
                for c in chunks:
                    if not c.get("text") and not c.get("content"):
                        return False
                return True

            if "annotated_segments" in data:
                annotated = data.get("annotated_segments", [])
                if len(annotated) < min_entries:
                    return False
                for segment in annotated:
                    if not segment.get("text") and not segment.get("content"):
                        return False
                return True

            if "raw_text" in data:
                return len(data.get("raw_text") or "") >= 10

            if "summaries" in data:
                summaries = data.get("summaries", [])
                if len(summaries) < min_entries:
                    return False
                for s in summaries:
                    if not s.get("summary"):
                        return False
                return True

            if "entities" in data:
                entities = data.get("entities", [])
                if len(entities) < min_entries:
                    return False
                return True

            if "knowledge_nodes" in data:
                has_nodes = len(data.get("knowledge_nodes", [])) > 0
                has_binary = len(data.get("binary_relations", [])) > 0
                has_hyper = len(data.get("hyperedges", [])) > 0
                if has_nodes or has_binary or has_hyper:
                    return True
                return False

            return False
        except Exception:
            return False

    def _init_agents(self):
        _ensure_registry()

        no_summarizer = getattr(self, "_no_summarizer", False)
        no_annotator = getattr(self, "_no_annotator", False)

        self._single_paper_agents = [
            "ingestion",
            "chunker",
            "entity_extraction",
            "normalization",
            "relation_extraction",
            "schema_alignment",
            "evaluator",
        ]

        failed_agents = []

        if not no_annotator and self.config.is_annotator_enabled():
            pre_annotator = self._create_agent("annotator", position="pre_extraction")
            if pre_annotator is not None:
                self.agents["annotator_pre"] = pre_annotator
                self.agent_sequence.append("annotator_pre")
            else:
                logger.warning("[Orchestrator] Pre-annotator creation failed")

            post_annotator = self._create_agent("annotator", position="post_extraction")
            if post_annotator is not None:
                self.agents["annotator_post"] = post_annotator
                self.agent_sequence.append("annotator_post")
            else:
                logger.warning("[Orchestrator] Post-annotator creation failed")
        else:
            logger.info("[Orchestrator] Annotator disabled by ablation flag or config")

        if not no_summarizer and self.config.is_summarizer_enabled():
            summarizer = self._create_agent("summarizer")
            if summarizer is not None:
                self.agents["summarizer"] = summarizer
                self.agent_sequence.append("summarizer")
            else:
                logger.warning("[Orchestrator] Summarizer creation failed")
                failed_agents.append("summarizer")
        else:
            logger.info("[Orchestrator] Summarizer disabled by ablation flag or config")

        for name in self._single_paper_agents:
            if name == "summarizer":
                continue
            if self.config.is_agent_enabled(name):
                agent = self._create_agent(name)
                if agent is not None:
                    self.agents[name] = agent
                    self.agent_sequence.append(name)
                else:
                    failed_agents.append(name)
                    logger.error(f"[Orchestrator] Failed to create agent: {name}")

        # 关键Agent检查：仅当启用且未创建成功时才报错
        critical_agents = ["entity_extraction", "relation_extraction", "evaluator"]
        for critical in critical_agents:
            if self.config.is_agent_enabled(critical) and critical not in self.agents:
                raise RuntimeError(
                    f"Critical agent '{critical}' failed to initialize. "
                    f"Check logs for details. Aborting."
                )

        if self.config.is_agent_enabled("dedup"):
            dedup_agent = self._create_agent("dedup")
            if dedup_agent is not None:
                self.agents["dedup"] = dedup_agent
            else:
                logger.warning("[Orchestrator] Dedup agent disabled due to creation failure")

        if failed_agents:
            logger.warning(f"[Orchestrator] Some non-critical agents failed: {failed_agents}")

    def _create_agent(self, name: str, position: str = None) -> Optional["BaseAgentType"]:
        cls = _AGENT_REGISTRY.get(name)
        if cls is None:
            return None
        ac = self.config.agent_chain.get(name, {})

        agent_cfg = {
            "model": ac.get("model"),
            "temperature": ac.get("temperature", 0.0),
            "timeout": self.config.get_llm_timeout(),
            "chunk_timeout": self.config.get_chunk_timeout(),
        }

        if name == "ingestion":
            agent_cfg["extract_llm_metadata"] = self.config._cfg.get("ingestion", {}).get(
                "llm_metadata", True
            )

        if name == "annotator":
            if position == "pre_extraction":
                agent_cfg["mode"] = "pre_extraction"
                agent_cfg["enable_pubtator"] = self.config._cfg.get("pubtator", {}).get(
                    "enable", True
                )
                agent_cfg["enable_bioportal"] = self.config._cfg.get("bioportal", {}).get(
                    "enable", True
                )
                agent_cfg["pubtator_proxy"] = self.config._cfg.get("pubtator", {}).get("proxy")
                agent_cfg["bioportal_proxy"] = self.config._cfg.get("bioportal", {}).get("proxy")
                agent_cfg["bioportal_api_key"] = self.config._cfg.get("bioportal", {}).get(
                    "api_key"
                )
                agent_cfg["max_concurrent_requests"] = 3
                agent_cfg["api_timeout"] = 30.0
            elif position == "post_extraction":
                agent_cfg["mode"] = "post_extraction"
                agent_cfg["enable_pubtator"] = False
                agent_cfg["enable_bioportal"] = False
                agent_cfg["max_entities_for_tagging"] = 100
            else:
                agent_cfg["mode"] = "pre_extraction"
            return cls(self.llm_factory, agent_cfg)

        if name == "evaluator":
            agent_cfg["high_threshold"] = ac.get("high_threshold", 0.6)
            agent_cfg["medium_threshold"] = ac.get("medium_threshold", 0.35)
            agent_cfg["max_correction_attempts"] = ac.get("max_correction_attempts", 2)
            agent_cfg["max_concurrent"] = ac.get("max_concurrent", 4)
            agent_cfg["signal_weights"] = ac.get(
                "signal_weights",
                {
                    "llm": 0.40,
                    "evidence": 0.25,
                    "type_match": 0.20,
                    "relation_clarity": 0.15,
                },
            )

        elif name == "dedup":
            agent_cfg["kg_global_path"] = str(self.kg_global_path)
            dd_cfg = self.config.deduplication
            agent_cfg["entity_similarity_threshold"] = dd_cfg.get(
                "entity_similarity_threshold", 0.9
            )
            agent_cfg["binary_similarity_threshold"] = dd_cfg.get(
                "binary_similarity_threshold", 0.85
            )
            agent_cfg["hyperedge_similarity_threshold"] = dd_cfg.get(
                "hyperedge_similarity_threshold", 0.85
            )
            agent_cfg["use_embedding"] = dd_cfg.get("use_embedding", True)
            agent_cfg["embedding_model"] = dd_cfg.get("embedding_model", "BAAI/bge-m3")
            agent_cfg["max_candidates"] = dd_cfg.get("max_candidates", 200)
            agent_cfg["max_embedding_candidates"] = dd_cfg.get("max_embedding_candidates", 20000)
            agent_cfg["entity_max_group_size"] = dd_cfg.get("entity_max_group_size", 30)
            agent_cfg["binary_max_group_size"] = dd_cfg.get("binary_max_group_size", 30)
            agent_cfg["hyperedge_max_group_size"] = dd_cfg.get("hyperedge_max_group_size", 30)
            agent_cfg["use_global_conflict_resolution"] = dd_cfg.get(
                "use_global_conflict_resolution", True
            )

        elif name == "entity_extraction":
            ee_cfg = self.config.entity_extraction
            agent_cfg["max_retries_per_chunk"] = ee_cfg.get("max_retries_per_chunk", 3)
            agent_cfg["chunk_quality_threshold"] = ee_cfg.get("chunk_quality_threshold", 0.5)
            agent_cfg["max_chunks"] = ee_cfg.get("max_chunks", 50)
            agent_cfg["max_concurrent_chunks"] = ee_cfg.get("max_concurrent_chunks", 4)
            agent_cfg["temperature"] = ee_cfg.get("temperature", 0.0)
            agent_cfg["chunk_timeout"] = ee_cfg.get("chunk_timeout", 900.0)

        elif name == "relation_extraction":
            re_cfg = self.config.relation_extraction
            agent_cfg["max_retries_per_chunk"] = re_cfg.get("max_retries_per_chunk", 3)
            agent_cfg["chunk_quality_threshold"] = re_cfg.get("chunk_quality_threshold", 0.5)
            agent_cfg["max_chunks"] = re_cfg.get("max_chunks", 30)
            agent_cfg["max_concurrent_chunks"] = re_cfg.get("max_concurrent_chunks", 4)
            agent_cfg["min_evidence_words"] = re_cfg.get("min_evidence_words", 3)
            agent_cfg["min_desc_words"] = re_cfg.get("min_desc_words", 5)
            agent_cfg["max_entities_in_context"] = re_cfg.get("max_entities_in_context", 80)
            agent_cfg["temperature"] = re_cfg.get("temperature", 0.0)
            agent_cfg["chunk_timeout"] = re_cfg.get("chunk_timeout", 900.0)

        elif name == "normalization":
            norm_cfg = self.config.normalization
            agent_cfg["use_llm_verification"] = norm_cfg.get("use_llm_verification", True)
            agent_cfg["max_candidates"] = norm_cfg.get("max_candidates", 5)
            agent_cfg["batch_size"] = norm_cfg.get("batch_size", 5)
            agent_cfg["batch_concurrency"] = norm_cfg.get("batch_concurrency", 3)
            agent_cfg["max_concurrent"] = norm_cfg.get("max_concurrent", 5)

        elif name == "chunker":
            chunk_cfg = self.config.chunking
            agent_cfg["chunk_size"] = chunk_cfg.get("chunk_size", 3000)
            agent_cfg["min_chunk_size"] = chunk_cfg.get("min_chunk_size", 200)
            agent_cfg["relevance_threshold"] = self.config.relevance_threshold
            agent_cfg["batch_size"] = chunk_cfg.get("batch_size", 5)
            agent_cfg["max_batches"] = 20
            agent_cfg["temperature"] = chunk_cfg.get("temperature", 0.1)
            agent_cfg["max_concurrent_batches"] = chunk_cfg.get("max_concurrent_batches", 1)

        elif name == "summarizer":
            summarizer_cfg = self.config.agent_chain.get("summarizer", {})
            agent_cfg["enabled"] = summarizer_cfg.get("enabled", True)
            agent_cfg["max_summary_length"] = summarizer_cfg.get("max_summary_length", 150)
            agent_cfg["batch_size"] = summarizer_cfg.get("batch_size", 5)
            agent_cfg["max_segments"] = summarizer_cfg.get("max_segments", 30)
            agent_cfg["temperature"] = summarizer_cfg.get("temperature", 0.1)
            agent_cfg["max_concurrent_batches"] = summarizer_cfg.get("max_concurrent_batches", 1)
            agent_cfg["split_enabled"] = summarizer_cfg.get("split_enabled", True)

        try:
            return cls(self.llm_factory, agent_cfg)
        except Exception as e:
            logger.error(f"Failed to create {name}: {e}")
            return None

    async def _run_global_dedup(
        self, no_conflict: bool = False, conflict_mode: Optional[str] = None
    ) -> Dict:
        """全局去重 + 冲突消解。

        ``conflict_mode`` 控制**全局冲突消解**这一档：``skip`` 不做、``deterministic``
        用置信度差规则（不过 LLM）、``llm`` 问模型（判定结果按组内容落盘缓存，见
        ``agent/core/verdict_cache.py``）。``no_conflict=True`` 是旧的二值写法，等价于
        ``skip``，保留是为了不改变既有调用方的行为。
        """
        mode = conflict_mode or ("skip" if no_conflict else "llm")
        if mode not in ("skip", "deterministic", "llm"):
            raise ValueError(f"未知的 conflict_mode: {mode!r}（应为 skip/deterministic/llm）")

        logger.info(f"Running global deduplication... (conflict_mode={mode})")
        self._ensure_agents()
        dedup_agent = self.agents.get("dedup")
        if dedup_agent is None:
            logger.warning("DedupAgent not available, skipping global deduplication")
            return {}

        verdict_cache = get_verdict_cache()
        verdict_cache.reset_stats()

        io = IntermediateOutput()

        entities = self._global_kg.get("knowledge_nodes", [])
        io.entities = [KGEntity.from_dict(e) if isinstance(e, dict) else e for e in entities]

        binary = self._global_kg.get("binary_relations", [])
        io.binary_relations = [
            BinaryRelation.from_dict(b) if isinstance(b, dict) else b for b in binary
        ]

        hyper = self._global_kg.get("hyperedges", [])
        io.hyperedges = [Hyperedge.from_dict(h) if isinstance(h, dict) else h for h in hyper]

        result = await dedup_agent.process(io, no_conflict=True)

        merged_nodes = result.normalized_entities or result.entities
        if merged_nodes is not None:
            self._global_kg["knowledge_nodes"] = [
                e.to_dict() if hasattr(e, "to_dict") else e for e in merged_nodes
            ]

        binary_result = (
            result.final_binary or result.aligned_binary or result.binary_relations or []
        )
        self._global_kg["binary_relations"] = [
            b.to_dict() if hasattr(b, "to_dict") else b for b in binary_result
        ]

        hyper_result = (
            result.final_hyperedges or result.aligned_hyperedges or result.hyperedges or []
        )
        self._global_kg["hyperedges"] = [
            h.to_dict() if hasattr(h, "to_dict") else h for h in hyper_result
        ]

        self._global_kg["deduplication_map"] = result.deduplication_map or {}

        dedup_stats = dict(result.metadata.get("dedup_stats") or {})
        global_metadata = self._global_kg.setdefault("metadata", {})
        global_metadata["global_deduplication"] = {
            "merge_map_size": len(result.deduplication_map or {}),
            **{k: v for k, v in dedup_stats.items() if isinstance(v, (int, float))},
        }

        if mode != "skip":
            use_llm = mode == "llm"
            logger.info(
                f"[Orchestrator] Running standalone global conflict resolution "
                f"(use_llm={use_llm}) on merged KG..."
            )
            binary_list = self._global_kg.get("binary_relations", [])
            if binary_list:
                try:
                    binary_objs = [
                        BinaryRelation.from_dict(b) if isinstance(b, dict) else b
                        for b in binary_list
                    ]
                    resolved = await ConflictResolutionAgent.resolve_globally(
                        binary_objs, self.llm_factory, use_llm=use_llm
                    )
                    self._global_kg["binary_relations"] = [b.to_dict() for b in resolved]
                except Exception as e:
                    logger.warning(
                        f"[Orchestrator] Global conflict resolution for binary failed: {e}"
                    )

            hyper_list = self._global_kg.get("hyperedges", [])
            if hyper_list:
                try:
                    hyper_objs = [
                        Hyperedge.from_dict(h) if isinstance(h, dict) else h for h in hyper_list
                    ]
                    resolved = await ConflictResolutionAgent.resolve_hyperedges_globally(
                        hyper_objs, self.llm_factory, use_llm=use_llm
                    )
                    self._global_kg["hyperedges"] = [h.to_dict() for h in resolved]
                except Exception as e:
                    logger.warning(
                        f"[Orchestrator] Global conflict resolution for hyperedges failed: {e}"
                    )

        verdict_cache.save()
        metadata = self._global_kg.setdefault("metadata", {})
        properties = metadata.setdefault("properties", {})
        properties["conflict_stage"] = {"mode": mode}
        properties["llm_verdicts"] = verdict_cache.stats()
        logger.info(
            f"[Orchestrator] 判定缓存: LLM 调用 {verdict_cache.misses} 次"
            f"（{verdict_cache.calls_by_kind}），命中 {verdict_cache.hits} 次"
        )

        await self._save_global_kg()
        return result.deduplication_map

    def assert_embeddings_ready(self) -> None:
        """拼装前硬校验：去重必须能真跑 embedding（不可用则抛错，禁止静默降级）。"""
        self._ensure_agents()
        dedup_agent = self.agents.get("dedup")
        if dedup_agent is None:
            raise RuntimeError(
                "DedupAgent 不可用（agent.chain.dedup.enabled=false？），无法保证拼装口径"
            )
        dedup_agent.assert_embeddings_ready()

    def _build_result(self, io: IntermediateOutput) -> Dict:
        entities = io.normalized_entities or io.entities
        binary = io.final_binary or io.aligned_binary or io.binary_relations
        hyper = io.final_hyperedges or io.aligned_hyperedges or io.hyperedges

        if not entities and not binary and not hyper and not io.metadata.get("skipped", False):
            raise RuntimeError(
                f"Empty result for {io.source_file}: no entities, binary relations, or hyperedges extracted"
            )

        result = {
            "source_file": io.source_file,
            "metadata": io.metadata,
            "knowledge_nodes": [e.to_dict() for e in (entities or [])],
            "binary_relations": [b.to_dict() for b in (binary or [])],
            "hyperedges": [h.to_dict() for h in (hyper or [])],
            "statistics": {
                "total_entities": len(entities or []),
                "total_binary_relations": len(binary or []),
                "total_hyperedges": len(hyper or []),
                "processing_time_seconds": io.processing_time,
                "iteration_count": io.iteration_count,
                "mode": io.metadata.get("mode", "unknown"),
                "skipped": io.metadata.get("skipped", False),
                "skip_reason": io.metadata.get("skip_reason", ""),
            },
            "agent_log": io.agent_log,
            "quality_summary": io.compute_quality_summary(),
        }
        return result

    def _export(self, result: Dict, output_path: str):
        output_dir = Path(output_path).parent
        if str(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    def _validate_phase1(self, io: IntermediateOutput):
        if not io.raw_text or len(io.raw_text) < 50:
            raise RuntimeError(
                f"Phase 1 validation failed: raw_text is empty or too short "
                f"(got {len(io.raw_text)} chars). File: {io.source_file}"
            )

        if not io.segments:
            raise RuntimeError(
                f"Phase 1 validation failed: no segments generated. "
                f"Raw text length: {len(io.raw_text)}"
            )

        if self._strict_mode and not io.relevant_segments:
            raise RuntimeError(
                f"Phase 1 validation failed: no relevant segments found. "
                f"All {len(io.segments)} segments have relevance_score <= {self.config.relevance_threshold}. "
                f"File: {io.source_file}"
            )

        if not io.entities:
            raise RuntimeError(
                f"Phase 1 validation failed: no entities extracted. Segments: {len(io.segments)}"
            )

        logger.info(
            f"[Pipeline] Phase 1 validation passed: "
            f"text={len(io.raw_text)} chars, "
            f"segments={len(io.segments)}, "
            f"relevant={len(io.relevant_segments)}, "
            f"entities={len(io.entities)}"
        )

    def _validate_phase2(self, io: IntermediateOutput):
        entities_exist = len(io.entities) > 0 or len(io.normalized_entities) > 0
        relations_exist = len(io.binary_relations) > 0 or len(io.hyperedges) > 0

        if not entities_exist:
            raise RuntimeError(
                f"Phase 2 validation failed: no entities available. "
                f"Segments: {len(io.segments)}. Cannot proceed."
            )

        if not relations_exist:
            logger.info(
                f"[Pipeline] Phase 2: {len(io.entities)} entities extracted, "
                f"no binary relations or hyperedges found (normal for some paper types)."
            )
            return

        logger.info(
            f"[Pipeline] Phase 2 validation passed: "
            f"entities={len(io.entities)}, "
            f"binary={len(io.binary_relations)}, "
            f"hyper={len(io.hyperedges)}"
        )

    async def run_pipeline(
        self,
        input_path: str,
        domain: str = "space_biology",
        output_path: str = None,
        force: bool = False,
        max_iterations: int = None,
        mode: str = "direct",
        no_correction: bool = False,
        no_conflict: bool = False,
        no_dedup: bool = False,
        no_summarizer: bool = False,
        no_annotator: bool = False,
    ) -> Dict[str, Any]:
        self._no_summarizer = no_summarizer
        self._no_annotator = no_annotator

        input_file = Path(input_path)
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        if not input_file.is_file():
            raise ValueError(f"Input path is not a file: {input_path}")
        if input_file.stat().st_size == 0:
            raise ValueError(f"Input file is empty: {input_path}")

        stem = Path(input_path).stem
        stage_files = self._get_stage_files(stem)

        # 单篇 KG 缓存命中时直接返回：**不构造智能体、不加载全局 KG**。
        # 这一步必须放在最前面 —— 纯重建（100 篇全部命中缓存）时它是唯一的
        # 热路径，任何在它之前的初始化都会被重复 100 次。
        if not force:
            kg_file = stage_files.get("kg")
            if kg_file and kg_file.exists() and self._is_cache_valid(kg_file, min_entries=1):
                try:
                    with open(kg_file, "r", encoding="utf-8") as f:
                        kg_data = json.load(f)
                    logger.info(f"SKIPPED (kg exists): {Path(input_path).name}")
                    return kg_data
                except Exception as e:
                    logger.warning(f"Failed to read kg file: {e}")

        self.agents.clear()
        self.agent_sequence.clear()
        self._init_agents()

        self._load_global_kg()

        is_agent_mode = mode == "agent"
        enable_correction = is_agent_mode and not no_correction
        enable_conflict = not no_conflict
        enable_dedup = not no_dedup

        if max_iterations is None:
            max_iterations = self.max_iterations

        self._total_runs += 1
        t_start = time.time()
        io = IntermediateOutput(
            source_file=input_path,
            metadata={
                "domain": domain,
                "max_iterations": max_iterations,
                "mode": mode,
                "is_agent": is_agent_mode,
                "enable_correction": enable_correction,
                "enable_conflict": enable_conflict,
                "enable_dedup": enable_dedup,
                "no_summarizer": no_summarizer,
                "no_annotator": no_annotator,
                "skipped": False,
                "skip_reason": "",
                "doi": Path(input_path).stem.replace("_", "/"),
            },
        )

        logger.info(
            f"Pipeline #{self._total_runs}: {Path(input_path).name}, mode={mode}, "
            f"correction={enable_correction}, conflict={enable_conflict}, dedup={enable_dedup}, "
            f"no_summarizer={no_summarizer}, no_annotator={no_annotator}"
        )

        try:
            pre_agents = [
                "ingestion",
                "chunker",
                "annotator_pre",
            ]

            if not no_summarizer and "summarizer" in self.agents:
                pre_agents.append("summarizer")

            pre_agents.extend(
                [
                    "entity_extraction",
                    "normalization",
                    "annotator_post",
                ]
            )

            skip_post_annotator = False

            for name in pre_agents:
                agent = self.agents.get(name)
                if agent is None:
                    continue

                stage_map = {
                    "ingestion": ("ingested", "ingested"),
                    "chunker": ("chunks", "chunks"),
                    "annotator_pre": ("annotated", "annotated_segments"),
                    "summarizer": ("summaries", "summaries"),
                    "entity_extraction": ("entities", "entities"),
                    "normalization": ("normalized", "normalized"),
                }

                if name in stage_map and not force:
                    key, stage = stage_map[name]
                    cache = stage_files.get(key)
                    loaded = (
                        bool(cache)
                        and self._is_cache_valid(cache, min_entries=1)
                        and self._load_stage_result(cache, stage, io)
                    )
                    if loaded:
                        if name in ("entity_extraction", "normalization"):
                            skip_post_annotator = True
                            logger.info(
                                f"[Orchestrator] Skipping post-annotator due to cache: {name}"
                            )
                        elif name == "chunker" and not io.relevant_segments and io.segments:
                            logger.warning(
                                f"[Pipeline] Cached chunks but no relevant segments "
                                f"(all {len(io.segments)} segments <= threshold). Skipping."
                            )
                            io.metadata["skipped"] = True
                            io.metadata["skip_reason"] = "No relevant segments (from cache)"
                            result = self._build_result(io)
                            if output_path:
                                self._export(result, output_path)
                            return result
                        logger.info(f"[Orchestrator] Reused cached {name} ({cache.name})")
                        continue

                t_a = time.time()
                io = await agent.process(io)

                if hasattr(agent, "get_token_usage"):
                    token_usage = agent.get_token_usage()
                    io.total_tokens += token_usage.get("total", 0)
                    if io.agent_log:
                        io.agent_log[-1]["tokens"] = token_usage
                    agent.reset_token_usage()

                if name == "chunker":
                    if not io.relevant_segments and io.segments:
                        logger.warning(
                            f"[Pipeline] No relevant segments found after chunking. "
                            f"All {len(io.segments)} segments have relevance_score <= {self.config.relevance_threshold}. "
                            f"Skipping file: {io.source_file}"
                        )
                        io.metadata["skipped"] = True
                        io.metadata["skip_reason"] = "No relevant segments"
                        result = self._build_result(io)
                        if output_path:
                            self._export(result, output_path)
                        return result

                if name == "ingestion":
                    self._save_stage_result(
                        stage_files["ingested"],
                        {
                            "raw_text": io.raw_text,
                            "metadata": {
                                k: io.metadata[k]
                                for k in self._DOCUMENT_METADATA_KEYS
                                if k in io.metadata
                            },
                        },
                    )
                elif name == "chunker":
                    self._save_stage_result(stage_files["chunks"], {"chunks": io.segments})
                elif name == "annotator_pre" and io.annotated_segments:
                    self._save_stage_result(
                        stage_files["annotated"],
                        {"annotated_segments": io.annotated_segments},
                    )
                elif name == "summarizer" and io.summaries:
                    self._save_stage_result(stage_files["summaries"], {"summaries": io.summaries})
                elif name == "entity_extraction":
                    self._save_stage_result(
                        stage_files["entities"],
                        {"entities": [e.to_dict() for e in io.entities]},
                    )
                elif name == "normalization":
                    self._save_stage_result(
                        stage_files["normalized"],
                        {"entities": [e.to_dict() for e in io.normalized_entities]},
                    )

                logger.info(f"  {name} completed in {time.time() - t_a:.2f}s")

            if not skip_post_annotator and "annotator_post" in self.agents:
                t_a = time.time()
                io = await self.agents["annotator_post"].process(io)
                if hasattr(self.agents["annotator_post"], "get_token_usage"):
                    token_usage = self.agents["annotator_post"].get_token_usage()
                    io.total_tokens += token_usage.get("total", 0)
                    if io.agent_log:
                        io.agent_log[-1]["tokens"] = token_usage
                    self.agents["annotator_post"].reset_token_usage()
                logger.info(f"  annotator_post completed in {time.time() - t_a:.2f}s")
            elif skip_post_annotator:
                logger.info("[Orchestrator] Skipped annotator_post (data loaded from cache)")

            rel_agent = self.agents.get("relation_extraction")
            schema_agent = self.agents.get("schema_alignment")
            evaluator = self.agents.get("evaluator")

            if rel_agent is None:
                raise RuntimeError("RelationExtractionAgent is None. Please check initialization.")
            if evaluator is None:
                raise RuntimeError("EvaluatorAgent is None. Please check initialization.")

            # 关系阶段缓存：relation_extraction 是整条流水线最贵的一步（每个文本块一次
            # LLM 调用）。此前这一阶段既没写缓存也没读缓存，导致任何重跑都要把全部块的
            # 关系重抽一遍。缓存的是"抽取 + 关系词规范化"之后的输出；评估与后续修正
            # 照常重跑，所以命中缓存不会跳过质量打分。
            relations_from_cache = False
            if not force:
                b_cache = stage_files.get("binary_relations")
                h_cache = stage_files.get("hyperedges")
                b_ok = (
                    bool(b_cache)
                    and self._is_cache_valid(b_cache, min_entries=1)
                    and self._load_stage_result(b_cache, "binary_relations", io)
                )
                h_ok = (
                    bool(h_cache)
                    and self._is_cache_valid(h_cache, min_entries=1)
                    and self._load_stage_result(h_cache, "hyperedges", io)
                )
                if b_ok or h_ok:
                    relations_from_cache = True
                    logger.info(
                        f"[Orchestrator] Reused cached relations "
                        f"({len(io.binary_relations)} binary / {len(io.hyperedges)} hyper)"
                    )

            t_a = time.time()
            if relations_from_cache:
                logger.info("[Orchestrator] Skipped relation_extraction (loaded from cache)")
            else:
                io = await rel_agent.process(io)
                if hasattr(rel_agent, "get_token_usage"):
                    token_usage = rel_agent.get_token_usage()
                    io.total_tokens += token_usage.get("total", 0)
                    if io.agent_log:
                        io.agent_log[-1]["tokens"] = token_usage
                    rel_agent.reset_token_usage()
                logger.info(
                    f"  relation_extraction (initial) completed in {time.time() - t_a:.2f}s"
                )

                if schema_agent is not None:
                    t_a = time.time()
                    io = await schema_agent.process(io)
                    if hasattr(schema_agent, "get_token_usage"):
                        token_usage = schema_agent.get_token_usage()
                        io.total_tokens += token_usage.get("total", 0)
                        if io.agent_log:
                            io.agent_log[-1]["tokens"] = token_usage
                        schema_agent.reset_token_usage()
                    logger.info(
                        f"  schema_alignment (initial) completed in {time.time() - t_a:.2f}s"
                    )

                # 落盘关系阶段输出（抽取 + 规范化之后）
                self._save_stage_result(
                    stage_files["binary_relations"],
                    {
                        "binary_relations": [
                            b.to_dict() if hasattr(b, "to_dict") else b
                            for b in (io.aligned_binary or io.binary_relations or [])
                        ]
                    },
                )
                self._save_stage_result(
                    stage_files["hyperedges"],
                    {
                        "hyperedges": [
                            h.to_dict() if hasattr(h, "to_dict") else h
                            for h in (io.aligned_hyperedges or io.hyperedges or [])
                        ]
                    },
                )

            t_a = time.time()
            io = await evaluator.process(io)
            if hasattr(evaluator, "get_token_usage"):
                token_usage = evaluator.get_token_usage()
                io.total_tokens += token_usage.get("total", 0)
                if io.agent_log:
                    io.agent_log[-1]["tokens"] = token_usage
                evaluator.reset_token_usage()
            logger.info(f"  evaluator (initial) completed in {time.time() - t_a:.2f}s")

            self._validate_phase1(io)

            block_iterations = 0

            if enable_correction:
                logger.info("[Pipeline] Starting BLOCK-LEVEL correction...")

                chunk_quality = io.chunk_quality
                quality_threshold = 0.5
                low_quality_chunks = []

                for chunk_id, q_data in chunk_quality.items():
                    overall = q_data.get("overall", 1.0)
                    if overall < quality_threshold and overall > 0:
                        low_quality_chunks.append(chunk_id)
                        logger.info(f"  Chunk {chunk_id} is low quality: overall={overall:.3f}")

                if low_quality_chunks:
                    logger.info(
                        f"[Pipeline] Found {len(low_quality_chunks)} low-quality chunks, re-extracting..."
                    )

                    diagnosis_lines = []
                    for chunk_id in low_quality_chunks:
                        q = chunk_quality.get(chunk_id, {})
                        diagnosis_lines.append(
                            f"Chunk {chunk_id}: overall={q.get('overall', 0):.2f}, "
                            f"entity_avg={q.get('entity_avg', 0):.2f}, "
                            f"relation_avg={q.get('relation_avg', 0):.2f}"
                        )
                    diagnosis = (
                        "Previous extraction had low quality for the following chunks:\n"
                        + "\n".join(diagnosis_lines)
                    )
                    diagnosis += "\nPlease re-extract entities and relations with higher precision. Focus on: 1) accurate entity types, 2) clear evidence sentences, 3) specific relation verbs."

                    entity_agent = self.agents.get("entity_extraction")
                    if entity_agent and hasattr(entity_agent, "set_diagnosis"):
                        entity_agent.set_diagnosis(diagnosis)
                    if hasattr(rel_agent, "set_diagnosis"):
                        rel_agent.set_diagnosis(diagnosis)

                    if entity_agent:
                        t_a = time.time()
                        io = await entity_agent.process(
                            io, target_chunk_ids=low_quality_chunks, diagnosis=diagnosis
                        )
                        if hasattr(entity_agent, "get_token_usage"):
                            token_usage = entity_agent.get_token_usage()
                            io.total_tokens += token_usage.get("total", 0)
                            if io.agent_log:
                                io.agent_log[-1]["tokens"] = token_usage
                            entity_agent.reset_token_usage()
                        logger.info(
                            f"  entity_extraction (block re-run) completed in {time.time() - t_a:.2f}s"
                        )

                    norm_agent = self.agents.get("normalization")
                    if norm_agent is not None:
                        logger.info(
                            "[Orchestrator] Re-normalizing all entities after block re-extraction..."
                        )
                        t_a = time.time()
                        io = await norm_agent.process(io)
                        if hasattr(norm_agent, "get_token_usage"):
                            token_usage = norm_agent.get_token_usage()
                            io.total_tokens += token_usage.get("total", 0)
                            if io.agent_log:
                                io.agent_log[-1]["tokens"] = token_usage
                            norm_agent.reset_token_usage()
                        logger.info(
                            f"  normalization (re-run) completed in {time.time() - t_a:.2f}s"
                        )
                    else:
                        logger.warning(
                            "[Orchestrator] Normalization agent not available, skipping re-normalization"
                        )

                    t_a = time.time()
                    io = await rel_agent.process(
                        io, target_chunk_ids=low_quality_chunks, diagnosis=diagnosis
                    )
                    if hasattr(rel_agent, "get_token_usage"):
                        token_usage = rel_agent.get_token_usage()
                        io.total_tokens += token_usage.get("total", 0)
                        if io.agent_log:
                            io.agent_log[-1]["tokens"] = token_usage
                        rel_agent.reset_token_usage()
                    logger.info(
                        f"  relation_extraction (block re-run) completed in {time.time() - t_a:.2f}s"
                    )

                    if schema_agent is not None:
                        t_a = time.time()
                        io = await schema_agent.process(io)
                        if hasattr(schema_agent, "get_token_usage"):
                            token_usage = schema_agent.get_token_usage()
                            io.total_tokens += token_usage.get("total", 0)
                            if io.agent_log:
                                io.agent_log[-1]["tokens"] = token_usage
                            schema_agent.reset_token_usage()
                        logger.info(
                            f"  schema_alignment (block re-run) completed in {time.time() - t_a:.2f}s"
                        )

                    t_a = time.time()
                    io = await evaluator.process(io)
                    if hasattr(evaluator, "get_token_usage"):
                        token_usage = evaluator.get_token_usage()
                        io.total_tokens += token_usage.get("total", 0)
                        if io.agent_log:
                            io.agent_log[-1]["tokens"] = token_usage
                        evaluator.reset_token_usage()
                    logger.info(f"  evaluator (block re-run) completed in {time.time() - t_a:.2f}s")

                    if entity_agent and hasattr(entity_agent, "clear_diagnosis"):
                        entity_agent.clear_diagnosis()
                    if hasattr(rel_agent, "clear_diagnosis"):
                        rel_agent.clear_diagnosis()

                    block_iterations += 1
                else:
                    logger.info(
                        "[Pipeline] All chunks have acceptable quality, skipping block-level correction."
                    )

            if enable_correction:
                logger.info("[Pipeline] Starting OBJECT-LEVEL correction (rewrite/delete)...")

                t_a = time.time()
                io = await evaluator.process(io)
                if hasattr(evaluator, "get_token_usage"):
                    token_usage = evaluator.get_token_usage()
                    io.total_tokens += token_usage.get("total", 0)
                    if io.agent_log:
                        io.agent_log[-1]["tokens"] = token_usage
                    evaluator.reset_token_usage()
                logger.info(f"  evaluator (object-level) completed in {time.time() - t_a:.2f}s")

                eval_stats = io.metadata.get("evaluation_stats", {})
                medium_count = eval_stats.get("medium", 0)
                if medium_count > 0:
                    logger.info(
                        f"[Pipeline] {medium_count} medium items remaining, running second object-level correction..."
                    )
                    io = await evaluator.process(io)
                    if hasattr(evaluator, "get_token_usage"):
                        token_usage = evaluator.get_token_usage()
                        io.total_tokens += token_usage.get("total", 0)
                        if io.agent_log:
                            io.agent_log[-1]["tokens"] = token_usage
                        evaluator.reset_token_usage()

                norm_agent = self.agents.get("normalization")
                if norm_agent is not None:
                    logger.info(
                        "[Orchestrator] Re-normalizing entities after object-level corrections..."
                    )
                    t_a = time.time()
                    io = await norm_agent.process(io)
                    if hasattr(norm_agent, "get_token_usage"):
                        token_usage = norm_agent.get_token_usage()
                        io.total_tokens += token_usage.get("total", 0)
                        if io.agent_log:
                            io.agent_log[-1]["tokens"] = token_usage
                        norm_agent.reset_token_usage()
                    logger.info(
                        f"  normalization (final refresh) completed in {time.time() - t_a:.2f}s"
                    )
                else:
                    logger.warning(
                        "[Orchestrator] Normalization agent not available, skipping final refresh"
                    )

            else:
                logger.info("  Correction disabled: single pass, no iterative refinement")

            self._validate_phase2(io)

            if enable_dedup:
                dedup_agent = self.agents.get("dedup")
                if dedup_agent and self.config.is_agent_enabled("dedup"):
                    logger.info("[Orchestrator] Running dedup on single paper result...")
                    try:
                        io = await dedup_agent.process(io, no_conflict=True)
                        if hasattr(dedup_agent, "get_token_usage"):
                            token_usage = dedup_agent.get_token_usage()
                            io.total_tokens += token_usage.get("total", 0)
                            if io.agent_log:
                                io.agent_log[-1]["tokens"] = token_usage
                            dedup_agent.reset_token_usage()
                        logger.info(
                            f"[Orchestrator] Dedup completed: {len(io.deduplication_map)} merges"
                        )
                    except Exception as e:
                        logger.warning(f"[Orchestrator] Dedup failed: {e}")
            else:
                logger.info("[Orchestrator] Dedup disabled by ablation flag")

            if enable_conflict:
                logger.info("[Orchestrator] Running standalone global conflict resolution...")
                binary = io.final_binary or io.aligned_binary or io.binary_relations or []
                hyperedges = io.final_hyperedges or io.aligned_hyperedges or io.hyperedges or []

                binary_before = len(binary)
                hyper_before = len(hyperedges)

                if binary:
                    try:
                        resolved_binary = await ConflictResolutionAgent.resolve_globally(
                            binary, self.llm_factory, use_llm=True
                        )
                        io.final_binary = resolved_binary
                        io.aligned_binary = resolved_binary
                        io.binary_relations = resolved_binary
                        logger.info(
                            f"[Orchestrator] Conflict resolution completed for {len(resolved_binary)} binary relations"
                        )
                    except Exception as e:
                        logger.warning(f"[Orchestrator] Conflict resolution failed for binary: {e}")

                if hyperedges:
                    try:
                        resolved_hyper = await ConflictResolutionAgent.resolve_hyperedges_globally(
                            hyperedges, self.llm_factory, use_llm=True
                        )
                        io.final_hyperedges = resolved_hyper
                        io.aligned_hyperedges = resolved_hyper
                        io.hyperedges = resolved_hyper
                        logger.info(
                            f"[Orchestrator] Conflict resolution completed for {len(resolved_hyper)} hyperedges"
                        )
                    except Exception as e:
                        logger.warning(
                            f"[Orchestrator] Conflict resolution failed for hyperedges: {e}"
                        )

                binary_after = len(
                    io.final_binary or io.aligned_binary or io.binary_relations or []
                )
                hyper_after = len(
                    io.final_hyperedges or io.aligned_hyperedges or io.hyperedges or []
                )

                conflict_stats = {
                    "binary_candidates": binary_before,
                    "binary_discarded": max(0, binary_before - binary_after),
                    "hyperedge_candidates": hyper_before,
                    "hyperedge_discarded": max(0, hyper_before - hyper_after),
                }
                io.metadata["conflict_stats"] = conflict_stats
                logger.info(
                    f"[Orchestrator] Conflict stats: binary {conflict_stats['binary_discarded']}/{conflict_stats['binary_candidates']} discarded, "
                    f"hyperedge {conflict_stats['hyperedge_discarded']}/{conflict_stats['hyperedge_candidates']} discarded"
                )
            else:
                logger.info("[Orchestrator] Conflict resolution disabled by ablation flag")

            io.processing_time = time.time() - t_start
            self._total_time += io.processing_time

            result = self._build_result(io)
            kg_file = stage_files["kg"]
            kg_file.parent.mkdir(parents=True, exist_ok=True)
            with open(kg_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            if output_path:
                self._export(result, output_path)

            return result

        except Exception as e:
            self._pipeline_failures += 1
            if self._pipeline_failures >= self._pipeline_failure_threshold:
                logger.error(
                    f"Pipeline failures exceeded threshold {self._pipeline_failure_threshold}, aborting"
                )
                raise RuntimeError(
                    f"Too many pipeline failures ({self._pipeline_failures}/{self._pipeline_failure_threshold})"
                ) from e
            logger.error(f"Pipeline FAILED: {e}")
            raise

    def run_sync(
        self,
        input_path: str,
        domain: str = "space_biology",
        output_path: str = None,
        force: bool = False,
        max_iterations: int = None,
        mode: str = "direct",
        no_correction: bool = False,
        no_conflict: bool = False,
        no_dedup: bool = False,
        no_summarizer: bool = False,
        no_annotator: bool = False,
    ) -> Dict:
        return asyncio.run(
            self.run_pipeline(
                input_path,
                domain,
                output_path,
                force,
                max_iterations,
                mode,
                no_correction=no_correction,
                no_conflict=no_conflict,
                no_dedup=no_dedup,
                no_summarizer=no_summarizer,
                no_annotator=no_annotator,
            )
        )

    def get_agents(self) -> List[str]:
        return list(self.agent_sequence)

    def print_statistics(self):
        print(f"\nKG Orchestrator Statistics\n{'=' * 40}")
        print(f"  Total runs: {self._total_runs}")
        print(f"  Total time: {self._total_time:.1f}s")
        print(f"  Agents: {' -> '.join(self.agent_sequence)}")


async def run_pipeline(
    input_path: str,
    domain: str = "space_biology",
    output_path: str = None,
    force: bool = False,
    max_iterations: int = None,
    mode: str = "direct",
    no_correction: bool = False,
    no_conflict: bool = False,
    no_dedup: bool = False,
    no_summarizer: bool = False,
    no_annotator: bool = False,
) -> Dict:
    return await KGOrchestrator().run_pipeline(
        input_path,
        domain,
        output_path,
        force,
        max_iterations,
        mode,
        no_correction=no_correction,
        no_conflict=no_conflict,
        no_dedup=no_dedup,
        no_summarizer=no_summarizer,
        no_annotator=no_annotator,
    )


async def run_global_dedup(kg_global_path: str = None, no_conflict: bool = False) -> Dict:
    orch = KGOrchestrator(kg_global_path=kg_global_path)
    orch._load_global_kg()
    return await orch._run_global_dedup(no_conflict=no_conflict)
