"""按名称构造 core agent 实例。"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .base_agent import BaseAgent
from .config import PipelineConfig, get_config
from .llm_factory import LLMFactory

logger = logging.getLogger(__name__)

#: Map agent names to (module path, class name) under ``spacekg.agents.core.*``.
_REGISTRY: Dict[str, tuple[str, str]] = {
    "ingestion": ("spacekg.agents.core.ingestion", "IngestionAgent"),
    "chunker": ("spacekg.agents.core.chunking", "ChunkerAgent"),
    "summarizer": ("spacekg.agents.core.summarizer", "SummarizerAgent"),
    "annotator": ("spacekg.agents.core.annotator", "AnnotatorAgent"),
    "entity_extraction": ("spacekg.agents.core.extraction", "EntityExtractionAgent"),
    "normalization": ("spacekg.agents.core.normalization", "NormalizationAgent"),
    "relation_extraction": ("spacekg.agents.core.relations", "RelationExtractionAgent"),
    "schema_alignment": ("spacekg.agents.core.schema", "SchemaAlignmentAgent"),
    "evaluation": ("spacekg.agents.core.evaluation", "EvaluatorAgent"),
    "evaluator": ("spacekg.agents.core.evaluation", "EvaluatorAgent"),
}


def _registry_modules() -> list[str]:
    """注册表里出现过的全部模块（去重排序），用于错误信息里列清单。"""
    return sorted({module for module, _ in _REGISTRY.values()})


def _load_error(module: str, attr: str, detail: str) -> ImportError:
    modules = "\n".join(f"    - {name}" for name in _registry_modules())
    return ImportError(
        f"AgentFactory 无法加载 {module}.{attr}：{detail}\n"
        f"  注册表里的模块（{len(_REGISTRY)} 个 agent）:\n{modules}\n"
        "  排查：确认以 src layout 运行（PYTHONPATH=src 或 pip install -e .），"
        "不要用重构前的旧包名 agent.core.*。"
    )


def _load_class(module: str, attr: str):
    """导入 ``module`` 并取出类；失败时抛带模块清单的 ImportError。"""
    import importlib

    try:
        target = importlib.import_module(module)
    except ImportError as exc:
        raise _load_error(module, attr, f"模块导入失败（{exc}）") from exc
    try:
        return getattr(target, attr)
    except AttributeError as exc:
        exported = ", ".join(
            name for name in getattr(target, "__all__", []) if isinstance(name, str)
        ) or "（未声明 __all__）"
        raise _load_error(module, attr, f"模块里没有类 {attr}（导出: {exported}）") from exc

class AgentFactory:
    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        llm_factory: Optional[LLMFactory] = None,
    ):
        self.config = config or get_config()
        self.llm_factory = llm_factory or LLMFactory()

    def create(self, name: str, position: Optional[str] = None) -> Optional[BaseAgent]:
        target = _REGISTRY.get(name)
        if target is None:
            return None
        try:
            cls = _load_class(*target)
        except ImportError as exc:
            logger.error("创建 agent %s 失败：无法加载实现类", name)
            raise ImportError(f"创建 agent {name!r} 失败：{exc}") from exc
        ac = self.config.agent_chain.get(name, {})

        agent_cfg: Dict[str, Any] = {
            "model": ac.get("model"),
            "temperature": ac.get("temperature", 0.0),
            "timeout": self.config.get_llm_timeout(),
            "chunk_timeout": self.config.get_chunk_timeout(),
        }

        if name == "ingestion":
            agent_cfg["extract_llm_metadata"] = self.config._cfg.get("ingestion", {}).get(
                "llm_metadata", True
            )
            agent_cfg["expand_abbreviations"] = self.config._cfg.get("ingestion", {}).get(
                "expand_abbreviations", True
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
            agent_cfg["max_concurrent"] = ac.get("max_concurrent", 4)

        elif name == "entity_extraction":
            ee_cfg = self.config.entity_extraction
            agent_cfg["max_retries_per_chunk"] = ee_cfg.get("max_retries_per_chunk", 3)
            agent_cfg["max_chunks"] = ee_cfg.get("max_chunks", 50)
            agent_cfg["max_concurrent_chunks"] = ee_cfg.get("max_concurrent_chunks", 4)
            agent_cfg["temperature"] = ee_cfg.get("temperature", 0.0)
            agent_cfg["chunk_timeout"] = ee_cfg.get("chunk_timeout", 900.0)

        elif name == "relation_extraction":
            re_cfg = self.config.relation_extraction
            agent_cfg["max_retries_per_chunk"] = re_cfg.get("max_retries_per_chunk", 3)
            agent_cfg["max_chunks"] = re_cfg.get("max_chunks", 30)
            agent_cfg["max_concurrent_chunks"] = re_cfg.get("max_concurrent_chunks", 4)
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
        except Exception as exc:
            logger.error("创建 %s 失败: %s", name, exc)
            return None

__all__ = ["AgentFactory"]
