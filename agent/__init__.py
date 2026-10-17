"""agent — 知识超图构建的多智能体包。

全部导出走 PEP 562 模块级 ``__getattr__`` 惰性加载：``from agent import LLMFactory``
照常可用，但只 import 子模块（如 ``agent.analysis.kg_stats``）不会连带拉起
langchain / langgraph。新增导出须登记到 ``_EXPORTS``。
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .base_agent import BaseAgent
    from .config import PipelineConfig, get_config
    from .core.annotator import AnnotatorAgent
    from .core.chunking import ChunkerAgent
    from .core.dedup import DedupAgent
    from .core.evaluation import EvaluatorAgent
    from .core.extraction import EntityExtractionAgent
    from .core.ingestion import IngestionAgent
    from .core.neo4j import Neo4jImportAgent
    from .core.normalization import NormalizationAgent
    from .core.relations import RelationExtractionAgent
    from .core.resolution import ConflictResolutionAgent
    from .core.schema import SchemaAlignmentAgent
    from .core.summarizer import SummarizerAgent
    from .data_types import (
        BinaryRelation,
        ChunkProgress,
        Hyperedge,
        IntermediateOutput,
        KGEntity,
        PaperProgress,
        QualityScore,
    )
    from .llm_factory import LLMFactory
    from .orchestrator import KGOrchestrator, run_global_dedup, run_pipeline

#: 导出名 -> (子模块, 子模块里的属性名)
_EXPORTS: dict[str, tuple[str, str]] = {
    "BaseAgent": ("base_agent", "BaseAgent"),
    "IntermediateOutput": ("data_types", "IntermediateOutput"),
    "KGEntity": ("data_types", "KGEntity"),
    "BinaryRelation": ("data_types", "BinaryRelation"),
    "Hyperedge": ("data_types", "Hyperedge"),
    "QualityScore": ("data_types", "QualityScore"),
    "ChunkProgress": ("data_types", "ChunkProgress"),
    "PaperProgress": ("data_types", "PaperProgress"),
    "PipelineConfig": ("config", "PipelineConfig"),
    "get_config": ("config", "get_config"),
    "LLMFactory": ("llm_factory", "LLMFactory"),
    "KGOrchestrator": ("orchestrator", "KGOrchestrator"),
    "run_pipeline": ("orchestrator", "run_pipeline"),
    "run_global_dedup": ("orchestrator", "run_global_dedup"),
    "IngestionAgent": ("core.ingestion", "IngestionAgent"),
    "ChunkerAgent": ("core.chunking", "ChunkerAgent"),
    "SummarizerAgent": ("core.summarizer", "SummarizerAgent"),
    "AnnotatorAgent": ("core.annotator", "AnnotatorAgent"),
    "EntityExtractionAgent": ("core.extraction", "EntityExtractionAgent"),
    "NormalizationAgent": ("core.normalization", "NormalizationAgent"),
    "RelationExtractionAgent": ("core.relations", "RelationExtractionAgent"),
    "SchemaAlignmentAgent": ("core.schema", "SchemaAlignmentAgent"),
    "ConflictResolutionAgent": ("core.resolution", "ConflictResolutionAgent"),
    "EvaluatorAgent": ("core.evaluation", "EvaluatorAgent"),
    "DedupAgent": ("core.dedup", "DedupAgent"),
    "Neo4jImportAgent": ("core.neo4j", "Neo4jImportAgent"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, attr_name)
    globals()[name] = value  # 缓存，后续访问不再走 __getattr__
    return value


def __dir__() -> list:
    return sorted(set(__all__) | set(globals()))
