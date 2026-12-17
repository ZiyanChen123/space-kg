"""知识超图构建后端包。"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .base_agent import BaseAgent
    from .config import PipelineConfig, get_config
    from .core.annotator import AnnotatorAgent
    from .core.chunking import ChunkerAgent
    from .core.evaluation import EvaluatorAgent
    from .core.extraction import EntityExtractionAgent
    from .core.ingestion import IngestionAgent
    from .core.normalization import NormalizationAgent
    from .core.relations import RelationExtractionAgent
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
    from .factory import AgentFactory
    from .llm_factory import LLMFactory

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
    "AgentFactory": ("factory", "AgentFactory"),
    "IngestionAgent": ("core.ingestion", "IngestionAgent"),
    "ChunkerAgent": ("core.chunking", "ChunkerAgent"),
    "SummarizerAgent": ("core.summarizer", "SummarizerAgent"),
    "AnnotatorAgent": ("core.annotator", "AnnotatorAgent"),
    "EntityExtractionAgent": ("core.extraction", "EntityExtractionAgent"),
    "NormalizationAgent": ("core.normalization", "NormalizationAgent"),
    "RelationExtractionAgent": ("core.relations", "RelationExtractionAgent"),
    "SchemaAlignmentAgent": ("core.schema", "SchemaAlignmentAgent"),
    "EvaluatorAgent": ("core.evaluation", "EvaluatorAgent"),
}

__all__ = list(_EXPORTS)

def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value

def __dir__() -> list:
    return sorted(set(__all__) | set(globals()))
