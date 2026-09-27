"""
reasoning — 基于LLM的假说生成与推理模块

评估相关的两组核验智能体：

- :class:`InternalAssertionVerifier` —— 用**知识超图 + 原文分块**核验断言是否被内部支持
- :class:`HypothesisValidationAgent` —— 用**外部知识库**核验断言是否被外部支持

两者共用 ``agent.validation.ExternalAssertionVerifier`` 的判定机制与输出结构，
因此「内部断言支持率」与「外部断言支持率」口径对齐、可直接比较。
"""

from .kg_interface import KGInterface
from .hypothesis import Hypothesis, BinaryHypothesis, HyperedgeHypothesis
from .intent_agent import IntentAgent
from .generator_agent import HypothesisGenerator
from .executor import HypothesisExecutor, ExecutionResult
from .rca_agent import RootCauseAnalysisAgent
from .orchestrator import ReasoningOrchestrator
from .action_to_nl import hypothesis_to_nl
from .validation_agent import HypothesisValidationAgent
from .chunk_store import ChunkStore
from .internal_tools import InternalEvidenceTools
from .internal_verifier import InternalAssertionVerifier

__all__ = [
    "KGInterface",
    "Hypothesis",
    "BinaryHypothesis",
    "HyperedgeHypothesis",
    "IntentAgent",
    "HypothesisGenerator",
    "HypothesisExecutor",
    "ExecutionResult",
    "RootCauseAnalysisAgent",
    "ReasoningOrchestrator",
    "hypothesis_to_nl",
    "HypothesisValidationAgent",
    "ChunkStore",
    "InternalEvidenceTools",
    "InternalAssertionVerifier",
]
