"""
reasoning — 基于LLM的假说生成与推理模块

断言核验由 :class:`TrajectoryAuditor` 完成：一个评估智能体读生成阶段的材料与
工具调用轨迹，判断哪些断言有据、依据来自内部图谱还是外部检索。
"""

from .kg_interface import KGInterface
from .hypothesis import Hypothesis, BinaryHypothesis, HyperedgeHypothesis
from .intent_agent import IntentAgent
from .generator_agent import HypothesisGenerator
from .executor import HypothesisExecutor, ExecutionResult
from .rca_agent import RootCauseAnalysisAgent
from .orchestrator import ReasoningOrchestrator
from .action_to_nl import hypothesis_to_nl
from .trajectory_audit import TrajectoryAuditor, audit_hypothesis, format_material
from .chunk_store import ChunkStore
from .internal_tools import InternalEvidenceTools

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
    "TrajectoryAuditor",
    "audit_hypothesis",
    "format_material",
    "ChunkStore",
    "InternalEvidenceTools",
]
