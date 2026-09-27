"""
agent.hypothesis_batch — 批量假说生成、外部断言核验与实验挑选导出

面向"用户划定模糊范围 → 批量产出假说表 → 实验挑选"的工作流。
"""

from .exporter import (
    export_all,
    export_hypotheses_json,
    export_lab_selection_csv,
    export_markdown,
)
from .generator import (
    BatchHypothesisGenerator,
    HypothesisRecord,
    SeedSelector,
    TYPE_ALIASES,
)
from .pipeline import RANK_WEIGHTS, BatchHypothesisPipeline

__all__ = [
    "BatchHypothesisPipeline",
    "RANK_WEIGHTS",
    "BatchHypothesisGenerator",
    "HypothesisRecord",
    "SeedSelector",
    "TYPE_ALIASES",
    "export_all",
    "export_hypotheses_json",
    "export_lab_selection_csv",
    "export_markdown",
]
