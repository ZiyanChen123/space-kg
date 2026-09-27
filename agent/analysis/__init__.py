"""agent.analysis — 指标统计与论文级图表生成。

- :mod:`agent.analysis.statistics` —— 分布统计、bootstrap 置信区间、配对检验、效应量
- :mod:`agent.analysis.figures` —— matplotlib 论文级图（SVG/PDF/PNG）
- :mod:`agent.analysis.kg_stats` —— 知识图谱统计的**唯一**口径（质量三指标、结构计数）
"""

from .figures import (
    METHOD_COLORS,
    METHOD_LABELS_EN,
    bar_with_ci,
    metrics_grid,
    quadrant_stacked_bar,
    save_figure,
    surprise_by_source,
    violin_by_method,
)
from .kg_stats import (
    ITEM_LABELS_EN,
    ITEM_TYPES,
    METRIC_LABELS_EN,
    QUALITY_METRICS,
    iter_items,
    load_kg,
    normalize_status,
    quality_distributions,
    quality_figure_input,
    quality_summary,
    quality_value,
    quality_values,
    structural_counts,
)
from .statistics import (
    Distribution,
    bootstrap_ci,
    cliffs_delta,
    cohens_d,
    describe,
    holm_bonferroni,
    paired_test,
    summarize_metric,
    summarize_proportion,
    wilson_interval,
)

__all__ = [
    "Distribution",
    "describe",
    "bootstrap_ci",
    "wilson_interval",
    "cliffs_delta",
    "cohens_d",
    "paired_test",
    "holm_bonferroni",
    "summarize_metric",
    "summarize_proportion",
    "save_figure",
    "violin_by_method",
    "bar_with_ci",
    "quadrant_stacked_bar",
    "surprise_by_source",
    "metrics_grid",
    "METHOD_LABELS_EN",
    "METHOD_COLORS",
    "ITEM_TYPES",
    "ITEM_LABELS_EN",
    "QUALITY_METRICS",
    "METRIC_LABELS_EN",
    "load_kg",
    "iter_items",
    "structural_counts",
    "quality_value",
    "quality_values",
    "quality_summary",
    "quality_distributions",
    "quality_figure_input",
    "normalize_status",
]
