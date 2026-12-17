"""四套图谱的关系质量系统评估（relation quality evaluation）。

模块划分：

* :mod:`units`     —— 统一评测单元 ``EvalUnit`` / 实体上下文 / 来源块；
* :mod:`adapters`  —— ours(resolved) / KARMA / kg-gen / 单智能体 四个适配器；
* :mod:`context`   —— "关系 + 实体上下文 + 来源文块"渲染与字符预算；
* :mod:`rubric`    —— 全离散 rubric 提示词（``relation-quality-v2-discrete``）与 JSON 解析；
* :mod:`client`    —— 异步 OpenAI 兼容判定客户端（重试 / reasoning_content 回退）；
* :mod:`runner`    —— 抽样、断点续跑、进度、dry-run 与 summary 聚合；
* :mod:`cli`       —— ``dry-run`` / ``run`` 子命令。
"""

from __future__ import annotations

from .rubric import AXES, AXIS_VALUES, PROMPT_SIGNATURE
from .units import GRAPHS, KINDS, EntityContext, EvalUnit, SourceChunk, unit_key

__all__ = [
    "EntityContext",
    "EvalUnit",
    "GRAPHS",
    "KINDS",
    "AXES",
    "AXIS_VALUES",
    "PROMPT_SIGNATURE",
    "SourceChunk",
    "unit_key",
]