"""
agent.baselines — 论文对比实验所需的基线方法

- :class:`WebSearchAgent` —— ReAct 联网检索基线（表 6「联网检索」列）
- :mod:`agent.baselines.web_tools` —— 联网检索工具集（只有 web_search）

两种非图谱基线（联网检索 / 向量检索）均按要求输出**结构化断言**，
与图谱方法的输出格式对齐，从而可以在同一口径下计算外部断言支持率。
"""

from .web_agent import WebAgentResult, WebSearchAgent
from .web_tools import build_web_tools, tavily_search

__all__ = [
    "WebSearchAgent",
    "WebAgentResult",
    "build_web_tools",
    "tavily_search",
]
