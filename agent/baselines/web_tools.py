"""
web_tools.py — 联网检索基线的工具集

「联网检索基线」（论文表 6 的「联网检索」列）模拟"通用大模型 + 联网"，
**只有一个 ``web_search`` 工具**（Tavily），不接任何专业数据库或知识图谱：
基线一旦能查 PubMed / Hetionet，与本系统比的就不是同一件事了。

设计要点
--------
- 工具**永不抛异常**：失败时返回可读的错误字符串，ReAct 循环可以继续推理。
- 结果统一截断，避免污染上下文窗口。
"""

from __future__ import annotations

import logging
import os
from typing import Any, List

from langchain_core.tools import StructuredTool

logger = logging.getLogger(__name__)

_client = None


def _get_client():
    global _client
    if _client is None:
        from ..validation.client import get_shared_client

        _client = get_shared_client()
    return _client


def _truncate(text: str, limit: int = 1200) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated, {len(text)} characters in full]"


def tavily_search(query: str, max_results: int = 5) -> str:
    """
    使用 Tavily 联网搜索网页，返回标题+摘要+URL 列表。

    Args:
        query: 检索式（自然语言或关键词）
        max_results: 返回结果条数（1-10）
    """
    query = (query or "").strip()
    if not query:
        return "Error: empty query."
    max_results = max(1, min(int(max_results or 5), 10))

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return "Error: TAVILY_API_KEY is not configured, web search is unavailable."

    data = _get_client().post_json(
        "tavily",
        "https://api.tavily.com/search",
        json_body={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "advanced",
            "include_answer": True,
        },
    )
    if not data:
        return f"Web search failed (no response). Query: {query}"

    lines: List[str] = []
    answer = (data.get("answer") or "").strip()
    if answer:
        lines.append(f"[search summary] {_truncate(answer, 500)}")
    for i, item in enumerate((data.get("results") or [])[:max_results], 1):
        title = item.get("title") or ""
        url = item.get("url") or ""
        content = _truncate(item.get("content") or "", 400)
        lines.append(f"[{i}] {title}\n    URL: {url}\n    excerpt: {content}")
    if not lines:
        return f"No results. Query: {query}"
    return _truncate("\n".join(lines), 3500)


def build_web_tools() -> List[Any]:
    """联网检索基线的工具列表：只有 web_search。"""
    return [
        StructuredTool.from_function(
            func=tavily_search,
            name="web_search",
            description=(
                "Search the web with a search engine. Use it for recent information, "
                "guidelines, news and general facts. Input a query, get titles, URLs and "
                "content excerpts."
            ),
        )
    ]


__all__ = ["tavily_search", "build_web_tools"]
