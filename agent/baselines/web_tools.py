"""
web_tools.py — 联网检索基线的工具集

「联网检索基线」（论文表 6 的「联网检索」列）模拟「通用大模型 + 联网」，
只有一个 ``web_search``：基线一旦能查 PubMed / Hetionet，与本系统比的就不是同一件事。

工具永不抛异常，失败时返回可读的错误字符串，让 ReAct 循环可以继续推理。
"""

from __future__ import annotations

import logging
import os
from typing import Any, List

from langchain_core.tools import StructuredTool

from ..validation.protocol import select_relevant


logger = logging.getLogger(__name__)

_client = None


def _get_client():
    global _client
    if _client is None:
        from ..validation.client import get_shared_client

        _client = get_shared_client()
    return _client


def tavily_search(query: str, max_results: int = 5) -> str:
    """使用 Tavily 联网搜索网页，返回标题+摘要+URL 列表。"""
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
    # 搜索只回片段（标题 + 网址 + 摘要），不抓整页：整页正文由 web_fetch 按需取回，
    # 避免每一步 ReAct 都要重读几万字符。
    answer = (data.get("answer") or "").strip()
    if answer:
        # 搜索引擎自己生成的概述也是一个来源（就是搜索引擎），只是溯源到搜索引擎为止，
        # 不再指向某篇文献。保留它并把身份写清楚，由评估 agent 判断靠它成立算不算数。
        lines.append(
            "[overview written by the search engine itself from the results below - "
            "a search-engine summary, not a page]\n" + answer
        )
    for item in (data.get("results") or [])[:max_results]:
        title = (item.get("title") or "").strip()
        url = (item.get("url") or "").strip()
        snippet = (item.get("content") or "").strip()
        date = (item.get("published_date") or "").strip()
        block = [title, f"    url: {url}"]
        if date:
            block.append(f"    date: {date}")
        if snippet:
            block.append(f"    snippet: {snippet}")
        lines.append("\n".join(block))
    if not lines:
        return f"No results. Query: {query}"
    return "\n\n".join(lines)


def tavily_extract(url: str, query: str = "") -> str:
    """取回一个网址的正文，并按与问题的相关性选进预算（对应 Qwen 的 web_extractor + retrieval）。

    选段用 ``protocol.select_relevant``：切块 → 按相关性打分 → 填到预算为止，选中片段保持
    原文顺序，中间缺口用 ``[...]`` 标出。失败如实说明，不返回空壳。
    """
    url = (url or "").strip()
    if not url:
        return "Error: url is required."
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return "Error: TAVILY_API_KEY is not configured, page fetching is unavailable."

    data = _get_client().post_json(
        "tavily",
        "https://api.tavily.com/extract",
        json_body={"api_key": api_key, "urls": [url]},
    )
    if not data:
        return f"Page fetch failed (no response). url: {url}"
    results = data.get("results") or []
    if not results:
        failed = "; ".join(str(f.get("error") or f) for f in (data.get("failed_results") or []))
        return f"Page fetch returned nothing. url: {url}" + (f" - {failed}" if failed else "")

    page = results[0]
    raw = (page.get("raw_content") or page.get("content") or "").strip()
    if not raw:
        return f"Page fetch returned an empty body. url: {url}"
    selected = select_relevant(raw, query) if query else raw
    head = f"{page.get('title') or url}\n    url: {url}\n    full length: {len(raw)} characters"
    if len(selected) < len(raw):
        head += f"\n    selected by relevance to the question: {len(selected)} characters"
    return head + "\n    content:\n" + selected


def build_web_tools() -> List[Any]:
    """联网检索基线的工具列表：搜索给片段，取正文单独一个工具。"""
    return [
        StructuredTool.from_function(
            func=tavily_search,
            name="web_search",
            description=(
                "Search the web with a search engine. Returns titles, URLs and short snippets "
                "only - not page bodies. Use web_fetch on a URL when a snippet is not enough."
            ),
        ),
        StructuredTool.from_function(
            func=tavily_extract,
            name="web_fetch",
            description=(
                "Fetch the body text of ONE url and return the parts relevant to the question. "
                "Use it after web_search when a snippet is not enough. Input a url and the "
                "question so the relevant parts can be selected."
            ),
        ),
    ]


__all__ = ["tavily_search", "tavily_extract", "build_web_tools"]
