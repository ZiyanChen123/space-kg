"""工具层公共逻辑：``clip_text`` / ``jaccard`` / ``build_tool_hint`` / :class:`ToolProvider`，
供 ``external_tools``（``check_*``）与 ``internal_tools``（``find_*``）共用。

.. note::
   两侧命名**刻意不对称，不要"统一"**：``check_*`` / ``find_*`` 被提示词、LLM 缓存与外部
   调用方写死，改名会破坏提示效果与缓存命中；``check_hyperedge`` 要求 **≥3** 成员实体，
   ``find_hyperedge`` 允许 **≥2**（本 KG 存在退化二元超边，内部核验需能查到）。
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable, List, Protocol, Sequence, TypeVar

from langchain_core.tools import StructuredTool

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


class ToolProvider(Protocol):
    """把某个证据来源适配成一组 LangChain 工具的最小协议。

    满足方：``ExternalEvidenceTools.build(enable_web_search=True)`` 与
    ``InternalEvidenceTools.build()``，形状均为 ``build(**kwargs) -> List[StructuredTool]``。
    """

    def build(self, **kwargs: Any) -> List[StructuredTool]: ...


def clip_text(text: str, limit: int = 1800) -> str:
    """截断证据文本，超长时附省略标记（唯一实现）。

    ``limit <= 0`` 视为不截断，避免调用方误传时把内容整段吃掉。
    """
    text = (text or "").strip()
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated, {len(text)} characters in full]"


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    """两个实体集合的 Jaccard 重合度（大小写/空白不敏感），任一集合为空返回 0.0。"""
    sa = {str(x).lower().strip() for x in a if x}
    sb = {str(x).lower().strip() for x in b if x}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def build_tool_hint(
    tools: Sequence[Any],
    preferred: Sequence[str] = (),
    *,
    header: str = "Available tools: ",
    max_desc: int = 50,
) -> str:
    """从工具表自动生成工具提示，工具表变化时提示随之变化。

    ``preferred`` 中的工具名前置并标注 ``(preferred)``，其余按工具表原顺序；
    每条附一段截断到 ``max_desc`` 的 description。工具表为空时返回空串。
    """
    pref = [str(p) for p in preferred if p]
    ordered: List[Any] = []
    for p in pref:
        for t in tools:
            if getattr(t, "name", "") == p:
                ordered.append(t)
                break
    ordered += [t for t in tools if getattr(t, "name", "") not in pref]

    parts: List[str] = []
    for t in ordered:
        name = str(getattr(t, "name", "") or "").strip()
        if not name:
            continue
        desc = " ".join(str(getattr(t, "description", "") or "").split())
        if len(desc) > max_desc > 0:
            desc = desc[:max_desc] + "..."
        prefer = name in pref
        if desc:
            parts.append(f"{name} ({desc}{'; preferred' if prefer else ''})")
        else:
            parts.append(f"{name} (preferred)" if prefer else name)
    if not parts:
        return ""
    return header + ", ".join(parts) + "."


def never_raises(fn: F) -> F:
    """保证工具方法「永不抛异常」：失败时返回可读错误字符串。

    ``functools.wraps`` 保留原函数签名，``StructuredTool.from_function`` 据此推导
    参数 schema，因此工具名与参数不变。
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.debug("[tool_protocol] %s 执行失败: %s", getattr(fn, "__name__", "tool"), exc)
            return f"Error: tool execution failed ({type(exc).__name__}): {exc}"

    return wrapper  # type: ignore[return-value]


__all__ = [
    "ToolProvider",
    "clip_text",
    "jaccard",
    "build_tool_hint",
    "never_raises",
]
