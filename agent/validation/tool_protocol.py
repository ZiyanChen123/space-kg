"""tool_protocol.py — 核验工具集的统一协议与共享实现。

本模块是「工具层公共逻辑」的唯一实现，供两侧工具集共用：

- ``agent/validation/external_tools.py`` —— 外部知识库工具（``check_*`` 命名）
- ``agent/reasoning/internal_tools.py`` —— 知识超图工具（``find_*`` 命名）

它收拢了此前各自复制 / 内联的三类逻辑：

1. **证据文本截断** ``clip_text``：外部侧 limit=3500、内部侧 limit=1800，
   此前是两个逐字相同的 ``_clip``，差别只在默认长度；
2. **集合重合度** ``jaccard``：此前 ``internal_tools`` / ``executor`` 各有一份
   （``kg_interface.search_hyperedges`` 里还有一份内联同式，但那个文件不在本次
   改动范围内，保持原样）；
3. **工具提示词** ``build_tool_hint``：从工具表（每个工具自带 name + description）
   自动生成「可使用工具」提示，工具表变则提示变，不再三处硬编码工具名清单。

并定义最小工具提供者协议 :class:`ToolProvider`：外部
``build(enable_web_search: bool = True)`` 与内部 ``build()`` 都满足它，
调用点无需任何改动。

.. note::
   两侧工具**命名刻意不对称，不要"统一"**：

   - 外部用 ``check_*``、内部用 ``find_*``。提示词、LLM 缓存与外部调用方
     都写死了这些名字，改名会同时破坏提示效果与磁盘缓存命中；
   - ``check_hyperedge`` 要求 **≥3** 个成员实体（外部本体/图谱对超边的定义），
     而 ``find_hyperedge`` 允许 **≥2** —— 本 KG 里存在退化的二元超边记录，
     内部核验需要能查到它们。这个差异是刻意的，不是笔误。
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

    满足方：

    - ``ExternalEvidenceTools.build(enable_web_search: bool = True)``
    - ``InternalEvidenceTools.build()``

    两者都是 ``build(**kwargs) -> List[StructuredTool]``。本协议只声明这一
    形状（供类型检查与文档用），不改变任何现有调用点的调用方式。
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
    """两个实体集合的 Jaccard 重合度（大小写/空白不敏感）。

    任一集合为空时返回 0.0（旧实现有的会除零、有的返回 0，统一为不抛异常）。
    """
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
    """从工具表自动生成工具提示。

    工具表变化（增删工具、开关 web_search）时提示随之变化，不需要再维护
    任何硬编码的工具名清单。``preferred`` 中的工具名会被前置并标注
    ``(preferred)``，其余工具按工具表原顺序列出；每条附一段截断的
    description（截断长度 ``max_desc``）。工具表为空时返回空串。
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

    外部工具集的每个方法都自带 try/except，内部工具集此前没有兜底，
    KG 一抛异常就冒泡进 ReAct 循环、直接打断整条核验。用本装饰器统一兜底。
    ``functools.wraps`` 保留原函数签名，``StructuredTool.from_function``
    据此推导参数 schema，因此工具名与参数不变。
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - 契约要求吞掉一切异常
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
