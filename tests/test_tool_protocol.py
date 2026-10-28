"""共享工具协议层 ``agent/validation/tool_protocol.py`` 的回归测试。

锁死四件事：

1. ``clip_text``：截断 + 省略标记，且外部 / 内部两侧只是默认长度不同；
2. ``jaccard``：完全重合 = 1、无交集 = 0、空集不炸（此前三处各写一份）；
3. ``build_tool_hint``：提示由工具表（name + description）生成，工具表变则提示变；
4. **内部工具的「永不抛异常」契约**：喂一个任何属性都抛异常的假 KG，
   7 个工具都必须返回可读错误字符串，而不是把异常冒泡进 ReAct 循环。

不带 pytest 依赖，与 tests/ 下其他测试一致：``python tests/test_tool_protocol.py``。
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.reasoning import internal_tools as int_tools  # noqa: E402
from agent.reasoning.internal_tools import InternalEvidenceTools  # noqa: E402
from agent.validation import external_tools as ext_tools  # noqa: E402
from agent.validation.external_tools import ExternalEvidenceTools  # noqa: E402
from agent.validation.tool_protocol import (  # noqa: E402
    ToolProvider,
    build_tool_hint,
    clip_text,
    jaccard,
)
from tests.checker import Checker  # noqa: E402


class _BoomKG:
    """任何属性访问都返回一个「一调用就抛异常」的假 KG。"""

    def __getattr__(self, name: str) -> Any:
        def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("kg unavailable")

        return _boom


class _BoomChunks:
    """原文分块存储的故障替身。"""

    def search(self, *_a: Any, **_k: Any) -> Any:
        raise RuntimeError("chunk store unavailable")

    def get_chunks(self, *_a: Any, **_k: Any) -> Any:
        raise RuntimeError("chunk store unavailable")


class _FakeTool:
    """最小工具替身：只需要 name + description。"""

    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description


def main() -> int:
    c = Checker("共享工具协议 tool_protocol")

    # ------------------------------------------------------------------
    # 1. clip_text：截断 + 省略标记
    # ------------------------------------------------------------------
    long_text = "x" * 50
    clipped = clip_text(long_text, 10)
    c.check(
        "超长文本被截断到 limit",
        clipped.startswith("x" * 10) and "truncated" in clipped and "50" in clipped,
        clipped,
    )
    c.check("未超长文本原样返回", clip_text("short", 10) == "short")
    c.check("两侧空白被 strip", clip_text("  a  ", 10) == "a")
    c.check("limit<=0 视为不截断", clip_text(long_text, 0) == long_text)
    c.check("None 安全返回空串", clip_text(None) == "")  # type: ignore[arg-type]

    # 工具层不再自带截断：返回什么就交给调用方什么。以前外部默认切 3500、内部切 1800，
    # 一条带编号的可引用记录被切在句子中间，模型只能转述，审计也核不上出处。
    c.check(
        "外部工具没有 _clip（检索结果原样返回）",
        not hasattr(ext_tools, "_clip") and "MAX_EVIDENCE_CHARS" not in vars(ext_tools),
    )
    c.check("内部工具没有 _clip（图谱记录原样返回）", not hasattr(int_tools, "_clip"))

    # ------------------------------------------------------------------
    # 2. jaccard：完全重合 / 无交集 / 空集
    # ------------------------------------------------------------------
    c.check("完全重合（大小写不敏感）= 1", jaccard(["A", "B"], ["a", "b"]) == 1.0)
    c.check("无交集 = 0", jaccard(["A"], ["B"]) == 0.0)
    c.check(
        "空集不炸且为 0",
        jaccard([], ["A"]) == 0.0
        and jaccard(["A"], []) == 0.0
        and jaccard([], []) == 0.0
        and jaccard(["", None], []) == 0.0,
    )  # type: ignore[list-item]
    c.check("部分重合 = 1/3", abs(jaccard(["A", "B"], ["B", "C"]) - 1 / 3) < 1e-9)
    c.check("内部 _jaccard 别名就是共享实现", int_tools._jaccard is jaccard)

    # ------------------------------------------------------------------
    # 3. build_tool_hint：工具表变则提示变
    # ------------------------------------------------------------------
    t1 = [_FakeTool("alpha", "第一类证据"), _FakeTool("beta", "第二类证据")]
    h1 = build_tool_hint(t1, preferred=("beta",))
    c.check("hint 覆盖整张工具表", "alpha" in h1 and "beta" in h1, h1)
    c.check(
        "preferred 前置并标注 preferred",
        h1.index("beta") < h1.index("alpha") and "; preferred" in h1,
        h1,
    )
    c.check("description 进入 hint", "第二类证据" in h1, h1)
    h2 = build_tool_hint(t1 + [_FakeTool("gamma", "第三类证据")])
    c.check("工具表变则 hint 变", h2 != h1 and "gamma" in h2, h2)
    c.check("空工具表返回空串", build_tool_hint([]) == "")
    c.check("ToolProvider 声明了 build", callable(getattr(ToolProvider, "build", None)))

    owner = InternalEvidenceTools(kg=_BoomKG(), chunk_store=_BoomChunks(), doc_scope=["f.md"])
    internal_tools = owner.build()
    expected_names = [
        "find_relation",
        "find_path",
        "find_hyperedge",
        "get_entity",
        "get_neighborhood",
        "get_source_chunk",
        "search_corpus",
        "context_window",
        "semantic_search",
    ]
    c.check(
        "内部工具名与顺序（原有 7 个保持，find_path 紧随 find_relation，semantic_search 收尾）",
        [t.name for t in internal_tools] == expected_names,
        [t.name for t in internal_tools],
    )
    real_hint = build_tool_hint(internal_tools, preferred=("find_relation",))
    c.check(
        "真实工具表生成的 hint 含全部工具",
        all(n in real_hint for n in expected_names) and "preferred" in real_hint,
        real_hint[:160],
    )
    ext_params = inspect.signature(ExternalEvidenceTools.build).parameters
    int_params = inspect.signature(InternalEvidenceTools.build).parameters
    c.check(
        "外部 build 满足 ToolProvider（enable_web_search）",
        "enable_web_search" in ext_params,
        list(ext_params),
    )
    c.check(
        "内部 build 满足 ToolProvider（无必填参数）",
        [p.name for p in int_params.values() if p.name != "self"] == [],
        list(int_params),
    )

    # ------------------------------------------------------------------
    # 4. 内部工具异常兜底：假 KG / 假分块存储
    # ------------------------------------------------------------------
    cases: List[Dict[str, Any]] = [
        {"name": "find_relation", "call": lambda: owner.find_relation("a", "r", "b")},
        {"name": "find_hyperedge", "call": lambda: owner.find_hyperedge("a, b", "d")},
        {"name": "get_entity", "call": lambda: owner.get_entity("a")},
        {"name": "get_neighborhood", "call": lambda: owner.get_neighborhood("a")},
        {"name": "get_source_chunk", "call": lambda: owner.get_source_chunk("f.md", 0)},
        {"name": "search_corpus", "call": lambda: owner.search_corpus("q")},
        {"name": "context_window", "call": lambda: owner.context_window("f.md", 0)},
    ]
    bad: List[str] = []
    for case in cases:
        try:
            out = case["call"]()
        except Exception as exc:  # 兜底失败 = 契约被打破
            bad.append(f"{case['name']} 抛异常: {exc!r}")
            continue
        if not (isinstance(out, str) and out.startswith("Error")):
            bad.append(f"{case['name']} 未返回错误字符串: {out!r}")
    c.check("KG / 分块存储抛异常时，全部内部工具都返回错误字符串", not bad, bad)

    tool_map = {t.name: t for t in internal_tools}
    invoked = tool_map["find_relation"].invoke({"head": "a", "relation": "r", "tail": "b"})
    c.check(
        "StructuredTool.invoke 路径同样不抛异常",
        isinstance(invoked, str) and invoked.startswith("Error"),
        invoked,
    )

    sig = inspect.signature(owner.find_relation)
    c.check(
        "装饰器保留原签名（schema 不变；relation 现在是可选提示，不再要求模型先编一个）",
        list(sig.parameters) == ["head", "tail", "relation"],
        str(sig),
    )
    c.check(
        "find_path 走同一套 BFS 接口且签名稳定",
        list(inspect.signature(owner.find_path).parameters) == ["head", "tail", "max_depth"],
        str(inspect.signature(owner.find_path)),
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
