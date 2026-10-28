"""kg-gen 基线适配层（`kg_gen_baseline.py`）的回归测试。

**不依赖 kg_gen 本体**：适配层把 KGGen 的产物翻译成项目统一的 KG 结构，翻译函数只
按属性名取字段（``getattr``），所以用 ``SimpleNamespace`` 造一个假 Graph 就能覆盖。

要钉住三件事 —— 它们决定 Table 7 里 kg-gen 那一列的数字是不是诚实的：
1. 端点补全与大小写归一（kg-gen 的 relations 里可能出现 entities 没登记的端点）；
2. 三处缺口必须**显式标注**，不能伪装成实测值：类型落 ``Other``、``normalized_id`` 为
   ``N/A``、三维质量分置占位值且 ``has_* = False``（后者让对比表判为 N/A（占位））；
3. 不支持超边 → ``hyperedges`` 恒空。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402


def _load(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_timeout_patch(c, kg_gen_baseline) -> None:
    """用假 dspy 模块验证超时补丁（本机不装 dspy 也能测）。

    背景：kg-gen 自己 new ``dspy.LM(...)`` 且不透出超时，而 dspy 默认 read 超时
    只有 600s；本地 9B 抽一个块常要十几分钟，于是整篇报
    ``read timed out waiting for headers``（实测 12 小时 5 篇全挂）。
    """
    import types

    fake = types.ModuleType("dspy")
    seen: dict = {}

    class LM:  # noqa: N801 - 冒充 dspy.LM
        def __init__(self, model=None, **kwargs):
            seen.clear()
            seen.update(kwargs)
            seen["model"] = model

    fake.LM = LM  # type: ignore[attr-defined]
    real = sys.modules.get("dspy")
    sys.modules["dspy"] = fake
    try:
        kg_gen_baseline._raise_dspy_read_timeout(1800.0)

        LM(model="openai/qwen3.5:9b")
        c.check("补丁给没传 timeout 的 dspy.LM 注入超时", seen.get("timeout") == 1800.0, seen)

        LM(model="openai/qwen3.5:9b", timeout=42)
        c.check("调用方显式传的 timeout 不被覆盖", seen.get("timeout") == 42, seen)

        # 幂等：重复调用不应层层包裹、把值改掉
        kg_gen_baseline._raise_dspy_read_timeout(9999.0)
        LM(model="openai/qwen3.5:9b")
        c.check("重复打补丁不会叠加", seen.get("timeout") == 1800.0, seen)
    finally:
        if real is None:
            sys.modules.pop("dspy", None)
        else:
            sys.modules["dspy"] = real


def main() -> int:
    c = Checker("kg-gen 基线适配层")

    kg_gen_baseline = _load("kg_gen_baseline.py", "kg_gen_baseline")
    baseline_comparison = _load("scripts/evaluation/baseline_comparison.py", "baseline_comparison")

    graph = SimpleNamespace(
        entities={"IL-6", "bone loss", "tNF-alpha", "IL-6"},
        edges={"causes", "promotes"},
        relations={("IL-6", "causes", "bone loss"), ("TNF-alpha", "promotes", "bone loss")},
        entity_clusters={"il6": {"IL-6"}},
        edge_clusters={},
    )
    res = kg_gen_baseline.kggen_to_kg(graph, "data/raw/md/foo.md")
    nodes = res["knowledge_nodes"]
    rels = res["binary_relations"]

    c.check("实体去重后为 3 个（IL-6 大小写重复只留一个）", len(nodes) == 3, len(nodes))
    c.check(
        "关系端点会补进实体表（TNF-alpha 只出现在 relations 里）",
        "TNF-alpha" in {n["name"] for n in nodes},
    )
    c.check(
        "二元关系 2 条、超边 0 条（kg-gen 不支持超边）",
        len(rels) == 2 and len(res["hyperedges"]) == 0,
    )
    c.check("kg-gen 无类型体系 → 全部落兜底类别 Other", {n["type"] for n in nodes} == {"Other"})
    c.check(
        "kg-gen 不做本体映射 → normalized_id 为 N/A", {n["normalized_id"] for n in nodes} == {"N/A"}
    )
    c.check(
        "三维质量分是占位值且 has_* 全为 False（实体）",
        all(
            n["quality"]["has_confidence"] is False
            and n["quality"]["has_clarity"] is False
            and n["quality"]["has_relevance"] is False
            for n in nodes
        ),
    )
    c.check(
        "三维质量分是占位值且 has_* 全为 False（二元关系）",
        all(
            r["has_confidence"] is False
            and r["has_clarity"] is False
            and r["has_relevance"] is False
            for r in rels
        ),
    )
    c.check(
        "来源只标到文档级（chunk_ids 为空）",
        nodes[0]["source_files"] == [{"file": "foo.md", "chunk_ids": []}],
    )
    c.check(
        "关系端点类型同样是 Other",
        {r["head_type"] for r in rels} | {r["tail_type"] for r in rels} == {"Other"},
    )
    c.check(
        "统计块口径与项目一致",
        res["statistics"]["total_entities"] == 3
        and res["statistics"]["total_binary_relations"] == 2
        and res["statistics"]["total_hyperedges"] == 0,
    )

    # 关键：对比表必须把这些占位值判为 N/A（占位），不能算进均值
    c.check(
        "对比表把 kg-gen 的实体质量分识别为占位值",
        baseline_comparison._placeholder_mask(res, "entity", "confidence") is True,
    )
    c.check(
        "对比表把 kg-gen 的二元关系质量分识别为占位值",
        baseline_comparison._placeholder_mask(res, "binary", "relevance") is True,
    )

    # 适配层自身的口径：模型串与 api_base 的拼法
    c.check(
        "LiteLLM 模型串为 {provider}/{model}",
        kg_gen_baseline.litellm_model_string("openai", "qwen3.5:9b") == "openai/qwen3.5:9b",
    )
    c.check(
        "模型串已带 provider 前缀时不重复拼",
        kg_gen_baseline.litellm_model_string("openai", "openai/x") == "openai/x",
    )
    c.check(
        "openai provider 保留 /v1（Ollama 的 OpenAI 兼容口）",
        kg_gen_baseline.litellm_api_base("http://h:11434/v1", "openai") == "http://h:11434/v1",
    )
    c.check(
        "ollama_chat provider 去掉 /v1（走原生 /api/chat）",
        kg_gen_baseline.litellm_api_base("http://h:11434/v1", "ollama_chat") == "http://h:11434",
    )

    # Table 7 的列必须接上 kg-gen
    c.check(
        "baseline_comparison 支持 --kg-gen 列",
        any("--kg-gen" in a for a in baseline_comparison.main.__doc__ or [])
        or "kg_gen" in baseline_comparison.main_async.__code__.co_names
        or "--kg-gen"
        in (ROOT / "scripts" / "evaluation" / "baseline_comparison.py").read_text(encoding="utf-8"),
    )

    _check_timeout_patch(c, kg_gen_baseline)

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
