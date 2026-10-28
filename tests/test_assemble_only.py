"""拼装阶段（--assemble-only）与三项护栏的接线测试。

锁死五件事：

1. **入口存在**：``Pipeline.run_assemble_only`` 与 CLI 的 ``--assemble-only`` 都在，
   且与 ``--force`` 互斥（force 会重新抽取、调 LLM，二者语义冲突）；
2. **冲突判定缓存**：``content_key`` 同内容同键、异内容异键；``VerdictCache`` 能跨实例
   落盘复用（这是"重建只付一次 LLM 成本"的前提）；``reset_verdict_cache`` 可换实例；
3. **嵌入硬护栏**：``use_embedding=False`` 时 ``assert_embeddings_ready`` 必须抛错，
   不允许静默退回字符相似度；
4. **版本戳**：``PIPELINE_VERSION`` 存在，且全局图写出路径会写 ``pipeline_version`` /
   ``built_at``；
5. **本模块已注册进 run_all**，否则它永远不会被跑到。

不需要真实语料、LLM 或嵌入服务。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.core.dedup import DedupAgent  # noqa: E402
from agent.core.verdict_cache import (  # noqa: E402
    VerdictCache,
    content_key,
    get_verdict_cache,
    reset_verdict_cache,
)
from agent.data_types import PIPELINE_VERSION  # noqa: E402
from tests.checker import Checker  # noqa: E402
import pipeline as pipeline_mod  # noqa: E402


def check_entry(c: Checker) -> None:
    src = (ROOT / "pipeline.py").read_text(encoding="utf-8")
    cls = getattr(pipeline_mod, "Pipeline", None)
    c.check("Pipeline 类存在", cls is not None)
    c.check("run_assemble_only 方法存在", cls is not None and hasattr(cls, "run_assemble_only"))
    c.check("CLI 暴露 --assemble-only", '"--assemble-only"' in src or "'--assemble-only'" in src)
    c.check("与 --force 互斥的护栏在源码里", "互斥" in src and "RuntimeError" in src)
    c.check(
        "复用了既有合并入口而非另写一份",
        "merge_paper_to_global" in src and "_run_global_dedup" in src,
    )


def check_verdict_cache(c: Checker) -> None:
    k1 = content_key("binary", ["IL-6", "inhibits", "STAT3"])
    k2 = content_key("binary", ["IL-6", "inhibits", "STAT3"])
    k3 = content_key("binary", ["IL-6", "activates", "STAT3"])
    k4 = content_key("hyperedge", ["IL-6", "inhibits", "STAT3"])
    c.check("同内容 → 同键", k1 == k2)
    c.check("异内容 → 异键", k1 != k3)
    c.check("异类型 → 异键", k1 != k4)

    with tempfile.TemporaryDirectory() as tmp:
        cache = VerdictCache(cache_dir=Path(tmp))
        c.check("新缓存为空", cache.size == 0)
        cache.set(k1, {"retain": [0], "reason": "unit-test"})
        c.check("set 后命中", cache.get(k1) == {"retain": [0], "reason": "unit-test"})
        c.check("未写入的键返回 None", cache.get(k3) is None)
        cache.save()
        reopened = VerdictCache(cache_dir=Path(tmp))
        c.check("跨实例落盘复用（重建零 LLM 成本的前提）", reopened.get(k1) is not None)

    original = get_verdict_cache()
    probe = VerdictCache(cache_dir=Path(tempfile.gettempdir()) / "verdict_cache_test")
    reset_verdict_cache(probe)
    c.check("reset 可换实例", get_verdict_cache() is probe)
    reset_verdict_cache(original)
    c.check("可还原原实例", get_verdict_cache() is original)


def check_embedding_guard(c: Checker) -> None:
    agent = object.__new__(DedupAgent)
    agent.use_embedding = False
    try:
        agent.assert_embeddings_ready()
        raised = False
    except RuntimeError:
        raised = True
    c.check("嵌入未启用时抛错（不静默降级）", raised)
    c.check(
        "护栏在源码里显式说明禁止静默降级", "静默降级" in DedupAgent.assert_embeddings_ready.__doc__
    )


def check_version_stamp(c: Checker) -> None:
    c.check(
        "PIPELINE_VERSION 是非空字符串",
        isinstance(PIPELINE_VERSION, str) and bool(PIPELINE_VERSION.strip()),
    )
    src = (ROOT / "agent" / "orchestrator.py").read_text(encoding="utf-8")
    c.check("全局图写入 pipeline_version", "pipeline_version" in src)
    c.check("全局图写入 built_at", "built_at" in src)


def check_registered(c: Checker) -> None:
    src = (ROOT / "tests" / "run_all.py").read_text(encoding="utf-8")
    c.check("run_all 已注册本模块", "test_assemble_only" in src)


def main() -> int:
    c = Checker("拼装阶段与护栏")
    check_entry(c)
    check_verdict_cache(c)
    check_embedding_guard(c)
    check_version_stamp(c)
    check_registered(c)
    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
