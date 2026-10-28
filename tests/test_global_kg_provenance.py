"""全局 KG 的溯源戳：``metadata.cache_suffix`` 不能被后来的写入者抹掉。

下游（忠实度核验、审计回溯）按这个后缀去 ``data/processed/chunks/<stem>_<后缀>_chunks.json``
取原文。它一旦变成空串，ChunkStore 只能按 stem 猜候选——同一篇文档有十几个配置的分块，
猜错就让整批条目对着错的原文块判定，忠实率被系统性拉低。

真实故障：批处理路径（``pipeline.py``）先把真实后缀写进全局 KG，随后 ``_run_global_dedup``
在**另一个** orchestrator 上跑、那里 ``CACHE_SUFFIX`` 未设，于是把后缀覆盖成了空串。
因此 Q1/P4（不做全局去重）后缀完好，Q2–Q8 的全局图后缀全是空的。
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.orchestrator import KGOrchestrator  # noqa: E402
from tests.checker import Checker  # noqa: E402


def _orch(tmp: Path) -> KGOrchestrator:
    orch = KGOrchestrator(kg_global_path=str(tmp / "kg_global.json"))
    return orch


def main() -> int:
    c = Checker("全局 KG 溯源戳（cache_suffix 不被抹掉）")
    tmp = Path(tempfile.mkdtemp(prefix="prov_"))
    saved = os.environ.pop("CACHE_SUFFIX", None)
    try:
        # 1. 已有真实后缀时，后写入者（另一个 orchestrator）不能清空它
        orch = _orch(tmp)
        orch._global_kg = {
            "knowledge_nodes": [],
            "binary_relations": [],
            "hyperedges": [],
            "metadata": {"cache_suffix": "abl_Q8_agent"},
        }
        orch._stamp_global_metadata()
        got = (orch._global_kg.get("metadata") or {}).get("cache_suffix")
        c.check("已有非空 cache_suffix 时不被覆盖成空串", got == "abl_Q8_agent", got)

        # 2. 环境变量里有值、图里没有时，要补进去
        orch2 = _orch(tmp)
        orch2._global_kg = {
            "knowledge_nodes": [],
            "binary_relations": [],
            "hyperedges": [],
            "metadata": {},
        }
        os.environ["CACHE_SUFFIX"] = "abl_Q4_direct"
        orch2._stamp_global_metadata()
        got2 = (orch2._global_kg.get("metadata") or {}).get("cache_suffix")
        c.check("空后缀能从 CACHE_SUFFIX 补上", got2 == "abl_Q4_direct", got2)

        # 3. 两边都没有时键要存在（下游按键判断"有没有写"）
        orch3 = _orch(tmp)
        orch3._global_kg = {
            "knowledge_nodes": [],
            "binary_relations": [],
            "hyperedges": [],
            "metadata": {},
        }
        os.environ.pop("CACHE_SUFFIX", None)
        orch3._stamp_global_metadata()
        md3 = orch3._global_kg.get("metadata") or {}
        c.check("都没有时 cache_suffix 键仍存在", "cache_suffix" in md3, list(md3))
        c.check(
            "其它溯源字段仍然写上了",
            bool(md3.get("provenance_schema")) and "built_at" in md3,
            sorted(md3),
        )
    finally:
        if saved is not None:
            os.environ["CACHE_SUFFIX"] = saved
        for p in tmp.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            tmp.rmdir()
        except OSError:
            pass

    # 4. 单智能体基线也必须给全局图打这个戳（它不经过 KGOrchestrator）
    src = (ROOT / "scripts" / "kg" / "single_agent_baseline.py").read_text(encoding="utf-8")
    c.check(
        "单智能体基线的全局图写了 metadata.cache_suffix",
        'setdefault("metadata", {})["cache_suffix"]' in src
        and "chunk_dump_suffix=chunk_suffix" in src,
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
