"""单篇 KG 缓存命中时，pipeline 必须**什么都不初始化**。

这是"重建全局 KG 为什么慢"的关键：`pipeline.run_paper` 每篇论文都会新建一个
`KGOrchestrator`，而构造 `DedupAgent` 会读整个 `cache/embeddings/embeddings.json`。
如果缓存短路放在智能体构造之后，纯重建（100 篇全部命中）就要重复 100 次这种开销。

本测试断言：命中缓存的那一次调用既没有构造智能体，也没有加载全局 KG。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.config import PipelineConfig  # noqa: E402
from agent.orchestrator import KGOrchestrator  # noqa: E402
from tests.checker import Checker  # noqa: E402

PROBE = "__dsh_cache_probe__"
SUFFIX = "__probe_suffix__"


def main() -> int:
    c = Checker("单篇缓存短路")

    cfg = PipelineConfig()
    final_dir = cfg.path("final")
    raw_dir = cfg.path("processed_ingested").parent.parent / "raw" / "md"
    try:
        raw_dir = ROOT / "data" / "raw" / "md"
    except Exception:
        pass

    kg_file = final_dir / f"{PROBE}_{SUFFIX}_kg.json"
    md_file = raw_dir / f"{PROBE}.md"
    created = []

    try:
        final_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)

        md_file.write_text("# probe\n\nSome text long enough to be a document.\n", encoding="utf-8")
        created.append(md_file)

        kg_file.write_text(
            json.dumps(
                {
                    "knowledge_nodes": [
                        {
                            "id": "ent_probe",
                            "name": "probe",
                            "type": "METHOD",
                            "source_files": [{"file": str(md_file), "chunk_ids": [0]}],
                        }
                    ],
                    "binary_relations": [],
                    "hyperedges": [],
                    "metadata": {"provenance_schema": "nested-v1"},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        created.append(kg_file)

        os.environ["CACHE_SUFFIX"] = SUFFIX
        orch = KGOrchestrator(kg_global_path=str(final_dir / "__dsh_probe_global__.json"))

        c.check("构造 orchestrator 不再急切创建智能体", orch.agents == {}, list(orch.agents))
        c.check(
            "_ensure_agents 幂等且能补齐",
            (orch._ensure_agents(), "dedup" in orch.agents)[1],
            list(orch.agents),
        )

        # 换一个干净实例，验证缓存命中路径什么都不做
        orch2 = KGOrchestrator(kg_global_path=str(final_dir / "__dsh_probe_global__.json"))
        result = asyncio.run(
            orch2.run_pipeline(
                str(md_file), mode="direct", no_dedup=True, no_summarizer=True, no_annotator=True
            )
        )

        c.check("缓存命中时返回缓存的 KG", result.get("knowledge_nodes"), result)
        c.check("缓存命中时**没有**构造任何智能体", orch2.agents == {}, list(orch2.agents))
        c.check("缓存命中时**没有**加载全局 KG", orch2._global_kg_loaded is False)
    finally:
        os.environ.pop("CACHE_SUFFIX", None)
        for p in created:
            try:
                p.unlink()
            except OSError:
                pass

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
