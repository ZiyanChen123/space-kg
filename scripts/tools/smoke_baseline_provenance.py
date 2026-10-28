#!/usr/bin/env python
"""基线「分块级溯源」改造的离线冒烟测试（不调 LLM、不占 GPU）。

为什么要有这个脚本
------------------
忠实度核验要求每个知识单元能回溯到「它出自哪一块原文」。两个基线的适配层原先
只标来源文档、``chunk_ids`` 留空，核验解析不到分块。改造（给 KARMA 的
``KGEntity``/``KnowledgeTriple`` 加 ``source_segments``、给 kg-gen 改成逐块
``generate``）必须能在**不跑 20~73 小时 GPU 重跑**的前提下验证接线是否正确，
否则一旦有错，全量重跑白跑一趟。

两段各自独立，缺依赖的环境会自动跳过该段：
  * KARMA 段   → langgraph_env（karma 包）
  * kg-gen 段  → kggen_env2（kg_gen 包）
LLM 全部用假的 ``generate``/结果对象替代，只验证「下标有没有一路带到 KG 条目」。

用法::

    # 集群上
    ~/miniconda3/envs/langgraph_env/bin/python scripts/tools/smoke_baseline_provenance.py
    ~/kggen_env2/bin/python scripts/tools/smoke_baseline_provenance.py
"""

import json
import sys
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ok = True
skipped: list = []


def check(name, cond, extra=""):
    global ok
    print(("  PASS " if cond else "  FAIL ") + name + ((" | " + str(extra)) if extra else ""))
    if not cond:
        ok = False


def skip(section: str, why: str) -> None:
    """本环境缺依赖 → 记为跳过（另一段仍要照跑，两个环境合起来才是完整覆盖）。"""
    skipped.append(section)
    print(f"  SKIP {section}：{why}")


def main() -> int:
    global ok

    # ======================================================================
    # 1) KARMA：段落下标能否从抽取一路带到 KG 条目
    # ======================================================================
    print("[1] KARMA 溯源链路")
    try:
        from karma.core.data_structures import KGEntity, KnowledgeTriple
        from karma.agents.entity_extraction.agent import EntityExtractionAgent as EEA
        from karma.agents.relationship_extraction.agent import RelationshipExtractionAgent  # noqa: F401

        check("KGEntity 默认 source_segments 为空", KGEntity(entity_id="a").source_segments == [])
        check(
            "KnowledgeTriple 默认 source_segments 为空",
            KnowledgeTriple(head="a", relation="r", tail="b").source_segments == [],
        )
        check("_split_segment_item 解析元组", EEA._split_segment_item((7, "t")) == (7, "t"))
        check("_split_segment_item 兼容裸串", EEA._split_segment_item("t") == (None, "t"))

        # 模拟 process() 的并发映射 + 跨段去重
        summaries = ["seg0 text", "", "seg2 text", "[LOW CONTENT]"]
        usable = [
            (i, s)
            for i, s in enumerate(summaries)
            if s and s not in ("[OMITTED - Low Relevance]", "[LOW CONTENT]")
        ]
        check("usable 保留了原始下标", [i for i, _ in usable] == [0, 2], usable)

        ents = [KGEntity(entity_id="SANS", name="SANS", source_segments=[i]) for i, _ in usable]
        seen = {}
        from karma.core.data_structures import union_segments

        for e in ents:
            k = e.name.lower()
            if k in seen:
                union_segments(seen[k], e)
            else:
                seen[k] = e
        check(
            "跨段去重后来源取并集",
            seen["sans"].source_segments == [0, 2],
            seen["sans"].source_segments,
        )

        # 关系去重：保留高置信度那条，但把另一条的段号并进来
        rels = [
            KnowledgeTriple(head="a", relation="r", tail="b", confidence=0.4, source_segments=[1]),
            KnowledgeTriple(head="a", relation="r", tail="b", confidence=0.9, source_segments=[5]),
        ]
        uniq = {}
        for r in rels:
            key = f"{r.head.lower()}__{r.relation.lower()}__{r.tail.lower()}"
            if key not in uniq:
                uniq[key] = r
            elif r.confidence > uniq[key].confidence:
                union_segments(r, uniq[key])
                uniq[key] = r
            else:
                union_segments(uniq[key], r)
        kept = list(uniq.values())[0]
        check(
            "关系去重保留高置信度且并集段号",
            kept.confidence == 0.9 and kept.source_segments == [5, 1],
            (kept.confidence, kept.source_segments),
        )
    except Exception as e:
        check("KARMA 数据结构可导入", False, f"{type(e).__name__}: {e}")

    # karma_baseline 的落盘函数
    try:
        import karma_baseline as KB

        class FakeResult:
            relevant_segments = [
                {"position": 0, "text": "第一段原文"},
                {"position": 1, "text": ""},  # 空段必须占位，不能挤掉下标
                {"position": 2, "text": "第三段原文"},
            ]
            metrics = None
            aligned_entities = [KGEntity(entity_id="E1", name="Bone", source_segments=[0, 2])]
            integrated_triples = [
                KnowledgeTriple(
                    head="Bone", relation="decreases", tail="Density", source_segments=[2]
                )
            ]

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "chunks"
            r = KB.karma_to_kg(
                FakeResult(), "/tmp/10.1002_abc.md", chunk_dir=cdir, cache_suffix="abl_karma"
            )
            check(
                "写出的分块数=段落数（空段占位）",
                (cdir / "10.1002_abc_abl_karma_chunks.json").exists(),
            )
            data = json.loads(
                (cdir / "10.1002_abc_abl_karma_chunks.json").read_text(encoding="utf-8")
            )
            check("分块下标连续", [c["chunk_index"] for c in data["chunks"]] == [0, 1, 2])
            check("第 3 段文本正确", data["chunks"][2]["text"] == "第三段原文")
            check(
                "实体带上 chunk_ids",
                r["knowledge_nodes"][0]["source_files"][0]["chunk_ids"] == [0, 2],
                r["knowledge_nodes"][0]["source_files"],
            )
            check(
                "关系带上 chunk_ids",
                r["binary_relations"][0]["source_files"][0]["chunk_ids"] == [2],
                r["binary_relations"][0]["source_files"],
            )
            check("metadata 写了 cache_suffix", r["metadata"].get("cache_suffix") == "abl_karma")
    except Exception as e:
        check("karma_baseline 落盘链路", False, f"{type(e).__name__}: {e}")

    # ======================================================================
    # 2) kg-gen：切块函数一致性 + 逐块生成的溯源接线（mock 掉 LLM）
    # ======================================================================
    print("[2] kg-gen 溯源链路")
    try:
        from kg_gen.utils.chunk_text import chunk_text

        txt = (
            (ROOT / "data/raw/md")
            .glob("*.md")
            .__next__()
            .read_text(encoding="utf-8", errors="ignore")
        )
        chunks = chunk_text(txt, 3000)
        check("chunk_text 可调用", len(chunks) > 0, f"{len(chunks)} 块")
        check(
            "每块不超 3000 字符（除超长句回退）",
            all(len(c) <= 3000 for c in chunks),
            max(len(c) for c in chunks),
        )
    except ModuleNotFoundError as e:
        skip("kg-gen 段", f"本环境没有 kg_gen（{e}）；请改用 ~/kggen_env2/bin/python 跑")
    except Exception as e:
        check("kg_gen chunk_text 可用", False, f"{type(e).__name__}: {e}")

    try:
        import kg_gen_baseline as KGB

        class FakeKG:
            """假的 KGGen：按块号返回可预测的实体/关系，用来验证归属接线。"""

            def generate(self, input_data, chunk_size=None, **kw):
                # 逐块调用必须传 chunk_size=None，否则 kg-gen 会再切一次
                assert chunk_size is None, f"chunk_size 应为 None，实际 {chunk_size}"
                m = re.search(r"#(\d+)", input_data)
                idx = int(m.group(1)) if m else 0
                return type(
                    "G",
                    (),
                    {
                        "entities": {f"E{idx}", "SHARED"},
                        "relations": {
                            (f"E{idx}", "relates_to", "SHARED"),
                            ("SHARED", "same_as", "SHARED"),
                        },
                        "edges": {"relates_to", "same_as"},
                    },
                )()

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "chunks"
            # chunk_size=None → 整篇当一块
            graph, chunks, ent_src, rel_src = KGB.generate_chunked(
                FakeKG(), "chunk #0 " + "x " * 50, None
            )
            check("不切块时只有 1 块", len(chunks) == 1, len(chunks))

            # 手喂 3 块（绕过 chunk_text 直接验证归属接线）
            chunks = [f"chunk #{i}" for i in range(3)]
            ents, rels, es, rs = set(), set(), {}, {}
            for i, c in enumerate(chunks):
                g = FakeKG().generate(input_data=c)
                for name in g.entities:
                    ents.add(name)
                    es.setdefault(name.lower(), set()).add(i)
                for r in g.relations:
                    rels.add(r)
                    rs.setdefault(tuple(x.lower() for x in r), set()).add(i)
            check("SHARED 实体归属 3 块", es.get("shared") == {0, 1, 2}, es.get("shared"))
            check("E0 实体只归属 0 块", es.get("e0") == {0}, es.get("e0"))
            check("共同关系归属 3 块", rs.get(("shared", "same_as", "shared")) == {0, 1, 2})
            graph = type(
                "G", (), {"entities": ents, "relations": rels, "edges": {r[1] for r in rels}}
            )()

            res = KGB.kggen_to_kg(
                graph,
                "/tmp/10.1002_xyz.md",
                ent_src=es,
                rel_src=rs,
                chunks=chunks,
                chunk_dir=cdir,
                cache_suffix="kggen_baseline",
            )
            nodes = {n["name"]: n["source_files"][0]["chunk_ids"] for n in res["knowledge_nodes"]}
            check(
                "SHARED 节点 chunk_ids=[0,1,2]",
                nodes.get("SHARED") == [0, 1, 2],
                nodes.get("SHARED"),
            )
            check("E1 节点 chunk_ids=[1]", nodes.get("E1") == [1], nodes.get("E1"))
            relmap = {
                (b["head"], b["relation"], b["tail"]): b["source_files"][0]["chunk_ids"]
                for b in res["binary_relations"]
            }
            check("关系溯源写入", relmap.get(("E2", "relates_to", "SHARED")) == [2], relmap)
            check("分块缓存落盘", (cdir / "10.1002_xyz_kggen_baseline_chunks.json").exists())
            check("metadata cache_suffix", res["metadata"].get("cache_suffix") == "kggen_baseline")
    except ModuleNotFoundError as e:
        skip("kg_gen_baseline 落盘链路", f"本环境没有 kg_gen（{e}）")
    except Exception as e:
        import traceback

        traceback.print_exc()
        check("kg_gen_baseline 落盘链路", False, f"{type(e).__name__}: {e}")

    if skipped:
        print(f"\n跳过 {len(skipped)} 段（换另一个环境补跑即可）")
    print("RESULT:", "ALL PASS" if ok else "HAS FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
