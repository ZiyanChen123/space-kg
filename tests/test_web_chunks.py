"""Web 端「查看原始分块」链路：/api/kg/entity + /api/kg/chunks。

用临时 KG + 临时分块缓存跑，不需要 data/final 或 data/processed。
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402

KG = {
    "knowledge_nodes": [
        {
            "id": "ent_3818a022ff7b",
            "name": "thrombosis",
            "type": "DISEASE",
            "description": "血管内血栓形成",
            "evidence_sentence": "Thrombosis was observed.",
            "quality": {"confidence": 0.8, "clarity": 0.7, "relevance": 0.9},
            "source_files": [{"file": "data/raw/md/a.md", "chunk_ids": [3, 4]}],
        },
        {
            "id": "ent_2",
            "name": "microgravity",
            "type": "ENVIRONMENTAL_FACTOR",
            "quality": {},
            "source_files": [{"file": "data/raw/md/a.md", "chunk_ids": [1]}],
        },
        {
            "id": "ent_3",
            "name": "bone loss",
            "type": "PHENOTYPE",
            "quality": {},
            "source_files": [{"file": "data/raw/md/b.md", "chunk_ids": [9]}],
        },
    ],
    "binary_relations": [
        {
            "id": "bin_1",
            "head": "microgravity",
            "relation": "causes",
            "tail": "bone loss",
            "confidence": 0.7,
            "evidence_sentence": "Microgravity causes bone loss.",
            "source_files": [{"file": "data/raw/md/b.md", "chunk_ids": [9]}],
        },
    ],
    "hyperedges": [
        {
            "id": "hyper_1",
            "entities": ["microgravity", "bone loss", "thrombosis"],
            "description": "共同过程",
            "confidence": 0.6,
            "source_files": [{"file": "data/raw/md/a.md", "chunk_ids": [3]}],
        },
    ],
    "metadata": {"cache_suffix": "", "provenance_schema": "nested-v1"},
}

CHUNKS = {
    "a": [
        (3, "Thrombosis was observed in the femoral vein of mice."),
        (4, "Vessel wall remodeling followed the thrombus."),
        (1, "Microgravity exposure lasted 30 days."),
    ],
    "b": [(9, "Bone mineral density decreased significantly under microgravity.")],
}


def main() -> int:
    c = Checker("Web 原始分块回溯")

    tmp = Path(tempfile.mkdtemp(prefix="kgwebtest_"))
    kg_dir, chunk_dir = tmp / "final", tmp / "chunks"
    kg_dir.mkdir()
    chunk_dir.mkdir()
    (kg_dir / "kg_global_test.json").write_text(
        json.dumps(KG, ensure_ascii=False), encoding="utf-8"
    )
    for stem, chunks in CHUNKS.items():
        (chunk_dir / f"{stem}_chunks.json").write_text(
            json.dumps({"chunks": [{"index": i, "content": t} for i, t in chunks]}),
            encoding="utf-8",
        )

    # 文章标题来自摄取缓存（不带消融缓存后缀、各组共享）。这里给 a 放一个夹具，
    # b 故意不放 —— 用来同时验证"有标题显示标题"和"没标题就留空、不冒充"。
    ingested_dir = tmp / "processed" / "ingested"
    ingested_dir.mkdir(parents=True)
    (ingested_dir / "a_ingested.json").write_text(
        json.dumps({"metadata": {"title": "Microgravity and Venous Thrombosis"}}), encoding="utf-8"
    )

    # ChunkStore 的默认目录来自模块常量，测试里改掉
    import agent.reasoning.chunk_store as cs

    cs.DEFAULT_CHUNK_DIR = chunk_dir
    cs.DEFAULT_SUMMARY_DIR = tmp / "summaries"

    from fastapi.testclient import TestClient

    import web.kg_service as kgs
    import web.server as srv

    kgs.INGESTED_DIR = ingested_dir  # 标题索引指向夹具目录
    kgs._TITLE_CACHE.clear()

    service = kgs.KGService(kg_dir=kg_dir)
    srv.get_kg_service = lambda: service  # 让路由使用测试实例
    client = TestClient(srv.app)

    # 备份快照不该出现在图谱选择器里（回滚用的副本该留就留，只是不列出来）
    (kg_dir / "kg_global_test.pre_dedupfix.json").write_text("{}", encoding="utf-8")
    (kg_dir / "kg_global_test.before_rebuild.json").write_text("{}", encoding="utf-8")
    listed = [x["name"] for x in service.list_available()]
    c.check("图谱列表只列真实图谱，不列备份快照", listed == ["kg_global_test"], listed)

    # 选择器按名字自然排序（Q8 不再钉在最前），但默认加载的那张仍是本系统 Q8
    for extra in ("kg_global_P1", "kg_global_P9", "kg_global_P10", "kg_global_Q2", "kg_global_Q8"):
        (kg_dir / f"{extra}.json").write_text("{}", encoding="utf-8")
    names = [x["name"] for x in service.list_available()]
    c.check(
        "图谱按名字自然排序（P9 在 P10 前——纯字典序会反过来）",
        names
        == [
            "kg_global_P1",
            "kg_global_P9",
            "kg_global_P10",
            "kg_global_Q2",
            "kg_global_Q8",
            "kg_global_test",
        ],
        names,
    )
    c.check(
        "默认加载的仍是本系统 Q8（排序变了但默认图不变）",
        service.default_name() == "kg_global_Q8",
        service.default_name(),
    )

    r = client.get("/api/kg/entity", params={"kg": "kg_global_test", "name": "thrombosis"})
    c.check("GET /api/kg/entity 200", r.status_code == 200, r.text[:300])
    d = r.json()
    c.check(
        "实体详情带嵌套 source_files，并带上文章标题",
        d["entity"]["source_files"]
        == [
            {
                "file": "data/raw/md/a.md",
                "chunk_ids": [3, 4],
                "title": "Microgravity and Venous Thrombosis",
            }
        ],
        d["entity"].get("source_files"),
    )
    c.check(
        "出/入边都带 source_files",
        all("source_files" in x for x in d["out_relations"] + d["in_relations"]),
        d["out_relations"] + d["in_relations"],
    )
    c.check("超边带 source_files", all("source_files" in h for h in d["hyperedges"]))
    c.check(
        "实体详情内联返回 chunks",
        d["chunks"]["found"] and len(d["chunks"]["chunks"]) == 2,
        d["chunks"],
    )
    c.check(
        "chunk 文本是原文",
        "femoral vein" in d["chunks"]["chunks"][0]["text"],
        d["chunks"]["chunks"][0]["text"],
    )
    c.check(
        "内联 chunk 也带文章标题（前端块头显示用）",
        d["chunks"]["chunks"][0].get("title") == "Microgravity and Venous Thrombosis",
        d["chunks"]["chunks"][0],
    )

    r = client.get(
        "/api/kg/chunks", params={"kg": "kg_global_test", "kind": "entity", "name": "thrombosis"}
    )
    c.check("GET /api/kg/chunks (entity) 200", r.status_code == 200, r.text[:300])
    c.check(
        "chunks 配对到正确文档",
        all(x["source_file"] == "data/raw/md/a.md" for x in r.json()["chunks"]),
        r.json()["chunks"],
    )
    c.check(
        "chunks 接口也带文章标题",
        r.json()["chunks"][0].get("title") == "Microgravity and Venous Thrombosis",
        r.json()["chunks"][0],
    )

    r = client.get(
        "/api/kg/chunks",
        params={
            "kg": "kg_global_test",
            "kind": "binary",
            "head": "microgravity",
            "relation": "causes",
            "tail": "bone loss",
        },
    )
    j = r.json()
    c.check("GET /api/kg/chunks (binary) 200", r.status_code == 200, r.text[:300])
    c.check(
        "二元关系回溯到 b.md#9",
        j.get("found")
        and j["chunks"][0]["source_file"] == "data/raw/md/b.md"
        and j["chunks"][0]["chunk_index"] == 9,
        j,
    )
    c.check(
        "没有摄取缓存的文档标题留空（不冒充、也不报错）",
        j["chunks"][0].get("title") == "",
        j["chunks"][0],
    )

    r = client.get(
        "/api/kg/chunks",
        params={
            "kg": "kg_global_test",
            "kind": "hyperedge",
            "entities": "microgravity|bone loss|thrombosis",
            "description": "共同过程",
        },
    )
    j = r.json()
    c.check("GET /api/kg/chunks (hyperedge) 200", r.status_code == 200, r.text[:300])
    c.check("超边回溯到 a.md#3", j.get("found") and j["chunks"][0]["chunk_index"] == 3, j)

    r = client.get(
        "/api/kg/chunks", params={"kg": "kg_global_test", "kind": "entity", "name": "不存在的东西"}
    )
    c.check("未找到的单元返回 404", r.status_code == 404, r.text[:200])

    r = client.get("/api/kg/entities", params={"kg": "kg_global_test", "limit": 10})
    c.check("实体列表仍正常", r.status_code == 200 and r.json()["total"] == 3, r.text[:300])

    r = client.get("/api/kg/graph", params={"kg": "kg_global_test", "limit": 10})
    g = r.json()
    c.check("子图接口仍正常", r.status_code == 200 and g["nodes"], r.text[:300])

    # ------------------------------------------------------------------
    # 子图必须把「超边」画出来，并且区分有向/无向
    #
    # 超边 = 若干实体**共同**参与同一过程。只画两两二元边会丢掉这个信息：
    # N 个成员会退化成 N² 条边，而且看不出它们是一组。所以后端要把它作为
    # 一个 kind='hyperedge' 的**元节点**返回，成员用 directed=False 的边连上去。
    # ------------------------------------------------------------------
    kinds = {n["kind"] for n in g["nodes"]}
    c.check("节点都带 kind 字段", kinds <= {"entity", "hyperedge"}, kinds)

    hypers = [n for n in g["nodes"] if n["kind"] == "hyperedge"]
    c.check(
        "夹具里的超边出现在子图里（3 个成员都在选中集合内）",
        len(hypers) == 1,
        [n["id"] for n in g["nodes"]],
    )
    if hypers:
        h = hypers[0]
        c.check("超边用伪类别 __hyper__（前端据此画菱形）", h["type"] == "__hyper__", h["type"])
        c.check(
            "超边 id 带 hyper:: 前缀（避免与实体名撞名）", h["id"].startswith("hyper::"), h["id"]
        )
        c.check(
            "超边带成员列表与其数量",
            sorted(h["members"]) == ["bone loss", "microgravity", "thrombosis"]
            and h["degree"] == 3,
            h,
        )
        c.check(
            "超边带可读标签与描述", h.get("label") and "共同过程" in (h.get("description") or ""), h
        )

        member_links = [lk for lk in g["links"] if lk.get("kind") == "member"]
        c.check(
            "超边与成员之间是**无向**边",
            len(member_links) == 3 and all(lk["directed"] is False for lk in member_links),
            member_links,
        )
        c.check(
            "成员边指向的确实是成员实体",
            {lk["target"] for lk in member_links} == {"microgravity", "bone loss", "thrombosis"},
            [lk["target"] for lk in member_links],
        )

    binary = [lk for lk in g["links"] if lk.get("kind") == "binary"]
    c.check(
        "二元关系是**有向**的（前端据此画箭头）",
        binary and all(lk["directed"] is True for lk in binary),
        binary,
    )
    c.check(
        "二元关系两端都是实体（不会连到超边）",
        all(
            not str(lk["source"]).startswith("hyper::")
            and not str(lk["target"]).startswith("hyper::")
            for lk in binary
        ),
        binary,
    )

    # ------------------------------------------------------------------
    # 实体详情**绝不能**拿模糊检索的结果冒充目标实体
    #
    # 真实事故：P2 图谱里没有 `$\mathrm { F e } _ { 3 } \mathrm { O } _ { 4 }$`，
    # 点它却在右侧面板显示出另一个毫不相干的实体 `HR / PHENOTYPE`。原因是
    # get_entity_detail 在精确匹配失败后退化为 search_entity(fuzzy=True, top_k=1)
    # 并直接采用第一条。用户看到的是"点 A 显示 B"，且没有任何提示。
    # ------------------------------------------------------------------
    bogus = {"id": "e_hr", "name": "HR", "type": "PHENOTYPE", "degree": 2}

    def _fake_fuzzy(_query, fuzzy=True, top_k=5):
        # 模拟向量召回：无论问什么都返回同一条无关实体
        return [bogus]

    real_search = service.load("kg_global_test").interface.search_entity
    service.load("kg_global_test").interface.search_entity = _fake_fuzzy
    try:
        r = client.get(
            "/api/kg/entity",
            params={"kg": "kg_global_test", "name": "$\\mathrm { F e } _ { 3 } $ 不存在"},
        )
        j = r.json()
        c.check(
            "查不到的实体返回 found=False（不冒充）",
            r.status_code == 200 and j.get("found") is False,
            j,
        )
        c.check(
            "查不到时不返回任何 entity 字段（不会显示成别人）", "entity" not in j, list(j.keys())
        )
        c.check(
            "模糊候选只作为 suggestions 提示",
            "HR" in (j.get("suggestions") or []),
            j.get("suggestions"),
        )
    finally:
        service.load("kg_global_test").interface.search_entity = real_search

    # 精确命中时不得被模糊路径干扰
    r = client.get("/api/kg/entity", params={"kg": "kg_global_test", "name": "  THROMBOSIS  "})
    c.check(
        "大小写/首尾空格不同仍算精确命中",
        r.json().get("found") is True and r.json()["entity"]["name"] == "thrombosis",
        r.text[:200],
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
