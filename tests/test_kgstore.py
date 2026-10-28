"""SQLite 图谱存储与 Web 读路径的行为契约。

覆盖三件事：
1. JSON ↔ SQLite 字段级无损往返（含未知顶层字段、去重表、metadata）；
2. 增量并入（``store.merge_paper``）与整图合并（``merge_paper_to_global``）结果一致；
3. Web 的检索 / 详情 / 子图 / 统计在两种后端下返回同一份结果。
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.kgstore import (  # noqa: E402
    SQLiteKGStore,
    compare_graphs,
    existing_kg_path,
    export_json,
    load_kg,
    resolve_kg_path,
    save_kg,
)
from tests.checker import Checker  # noqa: E402


def _entity(eid: str, name: str, etype: str, conf: float, rel: float, chunk: int) -> dict:
    return {
        "id": eid,
        "name": name,
        "type": etype,
        "description": f"{name} description",
        "quality": {"confidence": conf, "clarity": 0.5, "relevance": rel},
        "source_files": [{"file": "data/raw/md/a.md", "chunk_ids": [chunk]}],
    }


def _relation(rid: str, head: str, rel: str, tail: str, conf: float) -> dict:
    return {
        "id": rid,
        "head": head,
        "relation": rel,
        "tail": tail,
        "confidence": conf,
        "quality": {"confidence": conf, "clarity": 0.5, "relevance": 0.5},
        "source_files": [{"file": "data/raw/md/a.md", "chunk_ids": [0]}],
    }


def _hyperedge(hid: str, members: list, desc: str, conf: float) -> dict:
    return {
        "id": hid,
        "entities": members,
        "description": desc,
        "confidence": conf,
        "source_files": [{"file": "data/raw/md/a.md", "chunk_ids": [1]}],
    }


def sample_graph() -> dict:
    return {
        "metadata": {"total_papers": 1, "cache_suffix": "", "schema_version": 2},
        "deduplication_map": {"TNF": "TNF-alpha"},
        "knowledge_nodes": [
            _entity("e1", "TNF-alpha", "CYTOKINE", 0.9, 0.8, 0),
            _entity("e2", "IL-6", "CYTOKINE", 0.7, 0.9, 0),
            _entity("e3", "bone loss", "PHENOTYPE", 0.5, 0.6, 1),
            _entity("e4", "microgravity", "ENVIRONMENT", 0.3, 0.4, 1),
        ],
        "binary_relations": [
            _relation("r1", "TNF-alpha", "promotes", "bone loss", 0.8),
            _relation("r2", "IL-6", "promotes", "bone loss", 0.75),
            _relation("r3", "microgravity", "causes", "bone loss", 0.65),
        ],
        "hyperedges": [
            _hyperedge(
                "h1", ["microgravity", "bone loss", "TNF-alpha"], "spaceflight bone loss", 0.7
            )
        ],
        "schema": {"domain": "space_biology"},
    }


def _roundtrip(c: Checker, tmp: Path) -> tuple[dict, Path]:
    data = sample_graph()
    db = tmp / "kg_global_T.db"
    save_kg(data, db)

    c.check("SQLite 落库后字段级无损", load_kg(db) == data)
    with SQLiteKGStore(db, create=False) as store:
        c.check(
            "counts 与顶层列表长度一致",
            store.counts()
            == {
                "knowledge_nodes": 4,
                "binary_relations": 3,
                "hyperedges": 1,
            },
        )
        c.check("未知顶层字段原样保留", store.load().get("schema") == {"domain": "space_biology"})
        ok, problems = store.verify_against(data)
        c.check("verify_against 无差异", ok, problems)

    json_copy = tmp / "kg_global_T.json"
    export_json(db, json_copy)
    c.check("DB 导出的 JSON 与原图等价", compare_graphs(db, json_copy)[0])
    c.check("导出 JSON 内容一致", load_kg(json_copy) == data)
    return data, db


def _lookups(c: Checker, db: Path) -> None:
    with SQLiteKGStore(db, create=False) as store:
        c.check("按 id 定位实体", (store.locate_entity("e1") or {}).get("name") == "TNF-alpha")
        c.check(
            "按名字（大小写不敏感）定位实体",
            (store.get_entity("tnf-ALPHA") or {}).get("id") == "e1",
        )
        c.check(
            "按三元组定位关系（与 JSON 路径一致，精确匹配）",
            (store.locate_relation("TNF-alpha", "promotes", "bone loss") or {}).get("id") == "r1",
        )
        c.check(
            "按成员集合定位超边（成员顺序无关）",
            (store.locate_hyperedge(["TNF-alpha", "bone loss", "microgravity"]) or {}).get("id")
            == "h1",
        )

        hits, total = store.search_entities(query="bone")
        c.check("关键词检索命中", total == 1 and hits[0].item["name"] == "bone loss")
        hits, total = store.search_entities(etype="cytokine")
        c.check(
            "类型筛选（大小写不敏感）",
            total == 2
            and {h.item["name"] for h in hits}
            == {
                "TNF-alpha",
                "IL-6",
            },
        )
        hits, total = store.search_entities(sort="confidence", limit=1)
        c.check("按 confidence 排序取首条", total == 4 and hits[0].item["name"] == "TNF-alpha")
        page, total = store.search_entities(limit=2, offset=2)
        c.check("分页不改变 total", total == 4 and len(page) == 2)

        c.check(
            "度数含超边成员（Web 详情口径）",
            store.degree_of("TNF-alpha") == 2 and store.binary_degree_of("TNF-alpha") == 1,
        )
        c.check(
            "度数只看二元关系（Web 子图口径）",
            store.degree_of("bone loss") == 4 and store.binary_degree_of("bone loss") == 3,
        )
        c.check(
            "批量度数",
            store.degrees(["TNF-alpha", "bone loss"])
            == {
                "tnf-alpha": 2,
                "bone loss": 4,
            },
        )

        c.check("出边", [r["id"] for r in store.relations_from("TNF-alpha")] == ["r1"])
        c.check("入边", {r["id"] for r in store.relations_to("bone loss")} == {"r1", "r2", "r3"})
        c.check("实体相关超边", [h["id"] for h in store.hyperedges_with("microgravity")] == ["h1"])

        top = store.top_entities(2, include_hyperedges=False)
        c.check(
            "top_entities 只看二元度数，并按 (degree, name) 逆序",
            [(h.item["name"], h.degree) for h in top] == [("bone loss", 3), ("microgravity", 1)],
            [(h.item["name"], h.degree) for h in top],
        )


def _merge_equivalence(c: Checker, tmp: Path) -> None:
    from pipeline import merge_paper_to_global

    base = {
        "metadata": {"papers_merged": 0},
        "knowledge_nodes": [_entity("e1", "TNF-alpha", "CYTOKINE", 0.9, 0.8, 0)],
        "binary_relations": [_relation("r1", "TNF-alpha", "promotes", "bone loss", 0.8)],
        "hyperedges": [_hyperedge("h1", ["microgravity", "bone loss", "TNF-alpha"], "d1", 0.7)],
    }
    paper = {
        "source_file": "data/raw/md/b.md",
        "metadata": {"conflict_stats": {"n_conflicts": 2}},
        "knowledge_nodes": [
            {
                "id": "e1",
                "name": "TNF-alpha",
                "type": "CYTOKINE",
                "occurrences": 1,
                "source_files": [{"file": "data/raw/md/b.md", "chunk_ids": [4]}],
            },
            {
                "id": "e2",
                "name": "IL-6",
                "type": "CYTOKINE",
                "source_files": [{"file": "data/raw/md/b.md", "chunk_ids": [5]}],
            },
        ],
        "binary_relations": [
            {
                "id": "r1",
                "head": "TNF-alpha",
                "relation": "promotes",
                "tail": "bone loss",
                "source_files": [{"file": "data/raw/md/b.md", "chunk_ids": [4]}],
            },
            {
                "id": "r9",
                "head": "IL-6",
                "relation": "promotes",
                "tail": "bone loss",
                "source_files": [{"file": "data/raw/md/b.md", "chunk_ids": [5]}],
            },
        ],
        "hyperedges": [
            {
                "id": "h1",
                "entities": ["TNF-alpha", "bone loss", "microgravity"],
                "description": "d1",
                "source_files": [{"file": "data/raw/md/b.md", "chunk_ids": [5]}],
            }
        ],
    }

    expected = merge_paper_to_global(copy.deepcopy(base), copy.deepcopy(paper))

    db = tmp / "merge.db"
    store = SQLiteKGStore(db)
    try:
        store.replace_all(copy.deepcopy(base))
        store.merge_paper(copy.deepcopy(paper))
        actual = store.load()
        c.check(
            "增量并入与整图合并结果一致（实体/关系/超边）",
            all(
                actual[k] == expected[k]
                for k in ("knowledge_nodes", "binary_relations", "hyperedges")
            ),
            {
                k: (len(actual[k]), len(expected[k]))
                for k in ("knowledge_nodes", "binary_relations", "hyperedges")
            },
        )
        c.check(
            "并入后来源成对累积、occurrences 累加",
            actual["knowledge_nodes"][0].get("occurrences") == 2
            and {e["file"] for e in actual["knowledge_nodes"][0]["source_files"]}
            == {"data/raw/md/a.md", "data/raw/md/b.md"},
        )
        c.check("metadata 论文计数一致", actual["metadata"]["papers_merged"] == 1)
        c.check(
            "metadata 冲突统计一致",
            actual["metadata"]["conflict_stats"]["n_conflicts"] == 2,
        )

        # 同一篇文档重复并入必须是幂等的（与管线早退语义一致）
        before = store.counts()
        stats = store.merge_paper(copy.deepcopy(paper))
        c.check(
            "同一 source_file 再次并入被跳过", stats["skipped"] == 1 and store.counts() == before
        )
    finally:
        store.close()


def _web_parity(c: Checker, tmp: Path) -> None:
    from web.kg_service import KGService

    data = sample_graph()
    kg_dir = tmp / "web"
    save_kg(data, kg_dir / "kg_global_A.json")
    save_kg(data, kg_dir / "kg_global_B.db")
    svc = KGService(kg_dir=kg_dir)
    try:
        listed = {x["name"]: x["backend"] for x in svc.list_available()}
        c.check(
            "图谱列表同时识别 JSON 与 DB",
            listed == {"kg_global_A": "json", "kg_global_B": "sqlite"},
            listed,
        )

        for kwargs in (
            {"query": ""},
            {"query": "bone"},
            {"etype": "cytokine"},
            {"sort": "confidence", "limit": 2},
            {"sort": "relevance", "limit": 2},
        ):
            a = svc.search_entities("kg_global_A", **kwargs)
            b = svc.search_entities("kg_global_B", **kwargs)
            c.check(
                f"检索结果两后端一致 {kwargs}",
                a == b,
                (a.get("total"), b.get("total")),
            )

        detail_a = svc.get_entity_detail("kg_global_A", "TNF-alpha")
        detail_b = svc.get_entity_detail("kg_global_B", "TNF-alpha")
        c.check("实体详情两后端一致", detail_a == detail_b)

        miss_a = svc.get_entity_detail("kg_global_A", "TNF-alph")
        miss_b = svc.get_entity_detail("kg_global_B", "TNF-alph")
        c.check(
            "未命中时都只给候选、不冒充",
            miss_a["found"] is False
            and miss_b["found"] is False
            and miss_a["suggestions"] == miss_b["suggestions"],
        )

        for kwargs in (
            {"kind": "entity", "name": "TNF-alpha"},
            {"kind": "binary", "head": "TNF-alpha", "relation": "promotes", "tail": "bone loss"},
            {
                "kind": "hyperedge",
                "entities": "TNF-alpha|bone loss|microgravity",
                "description": "spaceflight bone loss",
            },
        ):
            c.check(
                f"定位结果两后端一致 {kwargs['kind']}",
                svc.locate_item("kg_global_A", **kwargs)
                == svc.locate_item("kg_global_B", **kwargs),
            )

        graph_a = svc.graph_sample("kg_global_A", limit=50)
        graph_b = svc.graph_sample("kg_global_B", limit=50)
        c.check(
            "子图节点一致",
            {(n["id"], n["degree"]) for n in graph_a["nodes"]}
            == {(n["id"], n["degree"]) for n in graph_b["nodes"]},
        )
        c.check(
            "子图边一致",
            {(e["source"], e["target"], e["relation"]) for e in graph_a["links"]}
            == {(e["source"], e["target"], e["relation"]) for e in graph_b["links"]},
        )
        focus_a = svc.graph_sample("kg_global_A", limit=50, focus="TNF-alpha")
        focus_b = svc.graph_sample("kg_global_B", limit=50, focus="TNF-alpha")
        c.check("聚焦子图一致", focus_a == focus_b)

        stats_a = svc.load("kg_global_A").stats
        stats_b = svc.load("kg_global_B").stats
        c.check("统计口径两后端一致", stats_a == stats_b)
    finally:
        for loaded in svc._cache.values():
            loaded.close()


def _path_resolution(c: Checker, tmp: Path) -> None:
    json_only = tmp / "only_json.json"
    save_kg(sample_graph(), json_only)
    c.check(
        "写 .db 时自动找到同名 .json",
        existing_kg_path(tmp / "only_json.db") == json_only,
    )
    c.check(
        "resolve_kg_path 无后缀时按 DB 优先查找",
        resolve_kg_path("only_json", kg_dir=tmp) == json_only,
    )
    db = tmp / "only_db.db"
    save_kg(sample_graph(), db)
    c.check(
        "写 .json 时自动找到同名 .db",
        existing_kg_path(tmp / "only_db.json") == db,
    )
    c.check("两个都没有时返回 None", existing_kg_path(tmp / "missing.json") is None)


def main() -> int:
    c = Checker("SQLite 图谱存储与 Web 读写一致性")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _data, db = _roundtrip(c, tmp)
        _lookups(c, db)
        _merge_equivalence(c, tmp)
        _web_parity(c, tmp)
        _path_resolution(c, tmp)
    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
