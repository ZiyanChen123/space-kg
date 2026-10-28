"""轨迹审计的来源护栏：材料里只有外部工具时，「内部依据」必须改判 external。

实测背景：联网检索列的材料里只有 ``web_search``(72) 与 ``web_fetch``(34)，一个知识图谱
工具都没有，裁判仍把 170 条断言标成 ``internal`` —— 而它自己的规则里 ``web_search`` /
``web_fetch`` 属于 ``external``。不拦的话，表 6 的「依据来源（内部·外部）」行会把一个
纯联网基线写成「内部 170 (89.0%) · 外部 0」，与那一行"只对知识图谱方法有意义"的表注
直接冲突。

护栏必须**窄**：只在材料里出现过工具、且工具名全部属于外部那批时才触发。向量基线给的是
``[retrieved passages]``（没有工具名），那种材料确实可能来自本研究语料，不能改判。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.reasoning.trajectory_audit import (  # noqa: E402
    TrajectoryAuditor,
    material_is_external_only,
    tools_in_material,
)
from tests.checker import Checker  # noqa: E402

WEB_MATERIAL = """[tool calls made before generation]
[1] web_search  args={'query': 'x'}

[overview written by the search engine itself from the results below]
SANS is characterized by optic disc edema.

[2] web_fetch  args={}
some page"""

KG_MATERIAL = """[relations/hyperedges matched in OUR knowledge graph by the framework itself, before generation]
- A --[r]--> B

[tool calls made before generation]
[1] semantic_search  args={}
out"""

RAG_MATERIAL = "[retrieved passages]\nsome passage text"


class _FakeResp:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeLLM:
    def __init__(self, content: str) -> None:
        self._content = content

    async def ainvoke(self, _prompt):
        return _FakeResp(self._content)


class _FakeFactory:
    def __init__(self, content: str) -> None:
        self._content = content

    def create(self, **_kw):
        return _FakeLLM(self._content)


def _audit_payload(source: str) -> str:
    return json.dumps(
        {
            "assertions": [
                {
                    "statement": "S1",
                    "supported": True,
                    "source": source,
                    "part_of_answer": True,
                    "evidence": "the material says so",
                }
            ],
            "conclusion_established": True,
            "missing": [],
            "summary": "ok",
        }
    )


def main() -> int:
    c = Checker("轨迹审计的来源护栏")

    c.check("web 材料判为「只有外部工具」", material_is_external_only(WEB_MATERIAL) is True)
    c.check("含知识图谱工具的材料的判为否", material_is_external_only(KG_MATERIAL) is False)
    c.check("没有工具名的材料判为否（交给裁判）", material_is_external_only(RAG_MATERIAL) is False)
    c.check("空材料判为否", material_is_external_only("") is False)
    c.check(
        "工具名解析",
        tools_in_material(WEB_MATERIAL) == {"web_search", "web_fetch"},
        sorted(tools_in_material(WEB_MATERIAL)),
    )

    # 端到端：裁判说 internal，材料只有外部工具 -> 必须改判 external
    a = asyncio.run(
        TrajectoryAuditor(_FakeFactory(_audit_payload("internal"))).audit("q", ["S1"], WEB_MATERIAL)
    )
    c.check(
        "裁判判 internal 但材料只有外部工具时改判 external",
        a["items"][0]["source"] == "external",
        a["items"][0],
    )
    c.check(
        "source_counts 同步改判",
        a["source_counts"] == {"internal": 0, "external": 1, "none": 0},
        a["source_counts"],
    )
    c.check("支持率不受影响", a["support_rate"] == 1.0, a["support_rate"])

    # 知识图谱材料不该被动
    b = asyncio.run(
        TrajectoryAuditor(_FakeFactory(_audit_payload("internal"))).audit("q", ["S1"], KG_MATERIAL)
    )
    c.check(
        "知识图谱材料的 internal 原样保留",
        b["items"][0]["source"] == "internal",
        b["items"][0]["source"],
    )

    # 裁判本来就判 external 时不应重复计数
    d = asyncio.run(
        TrajectoryAuditor(_FakeFactory(_audit_payload("external"))).audit("q", ["S1"], WEB_MATERIAL)
    )
    c.check(
        "本就是 external 时不重复计数",
        d["source_counts"] == {"internal": 0, "external": 1, "none": 0},
        d["source_counts"],
    )

    # 无依据的条目不该被改判成 external
    e = asyncio.run(
        TrajectoryAuditor(
            _FakeFactory(
                json.dumps(
                    {
                        "assertions": [
                            {
                                "statement": "S1",
                                "supported": False,
                                "source": "none",
                                "part_of_answer": True,
                                "evidence": "",
                            }
                        ],
                        "conclusion_established": False,
                        "missing": [],
                        "summary": "x",
                    }
                )
            )
        ).audit("q", ["S1"], WEB_MATERIAL)
    )
    c.check("无依据的条目仍是 none", e["items"][0]["source"] == "none", e["items"][0]["source"])

    # 聚合处也要应用同一道判定：护栏上线前采集的存档记录不能再用错标签入表
    from scripts.evaluation.evaluate_comparison import structural_stats  # noqa: E402

    def _rec(mat: str, sc: dict):
        return {
            "query": "q",
            "material": mat,
            "audit": {
                "support_rate": 1.0,
                "n_total": 2,
                "n_supported": 2,
                "conclusion_established": True,
                "items": [],
                "source_counts": sc,
            },
        }

    s_web = structural_stats(
        [_rec(WEB_MATERIAL, {"internal": 5, "external": 0, "none": 1})], threshold=0.6
    )
    c.check(
        "聚合时把联网记录的 internal 并入 external",
        s_web["source_counts"] == {"internal": 0, "external": 5, "none": 1},
        s_web["source_counts"],
    )
    s_kg = structural_stats(
        [_rec(KG_MATERIAL, {"internal": 5, "external": 0, "none": 1})], threshold=0.6
    )
    c.check(
        "聚合时不碰知识图谱方法的记录",
        s_kg["source_counts"] == {"internal": 5, "external": 0, "none": 1},
        s_kg["source_counts"],
    )
    c.check(
        "聚合护栏不影响断言支持率与达标率",
        s_web["assertion_support_rate"] == 1.0 and s_web["threshold_rate"] == 1.0,
        (s_web["assertion_support_rate"], s_web["threshold_rate"]),
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
