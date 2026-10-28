"""统一统计口径：质量三指标、结构计数、分箱、小提琴图输入。

此前这三组指标在 scripts/kg/stats_kg.py、scripts/kg/stats_quality.py、
scripts/kg/stats_pipeline.py、web/kg_service.py 各算一遍，分箱数与返回结构都不同。
本测试锁死 agent.analysis.kg_stats 这一套口径。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.analysis import kg_stats  # noqa: E402
from tests.checker import Checker  # noqa: E402


def _kg():
    return {
        "knowledge_nodes": [
            # 嵌套写法
            {"name": "A", "quality": {"confidence": 0.9, "clarity": 0.8, "relevance": 0.7}},
            # 平铺写法
            {"name": "B", "confidence": 0.5, "clarity": 0.4, "relevance": 0.3},
            # 缺值 + 非法值
            {"name": "C", "confidence": None, "clarity": "bad", "relevance": 0.6},
        ],
        "binary_relations": [
            {"source": "A", "target": "B", "confidence": 0.2, "clarity": 0.2, "relevance": 0.2},
        ],
        "hyperedges": [],
    }


def main() -> int:
    c = Checker("统一统计口径 kg_stats")
    kg = _kg()

    counts = kg_stats.structural_counts(kg)
    c.check("结构计数正确", counts == {"entity": 3, "binary": 1, "hyperedge": 0}, counts)

    c.check(
        "嵌套 quality 优先", kg_stats.quality_value(kg["knowledge_nodes"][0], "confidence") == 0.9
    )
    c.check("回落平铺字段", kg_stats.quality_value(kg["knowledge_nodes"][1], "confidence") == 0.5)
    c.check(
        "None 返回 None", kg_stats.quality_value(kg["knowledge_nodes"][2], "confidence") is None
    )
    c.check(
        "非法字符串返回 None", kg_stats.quality_value(kg["knowledge_nodes"][2], "clarity") is None
    )

    vals = kg_stats.quality_values(kg, "entity", "confidence")
    c.check("非法值不进统计", vals == [0.9, 0.5], vals)

    s = kg_stats.quality_summary(kg)
    c.check(
        "summary 覆盖三类条目", set(s.keys()) == {"entity", "binary", "hyperedge"}, list(s.keys())
    )
    c.check("entity/confidence n=2", s["entity"]["confidence"]["n"] == 2, s["entity"]["confidence"])
    c.check(
        "mean 正确", s["entity"]["confidence"]["mean"] == 0.7, s["entity"]["confidence"]["mean"]
    )
    c.check(
        "空集合给出 None 而非崩溃",
        s["hyperedge"]["confidence"]
        == {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "median": None,
            "p25": None,
            "p75": None,
        },
        s["hyperedge"]["confidence"],
    )

    d = kg_stats.quality_distributions(kg, bins=10)
    conf = d["entity"]["confidence"]
    c.check("分箱 10 箱且计数守恒", sum(conf["counts"]) == 2, conf)
    c.check("0.9 落在最后一箱", conf["counts"][-1] == 1, conf["counts"])
    c.check("0.5 落在第 5 箱", conf["counts"][5] == 1, conf["counts"])

    fig_input = kg_stats.quality_figure_input(kg)
    c.check(
        "小提琴图输入按 指标 -> 条目类型 组织",
        set(fig_input.keys()) == {"confidence", "clarity", "relevance"}
        and set(fig_input["confidence"].keys()) == {"entity", "binary", "hyperedge"},
        list(fig_input.keys()),
    )

    c.check(
        "质量分为 1.0 时不越界",
        kg_stats.quality_distributions({"knowledge_nodes": [{"confidence": 1.0}]}, bins=10)[
            "entity"
        ]["confidence"]["counts"][-1]
        == 1,
    )

    c.check(
        "负值/超界值被夹到箱内而不是抛异常",
        sum(
            kg_stats.quality_distributions({"knowledge_nodes": [{"confidence": -0.5}]}, bins=10)[
                "entity"
            ]["confidence"]["counts"]
        )
        == 1,
    )

    c.check(
        "中文标签映射齐全",
        set(kg_stats.ITEM_LABELS_EN.keys()) == set(kg_stats.ITEM_TYPES.keys())
        and set(kg_stats.METRIC_LABELS_EN.keys()) == set(kg_stats.QUALITY_METRICS),
    )

    c.check(
        "归一化落图统计（按数据模型实际的 normalized_id）",
        kg_stats.normalize_status(
            {
                "knowledge_nodes": [
                    {"normalized_id": "HGNC:1"},
                    {"normalized_id": "N/A"},
                    {"name": "Y"},
                ]
            }
        )
        == {"mapped": 1, "unmapped": 2},
        kg_stats.normalize_status(
            {
                "knowledge_nodes": [
                    {"normalized_id": "HGNC:1"},
                    {"normalized_id": "N/A"},
                    {"name": "Y"},
                ]
            }
        ),
    )
    c.check(
        "归一化字段兼容 canonical_name 兜底",
        kg_stats.normalize_status({"knowledge_nodes": [{"canonical_name": "X"}]})
        == {"mapped": 1, "unmapped": 0},
    )

    # agent/__init__.py 的导出必须是惰性的：只 import 纯统计模块时，
    # 不该把 langchain / langgraph 整套拉进来（出报表的场景不该被绑上 LLM 依赖）。
    # 这只能用子进程验，因为本进程早就 import 过 agent 了。
    import subprocess

    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "import agent.analysis.kg_stats;"
        "print('PULLED' if ('langchain_core' in sys.modules or 'langgraph' in sys.modules)"
        " else 'CLEAN')" % ROOT
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    ).stdout
    c.check(
        "只 import 纯统计模块不会连带加载 langchain/langgraph",
        "CLEAN" in out,
        out.strip() or "(无输出)",
    )

    code2 = (
        "import sys; sys.path.insert(0, r'%s');"
        "from agent import LLMFactory, KGEntity, RelationExtractionAgent;"
        "print('EXPORTS_OK')" % ROOT
    )
    out2 = subprocess.run(
        [sys.executable, "-c", code2], capture_output=True, text=True, timeout=180
    )
    combined = (out2.stdout + out2.stderr).strip()
    if "No module named 'langchain_core'" in combined:
        # 开发机没装 langchain，这条**本来就没法验证** —— 明确报 SKIP，
        # 而不是报 FAIL 让真正的红被淹掉（run_all 会单独统计未验证数）。
        print("SKIP 本机没装 langchain_core，顶层导出无法验证（集群上必跑）")
    else:
        c.check(
            "agent 包顶层导出仍然可用（惰性但透明）", "EXPORTS_OK" in out2.stdout, combined[-200:]
        )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
