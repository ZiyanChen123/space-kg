"""实体类型的唯一出口（`agent/data_types.py::_canonical_entity_type`）的回归测试。

背景：修正流程（`agent/core/evaluation.py` 的 `CorrectionOutput.entity_type`）此前
没有类型校验，LLM 重写 MEDIUM 项时吐回的 `TIME_POINT` / `MeasurementMethod` /
`organic_substrate` 会被原样写进实体 —— 最终 Q8 全局图里有 20 个实体落在 12 类之外。

本例把三件事钉住：
1. 收敛语义（大小写变体回到规范键、体系外落到兜底类别 `Other`）；
2. 出口位置（KGEntity / Hyperedge，含 `from_dict` 读回来的路径）；
3. 不许再出现第二份 `normalize_entity_type` 实现（口径漂移是这次的病根）。

不依赖真实 KG 产物，上下文全部现造。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402

from agent.config import canonical_entity_type, normalize_entity_type  # noqa: E402
from agent.data_types import KGEntity, Hyperedge  # noqa: E402

#: 论文 2.3.1 定义的 12 类 + 兜底类别（写法与 pipeline.yaml 一致：兜底是驼峰 Other）
CANONICAL = {
    "DISEASE",
    "PHENOTYPE",
    "ANATOMY",
    "CELL",
    "ORGANISM",
    "GENE",
    "PROTEIN",
    "CHEMICAL_OR_DRUG",
    "BIOLOGICAL_PROCESS",
    "METHOD",
    "ENVIRONMENTAL_FACTOR",
    "ORGANIZATION",
    "Other",
}

#: 真实数据里出现过的越界类型（从 kg_global_Q8.json 里捞出来的那 14 种）
LEAKED = [
    "TIME_POINT",
    "STANDARD_COORDINATE_SYSTEM",
    "MeasurementMethod",
    "STATISTIC",
    "organic_substrate",
    "Exercise Method",
    "direction",
    "device",
    "Facility",
    "Material",
    "Mission",
]


def main() -> int:
    c = Checker("实体类型唯一出口（约束泄漏）")

    # ---- 1. 收敛语义 ----
    c.check(
        "大小写变体回到规范键（Phenotype→PHENOTYPE / Gene→GENE / Disease→DISEASE）",
        normalize_entity_type("Phenotype") == "PHENOTYPE"
        and normalize_entity_type("Gene") == "GENE"
        and normalize_entity_type("Disease") == "DISEASE",
    )
    c.check(
        "兜底类别两种写法都能认（Other / OTHER）",
        normalize_entity_type("Other") == "Other"
        and normalize_entity_type("OTHER") == "Other"
        and normalize_entity_type("other") == "Other",
    )
    c.check(
        "体系外的类型在 canonical 下落到 Other",
        all(canonical_entity_type(t) == "Other" for t in LEAKED),
        [t for t in LEAKED if canonical_entity_type(t) != "Other"],
    )
    c.check(
        "canonical 对空值/Unknown 也给合法值",
        canonical_entity_type(None) == "Other"
        and canonical_entity_type("") == "Other"
        and canonical_entity_type("Unknown") == "Other",
    )
    c.check("12 类 + Other 原样通过", all(canonical_entity_type(t) == t for t in CANONICAL))

    # ---- 2. 出口位置 ----
    ent = KGEntity(entity_id="a", name="MNI space", entity_type="STANDARD_COORDINATE_SYSTEM")
    c.check("KGEntity 构造时收敛越界类型", ent.entity_type == "Other", ent.entity_type)
    ent2 = KGEntity(entity_id="b", name="TMD", entity_type="Disease")
    c.check("KGEntity 把大小写变体拉回规范键", ent2.entity_type == "DISEASE", ent2.entity_type)
    ent3 = KGEntity.from_dict({"id": "c", "name": "Day 13", "type": "TIME_POINT"})
    c.check("from_dict（读盘路径）同样收敛", ent3.entity_type == "Other", ent3.entity_type)
    he = Hyperedge(entities=["a", "b", "c"], entity_types=["Gene", "TIME_POINT", "PROTEIN"])
    c.check(
        "Hyperedge.entity_types 逐项收敛",
        he.entity_types == ["GENE", "Other", "PROTEIN"],
        he.entity_types,
    )
    c.check("Hyperedge 收敛后长度不变（不擅自增删）", len(he.entity_types) == len(he.entities))
    c.check("落盘 to_dict 里不会再出现越界类型", ent.to_dict()["type"] == "Other")

    # ---- 3. 修正流程那个口子 ----
    from agent.core.evaluation import CorrectionOutput  # noqa: E402

    out = CorrectionOutput(action="rewrite", entity_type="MeasurementMethod")
    c.check(
        "CorrectionOutput.entity_type 有校验（越界→Other）",
        out.entity_type == "Other",
        out.entity_type,
    )
    blank = CorrectionOutput(action="rewrite", entity_type="")
    c.check(
        "CorrectionOutput 留空表示『没改类型』，保留 None 让调用方沿用原值",
        blank.entity_type is None,
        blank.entity_type,
    )
    keep = CorrectionOutput(action="rewrite", entity_type="Phenotype")
    c.check(
        "CorrectionOutput 的大小写变体也拉回规范键",
        keep.entity_type == "PHENOTYPE",
        keep.entity_type,
    )

    # ---- 4. 只有一份实现 ----
    forked = []
    for path in sorted((ROOT / "agent").rglob("*.py")) + sorted((ROOT / "src").rglob("*.py")):
        if path.name == "config.py" or "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "normalize_entity_type":
                forked.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    c.check("全仓库只有 agent/config.py 定义 normalize_entity_type", not forked, forked)

    # ---- 5. 死代码已清 ----
    schema_text = (ROOT / "agent" / "validation" / "kg_schemas.py").read_text(encoding="utf-8")
    c.check(
        "load_spoke_schema（零调用点的扩展点）已删除", "def load_spoke_schema" not in schema_text
    )
    c.check(
        "Hetionet 的运行时枚举仍在",
        "def load_hetionet_schema" in schema_text and "_write_cache" in schema_text,
    )

    # ---- 6. 存量图修复脚本可用 ----
    spec = ROOT / "scripts" / "kg" / "repair_entity_types.py"
    c.check("修复脚本存在且可导入", spec.exists(), str(spec))
    if spec.exists():
        import importlib.util

        mod_spec = importlib.util.spec_from_file_location("repair_entity_types", spec)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        doc = {
            "knowledge_nodes": [
                {"id": "1", "name": "MNI space", "type": "STANDARD_COORDINATE_SYSTEM"},
                {"id": "2", "name": "TMD", "type": "Disease"},
            ],
            "hyperedges": [{"id": "h", "entities": ["a"], "entity_types": ["TIME_POINT"]}],
        }
        changed, _seen = mod.repair_document(doc)
        c.check(
            "修复脚本把越界类型改成 Other 并留痕原值",
            changed == 3
            and doc["knowledge_nodes"][0]["type"] == "Other"
            and doc["knowledge_nodes"][0]["properties"]["type_repair"]["original_type"]
            == "STANDARD_COORDINATE_SYSTEM"
            and doc["knowledge_nodes"][1]["type"] == "DISEASE"
            and doc["hyperedges"][0]["entity_types"] == ["Other"],
            doc,
        )
        c.check(
            "修复脚本对干净图不改动",
            mod.repair_document(
                {"knowledge_nodes": [{"id": "x", "type": "GENE"}], "hyperedges": []}
            )[0]
            == 0,
        )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
