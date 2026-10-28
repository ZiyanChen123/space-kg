"""去重：同名同类型的**确定性合并**（不过 LLM）的回归测试。

背景（为什么需要它）：候选对是靠 ``_build_entity_text``（名字 + 类型 + **描述**）的
embedding 余弦 ≥ 0.9 生成的。同一实体的两条记录描述往往是各自原文改写出来的，
向量被描述主导、余弦掉到阈值以下 → 这一对从未进候选 → LLM 判定根本看不到它，
于是 ``T-cell`` / ``T cell``、``microgravity`` / ``micro-gravity`` 这类明显重复
一直留在图里（实测 Q3 残留 48/50 簇、Q8 73/73 簇都是这种）。

约束：只在**归一化后的类型也相同**时才合。跨类型同名常常是不同东西
（IL-6 是 CHEMICAL_OR_DRUG 而 IL6 是 GENE），合并会把类型污染掉。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.core.dedup import DedupAgent  # noqa: E402
from tests.checker import Checker  # noqa: E402


class _Stub:
    """只借 DedupAgent 的两个纯函数，不初始化 LLM/embedding。"""

    _norm_entity_name = staticmethod(DedupAgent._norm_entity_name)
    _deterministic_entity_merge_map = DedupAgent._deterministic_entity_merge_map
    name = "StubDedup"


def _ent(name, etype, desc=""):
    return {"name": name, "type": etype, "description": desc}


def main() -> int:
    c = Checker("去重：同名同类型确定性合并")
    s = _Stub()

    # 1) 连字符 / 空格 / 大小写差异 → 应合并，且规范名取最长的
    ents = [
        _ent("T-cell", "CELL", "A type of white blood cell."),
        _ent("T cell", "CELL", "A type of white blood cell."),
        _ent("micro-gravity", "ENVIRONMENTAL_FACTOR", "低重力环境。"),
        _ent("microgravity", "ENVIRONMENTAL_FACTOR", "微重力条件。"),
    ]
    m = s._deterministic_entity_merge_map(ents)
    c.check("T cell → T-cell（最长名作规范名）", m.get("T cell") == "T-cell", m)
    c.check("microgravity → micro-gravity", m.get("microgravity") == "micro-gravity", m)
    c.check("已在用的规范名不被改写", "T-cell" not in m and "micro-gravity" not in m, m)

    # 2) 同名但类型不同 → 不合并（只记日志）
    ents2 = [
        _ent("IL-6", "CHEMICAL_OR_DRUG"),
        _ent("IL 6", "CHEMICAL_OR_DRUG"),
        _ent("IL6", "GENE"),
    ]
    m2 = s._deterministic_entity_merge_map(ents2)
    c.check("同类型的两条仍合并", m2.get("IL 6") == "IL-6", m2)
    c.check("跨类型的同名不合并（不污染类型）", "IL6" not in m2, m2)

    # 3) 只差大小写、但被分到不同类型 → 也不合并
    ents3 = [_ent("bone loss", "PHENOTYPE"), _ent("bone-loss", "DISEASE")]
    m3 = s._deterministic_entity_merge_map(ents3)
    c.check("同名不同型的两条都不动", m3 == {}, m3)

    # 4) 只有一条、或名字为空 → 无映射
    c.check(
        "单个实体不产生映射", s._deterministic_entity_merge_map([_ent("OnlyOne", "GENE")]) == {}
    )
    c.check(
        "空名不参与合并",
        s._deterministic_entity_merge_map([_ent("", "GENE"), _ent("  ", "GENE")]) == {},
    )

    # 5) 有真实名称差异时不许误合（归一化只吃掉空白/连字符/下划线/大小写）
    ents5 = [_ent("IL-6", "CHEMICAL_OR_DRUG"), _ent("IL-8", "CHEMICAL_OR_DRUG")]
    c.check(
        "不同实体不被误合",
        s._deterministic_entity_merge_map(ents5) == {},
        s._deterministic_entity_merge_map(ents5),
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
