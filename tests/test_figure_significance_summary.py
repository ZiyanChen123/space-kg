"""Figure 5 的「显著项摘要」：p 恰为 0.0 的项不能消失。

原实现写成 ``(p_value_holm or 1) < 0.05`` —— ``0.0`` 是 falsy，被替换成 1 之后
```0.0 < 0.05`` 变成 ``1 < 0.05``，于是**最显著的那批项被静默丢掉**。实测后果：
P4 vs P1 的三条「数量」项（δ = −1.00 / −0.94 / −0.94，论文正文直接引用）在摘要里
一条都没出现。这个摘要正是写正文时会照抄的东西，漏项比报错更危险。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.figures.figure_ablation_significance import (  # noqa: E402
    resolve_report,
    significant_items,
)
from tests.checker import Checker  # noqa: E402


def _report():
    return {
        "metrics": {
            "n_entity": {"zh": "实体数量"},
            "n_binary": {"zh": "二元关系数量"},
            "entity_relevance": {"zh": "实体相关性"},
            "entity_clarity": {"zh": "实体清晰度"},
        },
        "configs": {
            "P1": {
                # 三条 p 恰为 0.0 —— 旧实现会把它们全部丢掉
                "n_entity": {"cliffs_delta": -1.0, "p_value_holm": 0.0},
                "n_binary": {"cliffs_delta": -0.9355, "p_value_holm": 0.0},
                "entity_relevance": {"cliffs_delta": 0.3684, "p_value_holm": 0.000837},
                "entity_clarity": {"cliffs_delta": -0.0526, "p_value_holm": 0.661387},
            },
            "P2": {
                "n_entity": {"cliffs_delta": -0.35, "p_value_holm": None},
            },
        },
    }


def main() -> int:
    c = Checker("Figure 5 显著项摘要（p=0.0 不能被丢掉）")
    rep = _report()

    items = significant_items(rep, "P1")
    c.check("p_holm = 0.0 的项要出现在摘要里", len(items) == 3, items)
    c.check(
        "数量项在其中且 δ 按两位小数给出",
        any("实体数量(δ=-1.00, p=0.0000)" == x for x in items),
        items,
    )
    c.check("不显著的项不出现", not any("实体清晰度" in x for x in items), items)

    c.check(
        "p_holm 为 None 的项被当作不显著",
        significant_items(rep, "P2") == [],
        significant_items(rep, "P2"),
    )
    c.check("配置不存在时返回空表", significant_items(rep, "P9") == [])

    # ---- 两种落盘布局都要认 ----
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # 扁平布局
        (tdp / "sig_preprocess.json").write_text("{}", encoding="utf-8")
        got_flat = resolve_report(tdp, "sig_preprocess")
        c.check(
            "认得扁平布局 <dir>/sig_preprocess.json",
            got_flat == tdp / "sig_preprocess.json",
            str(got_flat),
        )
        # 子目录布局（集群上的样子）
        sub = tdp / "sig_postprocess"
        sub.mkdir()
        (sub / "ablation_significance.json").write_text("{}", encoding="utf-8")
        got_nested = resolve_report(tdp, "sig_postprocess")
        c.check(
            "认得子目录布局 <dir>/sig_postprocess/ablation_significance.json",
            got_nested == sub / "ablation_significance.json",
            str(got_nested),
        )
        # 两种都没有 -> 明确报错，而不是静默用错文件
        try:
            resolve_report(tdp, "sig_missing")
            c.check("两种布局都没有时报错", False, "没有抛异常")
        except FileNotFoundError as e:
            c.check("两种布局都没有时报错", "sig_missing" in str(e), str(e)[:70])

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
