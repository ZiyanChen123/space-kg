"""基线对比表：三种方法产物结构不同，能不能正确并到一张表里。

三个基线脚本输出的字段布局**并不统一**，这是最容易悄悄算错的地方：

| 方法 | 实体质量分 | 关系/超边质量分 | 超边 |
|---|---|---|---|
| 单智能体基线 | 平铺 | 平铺 | 有 |
| KARMA | 嵌套 `quality.*`，且是**硬编码 0.5 占位** | 平铺 | 恒为空 |
| 本系统 | 嵌套 `quality.*` | 平铺 | 有 |

本测试锁死：三种结构都能读、KARMA 的占位值不会冒充真实观测、
KARMA 的超边写成 N/A 而不是 0。
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from baseline_comparison import build_rows, summarize_method  # noqa: E402
from tests.checker import Checker  # noqa: E402


def _single_agent_kg():
    """单智能体基线：质量分平铺在条目顶层。"""
    return {
        "knowledge_nodes": [
            {
                "name": f"e{i}",
                "type": "GENE",
                "confidence": 0.8,
                "clarity": 0.7,
                "relevance": 0.6,
                "description": "d",
                "evidence": "原文句子",
            }
            for i in range(4)
        ],
        "binary_relations": [
            {
                "head": "e0",
                "relation": "activates",
                "tail": "e1",
                "confidence": 0.5,
                "clarity": 0.5,
                "relevance": 0.5,
            }
            for _ in range(3)
        ],
        "hyperedges": [
            {
                "entities": ["e0", "e1", "e2"],
                "description": "h",
                "confidence": 0.4,
                "clarity": 0.4,
                "relevance": 0.4,
            }
            for _ in range(2)
        ],
    }


def _karma_kg():
    """KARMA：实体是 0.5 占位（has_*=False），关系平铺真实值，无超边。"""
    return {
        "knowledge_nodes": [
            {
                "name": f"k{i}",
                "type": "Other",
                "description": "",
                "quality": {
                    "confidence": 0.5,
                    "clarity": 0.5,
                    "relevance": 0.5,
                    "source": "KARMA",
                    "has_confidence": False,
                    "has_clarity": False,
                    "has_relevance": False,
                },
            }
            for i in range(5)
        ],
        "binary_relations": [
            {
                "head": "k0",
                "relation": "regulates",
                "tail": "k1",
                "confidence": 0.9,
                "clarity": 0.8,
                "relevance": 0.7,
            }
            for _ in range(2)
        ],
        "hyperedges": [],
    }


def _ours_kg():
    """本系统：实体嵌套 quality，关系/超边平铺。"""
    return {
        "knowledge_nodes": [
            {"name": f"o{i}", "quality": {"confidence": 0.95, "clarity": 0.9, "relevance": 0.85}}
            for i in range(6)
        ],
        "binary_relations": [
            {
                "head": "o0",
                "relation": "inhibits",
                "tail": "o1",
                "confidence": 0.88,
                "clarity": 0.86,
                "relevance": 0.84,
            }
            for _ in range(4)
        ],
        "hyperedges": [
            {
                "entities": ["o0", "o1", "o2"],
                "description": "h",
                "confidence": 0.8,
                "clarity": 0.8,
                "relevance": 0.8,
            }
            for _ in range(3)
        ],
    }


def main() -> int:
    c = Checker("基线对比表（三种产物结构）")
    tmp = Path(tempfile.mkdtemp(prefix="baseline_"))
    paths = {}
    for name, kg in (("single", _single_agent_kg()), ("karma", _karma_kg()), ("ours", _ours_kg())):
        p = tmp / f"{name}.json"
        p.write_text(json.dumps(kg, ensure_ascii=False), encoding="utf-8")
        paths[name] = p

    blocks = [
        summarize_method(
            "单智能体基线",
            str(paths["single"]),
            json.loads(paths["single"].read_text(encoding="utf-8")),
        ),
        summarize_method(
            "KARMA", str(paths["karma"]), json.loads(paths["karma"].read_text(encoding="utf-8"))
        ),
        summarize_method(
            "本系统", str(paths["ours"]), json.loads(paths["ours"].read_text(encoding="utf-8"))
        ),
    ]

    c.check(
        "三种结构的数量都能读出来",
        [b["counts"] for b in blocks]
        == [
            {"entity": 4, "binary": 3, "hyperedge": 2},
            {"entity": 5, "binary": 2, "hyperedge": 0},
            {"entity": 6, "binary": 4, "hyperedge": 3},
        ],
        [b["counts"] for b in blocks],
    )

    c.check(
        "单智能体基线的平铺质量分被读到",
        blocks[0]["quality"]["entity"]["confidence"]["mean"] == 0.8,
        blocks[0]["quality"]["entity"]["confidence"],
    )
    c.check(
        "本系统的嵌套 quality 被读到",
        blocks[2]["quality"]["entity"]["confidence"]["mean"] == 0.95,
        blocks[2]["quality"]["entity"]["confidence"],
    )

    c.check(
        "KARMA 实体质量分被识别为占位",
        all(blocks[1]["placeholder"]["entity"][m] for m in ("confidence", "clarity", "relevance")),
        blocks[1]["placeholder"]["entity"],
    )
    c.check(
        "KARMA 关系的真实质量分**不**被误判成占位",
        not any(
            blocks[1]["placeholder"]["binary"][m] for m in ("confidence", "clarity", "relevance")
        ),
        blocks[1]["placeholder"]["binary"],
    )
    c.check(
        "单智能体基线的质量分不被误判成占位",
        not any(
            blocks[0]["placeholder"]["entity"][m] for m in ("confidence", "clarity", "relevance")
        ),
    )

    rows = build_rows(blocks)
    text = "\n".join("| " + " | ".join(r) + " |" for r in rows)

    c.check(
        "表里出现三类条目的数量行",
        all(f"| {zh} | 数量 |" in text for zh in ("实体", "二元关系", "超边")),
        None,
    )
    c.check("KARMA 实体置信度写 N/A（占位）而不是 0.5", "N/A（占位）" in text)
    c.check(
        "KARMA 没有超边时，数量列写 N/A 而不是 0",
        "| 超边 | 数量 | 2 | N/A | 3 |" in text,
        [r for r in rows if r[0] == "超边" and r[1] == "数量"],
    )
    c.check("没有跑抽样验证时不含加权准确率行", "加权准确率" not in text)

    # ---- CLI 端到端 ----
    out_dir = tmp / "out"
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "baseline_comparison.py"),
            "--single-agent",
            str(paths["single"]),
            "--karma",
            str(paths["karma"]),
            "--ours",
            str(paths["ours"]),
            "-o",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
    )
    c.check("CLI 正常退出", r.returncode == 0, (r.stdout or "")[-400:] + (r.stderr or "")[-400:])
    c.check(
        "CLI 产出 md/csv/json",
        all(
            (out_dir / f).exists()
            for f in (
                "baseline_comparison.md",
                "baseline_comparison.csv",
                "baseline_comparison.json",
            )
        ),
    )
    md = (out_dir / "baseline_comparison.md").read_text(encoding="utf-8")
    c.check("表注写明了 KARMA 占位与无超边两件事", "占位" in md and "不支持超边" in md)

    # ---- 缺文件要报错而不是静默出空表 ----
    r2 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "baseline_comparison.py"),
            "--ours",
            str(tmp / "nope.json"),
            "-o",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    c.check("产物缺失时非零退出", r2.returncode != 0, r2.returncode)

    # ---- 一个都不传也要报错 ----
    r3 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "baseline_comparison.py"), "-o", str(out_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    c.check("三个产物都不给时非零退出", r3.returncode != 0, r3.returncode)

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
