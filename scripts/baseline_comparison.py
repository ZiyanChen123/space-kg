"""基线对比表（论文 Table 7 / 本文档里的"表 8"）：单智能体基线 vs KARMA vs 本系统。

此前这张表**没有任何脚本能一把算出来**：三种方法的产物文件名与位置各不相同，
数量与三维质量要走 `agent.analysis.kg_stats`，加权准确率要走
`scripts/stats_llm_verify.py`，最后还要人工把数字抄进 Word。这个脚本把这几步接起来。

用法：

    # 只出数量 + 三维质量（不调 LLM，秒出）
    python scripts/baseline_comparison.py \\
        --single-agent output/baseline_single_agent/kg_global.json \\
        --karma        data/final/kg_global_KARMA.json \\
        --ours         data/final/kg_global_Q8.json \\
        -o output/baseline_comparison

    # 再加上加权准确率（每个方法各跑一次 LLM 抽样验证，慢）
    python scripts/baseline_comparison.py ... --verify --sample 100 --provider siliconflow

两个已知的"坑"在表里显式标注，而不是让读者自己去猜：

1. **KARMA 的实体质量分是占位值**。它本体不产出节点级三指标，脚本里硬编码成
   0.5（并带 ``has_confidence/clarity/relevance = False``）。直接把 0.5 当观测值
   算均值是自欺欺人 —— 本脚本检测占位标记，命中就写 ``N/A（占位）``。
2. **KARMA 不支持超边**，其 ``hyperedges`` 恒为空数组，所有超边行写 ``N/A``。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.analysis.kg_stats import (  # noqa: E402
    QUALITY_METRICS,
    iter_items,
    load_kg,
    quality_summary,
    quality_values,
    structural_counts,
)

ITEM_ORDER = ("entity", "binary", "hyperedge")
ITEM_ZH = {"entity": "实体", "binary": "二元关系", "hyperedge": "超边"}
METRIC_ZH = {"confidence": "置信度", "clarity": "清晰度", "relevance": "相关性"}

METRIC_KEYS = ("confidence", "clarity", "relevance")


def _placeholder_mask(kg: Dict[str, Any], item_type: str, metric: str) -> bool:
    """该类型的这个指标是不是"占位值"（全部条目都标了 has_* = False）。

    KARMA 的实体质量分是脚本硬编码的 0.5，不是模型打分；把它混进均值会让
    KARMA 的实体清晰度/相关性看起来"中等"，其实它压根没测。
    """
    items = iter_items(kg, item_type)
    if not items:
        return False
    flag = f"has_{metric}"
    seen_any = False
    for it in items:
        q = it.get("quality")
        holder = q if isinstance(q, dict) else it
        if flag in holder:
            seen_any = True
            if holder.get(flag):
                return False
    return seen_any


def summarize_method(label: str, kg_path: str, kg: Dict[str, Any]) -> Dict[str, Any]:
    counts = structural_counts(kg)
    summary = quality_summary(kg)
    block: Dict[str, Any] = {
        "label": label,
        "path": str(kg_path),
        "counts": counts,
        "quality": {},
        "placeholder": {},
    }
    for t in ITEM_ORDER:
        block["quality"][t] = {}
        block["placeholder"][t] = {}
        for m in QUALITY_METRICS:
            d = summary[t][m]
            n = len(quality_values(kg, t, m))
            fake = _placeholder_mask(kg, t, m)
            block["quality"][t][m] = {"n": n, "mean": d["mean"], "std": d["std"]}
            block["placeholder"][t][m] = bool(fake and n > 0)
    return block


async def add_accuracy(block: Dict[str, Any], args) -> None:
    """跑 LLM 抽样验证，取加权准确率。"""
    import stats_llm_verify as sv

    kg = load_kg(block["path"])
    # KARMA 没有超边，传三类会让 hyperedge 那一行静默缺失；显式按实际存在的类型传。
    types = [t for t in ITEM_ORDER if block["counts"].get(t)]
    kwargs = dict(
        sample_size=args.sample,
        seed=args.seed,
        types=types,
        verbose=False,
        provider=args.provider,
        concurrency=args.concurrency,
        max_iterations=args.max_iterations,
        enable_web_search=args.web_search,
    )
    try:
        res = await sv.stats_llm_verify(kg, **kwargs)
    except TypeError:
        # 兼容旧签名：不接受某参数时退回最保守的调用
        res = await sv.stats_llm_verify(kg, sample_size=args.sample, types=types)
    block["accuracy"] = {
        t: (res.get(t) or {}).get("weighted_correctness") for t in ITEM_ORDER
    }
    block["accuracy_detail"] = {t: res.get(t) for t in ITEM_ORDER if res.get(t)}


def _mean_cell(block: Dict[str, Any], t: str, m: str, fmt: str = "{:.3f}") -> str:
    if block["counts"].get(t, 0) == 0 or not block["quality"][t][m]["n"]:
        return "N/A"
    if block["placeholder"][t][m]:
        return "N/A（占位）"
    mean = block["quality"][t][m]["mean"]
    std = block["quality"][t][m]["std"]
    if mean is None:
        return "N/A"
    return f"{fmt.format(mean)} ± {fmt.format(std)}" if std is not None else fmt.format(mean)


def _accuracy_cell(block: Dict[str, Any], t: str) -> str:
    if "accuracy" not in block:
        return ""
    if block["counts"].get(t, 0) == 0:
        return "N/A"
    v = (block.get("accuracy") or {}).get(t)
    return "—" if v is None else f"{v:.3f}"


def build_rows(blocks: List[Dict[str, Any]]) -> List[List[str]]:
    header = ["维度", "指标"] + [b["label"] for b in blocks]
    rows: List[List[str]] = [header]
    for t in ITEM_ORDER:
        rows.append([ITEM_ZH[t], "数量"] +
                    [str(b["counts"].get(t, 0)) for b in blocks])
        for m in METRIC_KEYS:
            rows.append([ITEM_ZH[t], METRIC_ZH[m]] +
                        [_mean_cell(b, t, m) for b in blocks])
        if any("accuracy" in b for b in blocks):
            rows.append([ITEM_ZH[t], "加权准确率"] +
                        [_accuracy_cell(b, t) for b in blocks])
    return rows


NOTES = [
    "加权准确率来自独立的 LLM 事后抽样验证（correct 计 1、partial 计 0.5），"
    "抽取阶段与验证阶段使用不同模型，以避免自评偏差。",
    "KARMA 不支持超边结构，其超边相关指标一律记为 N/A。",
    "KARMA 本体不产出节点级三维质量分，其实体质量分在适配层被置为占位值 0.5；"
    "本表对这类占位值记为 N/A（占位），不计入均值 —— 否则会得到看似中等、实则未测的结果。",
    "三个方法在同一 100 篇空间生物学文献子集与同一 LLM 骨干下运行。",
]


def write_table(blocks: List[Dict[str, Any]], out_dir: Path, title: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(blocks)

    md = [f"# {title}", ""]
    md.append("| " + " | ".join(rows[0]) + " |")
    md.append("|" + "|".join(["---"] * len(rows[0])) + "|")
    for r in rows[1:]:
        md.append("| " + " | ".join(r) + " |")
    md.append("")
    md.append("**表注**")
    for n in NOTES:
        md.append(f"- {n}")
    md.append("")
    md_path = out_dir / "baseline_comparison.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    csv_path = out_dir / "baseline_comparison.csv"
    csv_path.write_text("\n".join(",".join(r) for r in rows) + "\n", encoding="utf-8")

    json_path = out_dir / "baseline_comparison.json"
    json_path.write_text(json.dumps(blocks, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"markdown": str(md_path), "csv": str(csv_path), "json": str(json_path)}


async def main_async(args) -> int:
    sources = [
        ("单智能体基线", args.single_agent),
        ("KARMA", args.karma),
        (args.ours_label, args.ours),
    ]
    blocks = []
    for label, path in sources:
        if not path:
            continue
        p = Path(path)
        if not p.exists():
            print(f"!! 找不到 {label} 的产物：{path}")
            return 1
        blocks.append(summarize_method(label, path, load_kg(path)))

    if not blocks:
        print("!! 三个产物一个都没给，至少传 --single-agent / --karma / --ours 之一")
        return 1

    if args.verify:
        for b in blocks:
            print(f"  正在抽样验证 {b['label']} …")
            await add_accuracy(b, args)

    files = write_table(blocks, Path(args.output), args.title)
    rows = build_rows(blocks)
    width = max(len(r[0]) + len(r[1]) for r in rows) + 2
    for r in rows:
        print("  " + (r[0] + " " + r[1]).ljust(width) + "  " +
              "  ".join(x.ljust(18) for x in r[2:]))
    print()
    for k, v in files.items():
        print(f"  {k:9} -> {v}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="基线对比表（单智能体 / KARMA / 本系统）")
    p.add_argument("--single-agent", default=None, help="单智能体基线产出的 KG json")
    p.add_argument("--karma", default=None, help="KARMA 产出的 KG json")
    p.add_argument("--ours", default=None, help="本系统的全局 KG json")
    p.add_argument("--ours-label", default="本系统", help="本系统那一列的标题")
    p.add_argument("--title", default="Table 7. 与基线方法的抽取质量对比")
    p.add_argument("-o", "--output", default="output/baseline_comparison")
    p.add_argument("--verify", action="store_true",
                   help="额外跑 LLM 抽样验证以填「加权准确率」（慢，需要 LLM）")
    p.add_argument("--sample", type=int, default=100, help="每类抽样条数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--provider", default=None)
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument("--max-iterations", type=int, default=20)
    p.add_argument("--no-web-search", dest="web_search", action="store_false")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    if args.verbose:
        import logging
        logging.basicConfig(level=logging.INFO)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
