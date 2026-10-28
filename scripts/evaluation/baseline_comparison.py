"""基线对比表（论文 Table 7）：单智能体基线 / KARMA / kg-gen / 本系统。

各方法的产物文件名与位置各不相同，这里统一接起来：数量与三维质量走
``agent.analysis.kg_stats``，加权准确率走 ``agent.validation.grounding_verifier``。
三个基线各自的已知缺口（KARMA 实体质量分是硬编码占位值 0.5、不支持超边；kg-gen
无类型体系、无质量分、无本体映射、不支持超边）在表中显式标为 ``N/A``，详见表注。

用法: python scripts/evaluation/baseline_comparison.py --single-agent <json> --karma <json> \\
          --kg-gen <json> --ours <json> -o <dir>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.llm_factory import add_llm_cli_args, endpoint_from_args  # noqa: E402
from agent.analysis.kg_stats import (  # noqa: E402
    QUALITY_METRICS,
    iter_items,
    load_kg,
    quality_summary,
    quality_values,
    structural_counts,
)
from src.kgstore import existing_kg_path  # noqa: E402

ITEM_ORDER = ("entity", "binary", "hyperedge")
ITEM_ZH = {"entity": "实体", "binary": "二元关系", "hyperedge": "超边"}
METRIC_ZH = {"confidence": "置信度", "clarity": "清晰度", "relevance": "相关性"}

METRIC_KEYS = ("confidence", "clarity", "relevance")


def _placeholder_mask(kg: Dict[str, Any], item_type: str, metric: str) -> bool:
    """该类型的这个指标是不是占位值（全部条目都标了 has_* = False）。

    KARMA 的实体质量分是脚本硬编码的 0.5、不是模型打分，混进均值会显得「中等」。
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
    """跑来源忠实度核验，取加权忠实率（表 7 的准确率列）。"""
    from agent.validation.grounding_verifier import (
        GroundingConfig,
        env_endpoint,
        run_grounding,
        summarize,
    )

    kg = load_kg(block["path"])
    # KARMA 没有超边，且忠实度核验只支持二元/超边（实体不属"忠实度"）。
    kinds = [t for t in ITEM_ORDER if t in ("binary", "hyperedge") and block["counts"].get(t)]
    block["accuracy"] = {t: None for t in ITEM_ORDER}
    block["accuracy_detail"] = {}
    if not kinds:
        return
    cfg = GroundingConfig(
        sample=args.sample, seed=args.seed, types=tuple(kinds), concurrency=args.concurrency
    )
    endpoint = getattr(args, "endpoint", None) or env_endpoint(args)
    # 分块后缀必须显式给：同一篇文档在 12 个消融配置 + 3 个基线下各有一份分块缓存，
    # 让 ChunkStore 靠覆盖率猜会挑到别配置的块（不同配置的块边界并不一致），
    # 整批条目对错原文 → 忠实率被系统性低估。实测 Q8 因此从 0.586 掉到 0.418。
    chunk_suffix = (
        (getattr(args, "suffix_map", None) or {}).get(block["label"])
        or (kg.get("metadata") or {}).get("cache_suffix")
        or None
    )
    if not chunk_suffix:
        print(
            f"[warn] 「{block['label']}」({block['path']}) 没给分块后缀，"
            f"分块文件将靠猜（结果可能偏低）；建议加 --chunk-suffix {block['label']}=<后缀>"
        )
    res = await run_grounding(kg, endpoint, cfg, chunk_suffix=chunk_suffix)
    detail = {}
    for t in kinds:
        rows_t = [r for r in res["records"] if r["kind"] == t]
        detail[t] = summarize(rows_t)
        block["accuracy"][t] = detail[t]["counts"]["weighted_correctness"]
    block["accuracy_detail"] = detail


def _count_cell(block: Dict[str, Any], t: str) -> str:
    """数量列。计数为 0 记 ``N/A``：0 个条目与「该方法不产出这类结构」
    （KARMA / kg-gen 没有超边）在表里无法区分，与 ``_accuracy_cell`` 同一约定。"""
    n = block["counts"].get(t, 0)
    return "N/A" if not n else str(n)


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
    return "N/A" if v is None else f"{v:.3f}"


def build_rows(blocks: List[Dict[str, Any]]) -> List[List[str]]:
    header = ["维度", "指标"] + [b["label"] for b in blocks]
    rows: List[List[str]] = [header]
    for t in ITEM_ORDER:
        rows.append([ITEM_ZH[t], "数量"] + [_count_cell(b, t) for b in blocks])
        for m in METRIC_KEYS:
            rows.append([ITEM_ZH[t], METRIC_ZH[m]] + [_mean_cell(b, t, m) for b in blocks])
        if any("accuracy" in b for b in blocks):
            rows.append([ITEM_ZH[t], "加权准确率"] + [_accuracy_cell(b, t) for b in blocks])
    return rows


NOTES = [
    "加权准确率来自独立的 LLM 事后抽样验证（correct 计 1、partial 计 0.5），"
    "抽取阶段与验证阶段使用不同模型，以避免自评偏差。",
    "KARMA 不支持超边结构，其超边相关指标一律记为 N/A。",
    "KARMA 本体不产出节点级三维质量分，其实体质量分在适配层被置为占位值 0.5；"
    "本表对这类占位值记为 N/A（占位），不计入均值 —— 否则会得到看似中等、实则未测的结果。",
    "kg-gen（KGGen）不支持超边结构，超边相关行记为 N/A；它按实体名抽取、不产出类型体系，"
    "全部实体落为 Other；也不产出节点级三维质量分与本体标识符，"
    "相应行记为 N/A（占位）/ 覆盖率 0%。",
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
        ("kg-gen", args.kg_gen),
        (args.ours_label, args.ours),
    ]
    blocks = []
    for label, path in sources:
        if not path:
            continue
        p = existing_kg_path(path)
        if p is None:
            print(f"!! 找不到 {label} 的产物：{path}")
            return 1
        blocks.append(summarize_method(label, str(p), load_kg(p)))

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
        print(
            "  " + (r[0] + " " + r[1]).ljust(width) + "  " + "  ".join(x.ljust(18) for x in r[2:])
        )
    print()
    for k, v in files.items():
        print(f"  {k:9} -> {v}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="基线对比表（单智能体 / KARMA / 本系统）")
    p.add_argument("--single-agent", default=None, help="单智能体基线产出的 KG json")
    p.add_argument("--karma", default=None, help="KARMA 产出的 KG json")
    p.add_argument("--kg-gen", dest="kg_gen", default=None, help="kg-gen 基线产出的 KG json")
    p.add_argument("--ours", default=None, help="本系统的全局 KG json")
    p.add_argument("--ours-label", default="本系统", help="本系统那一列的标题")
    p.add_argument("--title", default="Table 7. 与基线方法的抽取质量对比")
    p.add_argument("-o", "--output", default="output/baseline_comparison")
    p.add_argument(
        "--verify",
        action="store_true",
        help="额外跑 LLM 抽样验证以填「加权准确率」（慢，需要 LLM）",
    )
    p.add_argument("--sample", type=int, default=100, help="每类抽样条数")
    p.add_argument("--seed", type=int, default=42)
    add_llm_cli_args(p)
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument(
        "--chunk-suffix",
        dest="chunk_suffix",
        action="append",
        default=[],
        metavar="标签=后缀",
        help="显式指定某一列的分块缓存后缀，可重复，如 Q8=abl_Q8_agent。"
        "不指定时取该 KG metadata 里的 cache_suffix；两者都没有就只能靠猜，"
        "猜错会把条目对错原文块、忠实率被系统性低估",
    )
    p.add_argument("--max-iterations", type=int, default=20)
    p.add_argument("--no-web-search", dest="web_search", action="store_false")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    args.endpoint = endpoint_from_args(args)
    # "标签=后缀" → {"标签": "后缀"}；标签用列名（如 Q8 / KARMA / kg-gen）
    args.suffix_map = {}
    for item in args.chunk_suffix:
        if "=" in item:
            k, v = item.split("=", 1)
            args.suffix_map[k.strip()] = v.strip()
        else:
            p.error(f"--chunk-suffix 需要写成 标签=后缀，收到：{item}")

    if args.verbose:
        import logging

        logging.basicConfig(level=logging.INFO)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
