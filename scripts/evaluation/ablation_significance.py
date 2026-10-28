#!/usr/bin/env python
"""ablation_significance.py — 消融/基线配置的**逐篇配对**显著性检验。

口径（改之前先读这段）
----------------------
- **配对单位是"篇"**：论文正文写的是"所有指标在共同篇交集上按篇平均后报告"，这与
  ``paired_test`` 的配对语义一致。做法是：每个配置先按篇算出该配置在这一篇上的指标值
  （数量直接取条目数；三维质量取该篇所有条目的均值），再在**两个配置共同的篇集合**上配对。
- 检验与多重校正都走 ``agent.analysis.statistics``（全项目唯一实现），不另起炉灶。
- 同一指标的多次比较用 Holm–Bonferroni 校正；不校正会让"显著"变成随手可得。
- ``paired_test`` 在两组完全相同、或配对数 < 2 时返回 ``p_value=None``，本脚本照原样输出
  ``n/a``，不伪造显著性。

数据来源
--------
逐篇消融 KG，文件名形如 ``<paper>_abl_<CFG>_<剩余标记>_kg.json``。它们就是
``--assemble-only`` 读的逐篇缓存本身（见 ``KGOrchestrator._get_stage_files``）。
**Q1 没有逐篇文件**（它的配置与 P4 相同，只复制了全局图），用 ``--alias Q1=P4`` 映射。

⚠️ 置信度必须先还原：归一化对本体映射失败的实体乘 0.5，迭代/直接模式下会被重复施加，
而 ``scripts/kg/repair_unmapped_penalty.py`` 事后**只修了全局图、没修逐篇缓存**。实测逐篇缓存
里有三种情形：Q2/Q4/Q6/Q8 未被罚、P1–P4/Q3 罚一次、Q5/Q7 罚两次 —— 不还原就没法比置信度。
本脚本默认在内存里按每组的实测均值推定还原倍数（×1/×2/×4），不改任何落盘文件。

用法::

    python scripts/evaluation/ablation_significance.py --dir data/final \\
        --configs P1 P2 P3 P4 Q2 Q3 Q4 Q5 Q6 Q7 Q8 --ref Q8 -o output/stats
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # E402: 入口脚本先补 sys.path 再导入 agent

from agent.analysis.kg_stats import (  # noqa: E402
    QUALITY_METRICS,
    iter_items,
    load_kg,
    quality_value,
    quality_values,
    structural_counts,
)
from agent.analysis.statistics import holm_bonferroni, paired_test  # noqa: E402
from src.kgstore import existing_kg_path  # noqa: E402

ITEM_ORDER = ("entity", "binary", "hyperedge")
ITEM_ZH = {"entity": "实体", "binary": "二元关系", "hyperedge": "超边"}
METRIC_ZH = {"confidence": "置信度", "clarity": "清晰度", "relevance": "相关性"}


def medium_threshold() -> float:
    """低质量项阈值。取 config/pipeline.yaml 的 evaluator.medium_threshold，别写死。"""
    try:
        from agent.config import PipelineConfig

        val = PipelineConfig().evaluator.get("medium_threshold")
        return 0.35 if val is None else float(val)
    except Exception:
        return 0.35


#: 待检验的指标：(键, 中文名, 条目类型, 质量指标或 None=数量/派生量)
#: ``low_conf_ratio`` / ``low_score_ratio`` 是**派生量**：该篇低质量项占比。
#: 摘要里"迭代修正将低质量项比例降低"这句要靠它给出 p 值。
METRICS: List[Tuple[str, str, str, Optional[str]]] = []
for _t in ITEM_ORDER:
    METRICS.append((f"n_{_t}", f"{ITEM_ZH[_t]}数量", _t, None))
for _t in ITEM_ORDER:
    for _m in QUALITY_METRICS:
        METRICS.append((f"{_t}_{_m}", f"{ITEM_ZH[_t]}{METRIC_ZH[_m]}", _t, _m))
METRICS.append(("low_conf_ratio", "低质量项占比(置信度<阈值)", "", None))
METRICS.append(("low_score_ratio", "低质量项占比(综合分<阈值)", "", None))

FILENAME_RE = re.compile(r"^(?P<paper>.+?)_abl_(?P<cfg>[A-Za-z0-9]+)_(?P<rest>.+)_kg\.json$")


def discover(root: Path) -> Dict[str, Dict[str, Path]]:
    """扫出 {配置: {篇名: 文件路径}}。"""
    found: Dict[str, Dict[str, Path]] = {}
    for p in sorted(root.glob("*_abl_*_kg.json")):
        m = FILENAME_RE.match(p.name)
        if not m:
            continue
        found.setdefault(m.group("cfg"), {})[m.group("paper")] = p
    return found


def paper_metrics(
    kg_path: Path, med: float, conf_factor: float = 1.0
) -> Dict[str, Optional[float]]:
    """单篇 KG → 各指标值。数量恒有值；质量分/占比该篇没有条目时为 None。"""
    kg = load_kg(kg_path)
    counts = structural_counts(kg)
    out: Dict[str, Optional[float]] = {}
    for t in ITEM_ORDER:
        out[f"n_{t}"] = float(counts.get(t, 0))
    for t in ITEM_ORDER:
        for m in QUALITY_METRICS:
            vals = quality_values(kg, t, m)
            if t == "entity" and m == "confidence" and conf_factor != 1.0:
                vals = [
                    v
                    for v in (_entity_conf(i, conf_factor) for i in iter_items(kg, t))
                    if v is not None
                ]
            out[f"{t}_{m}"] = (sum(vals) / len(vals)) if vals else None
    # 低质量项占比：分母是该篇三维分齐全的条目数，分子是低于阈值的条数。
    lows_conf = lows_score = total = 0
    for t in ITEM_ORDER:
        for item in iter_items(kg, t):
            vals = [quality_value(item, m) for m in QUALITY_METRICS]
            if t == "entity" and conf_factor != 1.0:
                vals[0] = _entity_conf(item, conf_factor)  # 综合分里的置信度同样还原
            c = vals[0]
            if c is None or any(v is None for v in vals):
                continue
            total += 1
            lows_conf += 1 if c < med else 0
            lows_score += 1 if (sum(vals) / len(vals)) < med else 0
    out["low_conf_ratio"] = (lows_conf / total) if total else None
    out["low_score_ratio"] = (lows_score / total) if total else None
    return out


def collect(
    root: Path, configs: Sequence[str], alias: Dict[str, str], restore_penalty: bool = False
):
    """{配置: {篇名: {指标: 值}}} + 每个配置的还原倍数。

    alias 把缺逐篇文件的配置映射到实际存在的配置上。
    restore_penalty 打开时，对 ``normalization_penalized`` 实体在**内存里**还原置信度
    （倍数由该配置自己的数据推定），不改任何落盘文件。
    """
    found = discover(root)
    med = medium_threshold()
    print(f"[cfg] 低质量项阈值 medium_threshold={med}", flush=True)
    data: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    factors: Dict[str, Any] = {}
    for cfg in configs:
        src = alias.get(cfg, cfg)
        files = found.get(src)
        if not files:
            print(f"[WARN] {cfg}: 在 {root} 下没找到 *_abl_{src}_*_kg.json，跳过", flush=True)
            continue
        factor = 1.0
        info: Dict[str, Any] = {}
        if restore_penalty:
            factor, info = estimate_conf_factor(list(files.values()))
        tag = f"{cfg}" + (f"(= {src})" if src != cfg else "")
        extra = ""
        if restore_penalty and info:
            extra = (
                f"  还原倍数 ×{factor:g}（受罚 {info.get('penalized')} 条 "
                f"均值 {info.get('penalized_mean')} → 未受罚均值 {info.get('clean_mean')}）"
            )
        print(f"[load] {tag}: {len(files)} 篇{extra}", flush=True)
        data[cfg] = {paper: paper_metrics(path, med, factor) for paper, path in files.items()}
        factors[cfg] = {"factor": factor, **info}
    return data, factors


def _mean_std(vals: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    v = [x for x in vals if x is not None]
    if not v:
        return None, None
    mu = sum(v) / len(v)
    var = sum((x - mu) ** 2 for x in v) / len(v) if len(v) > 1 else 0.0
    return mu, var**0.5


#: 逐篇汇总与全局图的均值之差超过这个值，就认为两者不是同一轮产物。
CONSISTENCY_TOL = 0.02

#: ``normalization_penalized`` 实体被重复处罚时可能需要的还原倍数（0.5 的幂）。
#: 依据 ``scripts/kg/repair_unmapped_penalty.py``：归一化对映射失败的实体乘 0.5，迭代模式下
#: 按轮次重复执行会被连乘 2 次（直接模式 1 次）；事后该脚本只修了全局图，逐篇缓存没修。
_PENALTY_FACTORS = (1, 2, 4, 8)


def _entity_conf(item: Dict[str, Any], factor: float) -> Optional[float]:
    """取实体置信度；被归一化处罚过的按 ``factor`` 还原（factor=1 即原样）。"""
    c = quality_value(item, "confidence")
    if c is None or factor == 1.0:
        return c
    if (item.get("properties") or {}).get("normalization_penalized"):
        return min(1.0, c * factor)
    return c


def estimate_conf_factor(files: Sequence[Path]) -> Tuple[float, Dict[str, Any]]:
    """推断该配置的还原倍数：让「受罚实体」的均值尽量贴近「未受罚实体」的均值。

    不写文件、不猜常数 —— 倍数完全由该配置自己的数据定。
    """
    pen: List[float] = []
    clean: List[float] = []
    for p in files:
        try:
            kg = load_kg(p)
        except Exception:
            continue
        for e in iter_items(kg, "entity"):
            c = quality_value(e, "confidence")
            if c is None:
                continue
            (pen if (e.get("properties") or {}).get("normalization_penalized") else clean).append(c)
    if not pen or not clean:
        return 1.0, {"penalized": len(pen), "clean": len(clean)}
    mp, mc = sum(pen) / len(pen), sum(clean) / len(clean)
    factor = min(_PENALTY_FACTORS, key=lambda f: abs(min(1.0, f * mp) - mc))
    return float(factor), {
        "penalized": len(pen),
        "clean": len(clean),
        "penalized_mean": round(mp, 4),
        "clean_mean": round(mc, 4),
    }


def consistency_check(
    root: Path, data: Dict[str, Dict[str, Dict[str, Optional[float]]]], alias: Dict[str, str]
) -> Dict[str, Any]:
    """自检：逐篇文件汇总出来的质量均值，是否和该配置的全局 KG 对得上。

    为什么必须查：``data/final/*_abl_<CFG>_*_kg.json`` 是**逐篇快照**，和
    ``kg_global_<CFG>.db`` 的装配输入不一定是同一轮产物。若某个配置的逐篇文件是旧一轮
    跑出来的，它的均值会和全局差很远 —— 这时拿它做跨配置配对检验，比的是"两次运行"，
    不是"两个配置"，结论无效。实测 Q7 逐篇实体置信度 0.69、全局 0.93，就是这种情况。
    """
    out: Dict[str, Any] = {}
    metrics = [(f"{t}_{m}", t, m) for t in ITEM_ORDER for m in QUALITY_METRICS]
    for cfg, papers in data.items():
        src = alias.get(cfg, cfg)
        expected = root / f"kg_global_{src}.db"
        gpath = existing_kg_path(expected)
        if gpath is None:
            out[cfg] = {"checked": False, "reason": f"缺 {expected.name}"}
            continue
        gkg = load_kg(gpath)
        per_metric: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        worst_key, worst_diff = "", 0.0
        for key, t, m in metrics:
            pooled = [p.get(key) for p in papers.values()]
            p_mu, _ = _mean_std([x for x in pooled if x is not None])
            gvals = quality_values(gkg, t, m)
            g_mu = (sum(gvals) / len(gvals)) if gvals else None
            per_metric[key] = (p_mu, g_mu)
            if p_mu is not None and g_mu is not None and abs(p_mu - g_mu) > worst_diff:
                worst_key, worst_diff = key, abs(p_mu - g_mu)
        out[cfg] = {
            "checked": True,
            "worst_metric": worst_key,
            "worst_diff": round(worst_diff, 4),
            "consistent": worst_diff <= CONSISTENCY_TOL,
            "per_metric": {k: {"per_paper": v[0], "global": v[1]} for k, v in per_metric.items()},
        }
    return out


def print_consistency(check: Dict[str, Any]) -> None:
    print("\n[自检] 逐篇汇总 vs 全局 KG（差值 > %.2f 视为不同轮产物）" % CONSISTENCY_TOL)
    for cfg, c in check.items():
        if not c.get("checked"):
            print(f"  {cfg:4s} 未查：{c.get('reason')}")
        elif c["consistent"]:
            print(f"  {cfg:4s} OK    最大差 {c['worst_diff']:.4f} ({c['worst_metric']})")
        else:
            print(
                f"  {cfg:4s} **不一致**  最大差 {c['worst_diff']:.4f} ({c['worst_metric']}) "
                f"→ 该配置的逐篇文件可能是旧一轮产物，跨配置配对结论不可用"
            )
    print()


def compare(
    data: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    ref: str,
    others: Sequence[str],
    alpha: float,
) -> Dict[str, Any]:
    """按指标分组做配对检验，组内 Holm–Bonferroni 校正。"""
    ref_papers = data.get(ref) or {}
    if not ref_papers:
        raise SystemExit(f"[ERR] 参考配置 {ref} 没有数据")
    report: Dict[str, Any] = {"ref": ref, "alpha": alpha, "configs": {}, "metrics": {}}

    for cfg in others:
        if cfg not in data:
            continue
        common = sorted(set(ref_papers) & set(data[cfg]))
        block = {"n_papers_common": len(common), "n_papers_total": len(data[cfg])}
        for key, _zh, _t, _m in METRICS:
            a = [ref_papers[p].get(key) for p in common]
            b = [data[cfg][p].get(key) for p in common]
            a_f = [x for x in a if x is not None]
            b_f = [x for x in b if x is not None]
            res = paired_test(a, b)
            amu, asd = _mean_std(a_f)
            bmu, bsd = _mean_std(b_f)
            block[key] = {
                **res,
                "ref_mean": amu,
                "ref_std": asd,
                "ref_n": len(a_f),
                "other_mean": bmu,
                "other_std": bsd,
                "other_n": len(b_f),
            }
        report["configs"][cfg] = block

    # 每个指标内部对所有比较做 Holm 校正
    for key, zh, _t, _m in METRICS:
        pvals = [report["configs"][c][key].get("p_value") for c in report["configs"]]
        adj = holm_bonferroni(pvals, alpha=alpha)
        for c, p_adj in zip(list(report["configs"]), adj):
            report["configs"][c][key]["p_value_holm"] = p_adj
        report["metrics"][key] = {"zh": zh}
    return report


def fmt(v: Optional[float], nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def write_outputs(report: Dict[str, Any], others: Sequence[str], out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = report["ref"]
    lines = [
        f"# 消融配对显著性检验（参考配置：{ref}）",
        "",
        "配对单位 = 文献（篇）：每篇先算该配置的指标值，再在**两配置共同的篇集合**上做"
        " Wilcoxon 符号秩检验；同一指标内的多次比较经 Holm–Bonferroni 校正。"
        " `p(Holm) < 0.05` 才算显著。效应量为 Cliff's δ。",
        "",
    ]
    check = report.get("consistency_check") or {}
    bad = [c for c, v in check.items() if v.get("checked") and not v.get("consistent")]
    if bad:
        lines += [
            "> ⚠ **自检未通过的配置**："
            + "、".join(bad)
            + "。其逐篇文件与全局 KG 不是同一轮产物（逐篇均值差 > %.2f），"
            "这些配置的配对结论**不可用于论文**，需重跑或重新装配逐篇产物。" % CONSISTENCY_TOL,
            "",
        ]
    for cfg in others:
        b = report["configs"].get(cfg)
        if not b:
            continue
        lines.append(f"## {ref} vs {cfg}（共同 {b['n_papers_common']}/{b['n_papers_total']} 篇）")
        lines.append("")
        lines.append(
            f"| 指标 | {ref} 均值±SD | {cfg} 均值±SD | n篇 | p | p(Holm) | Cliff's δ | 效应 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for key, zh, _t, _m in METRICS:
            m = b[key]
            star = (
                "**"
                if (m.get("p_value_holm") is not None and m["p_value_holm"] < report["alpha"])
                else ""
            )
            lines.append(
                f"| {zh} | {fmt(m['ref_mean'])} ± {fmt(m['ref_std'])} "
                f"| {fmt(m['other_mean'])} ± {fmt(m['other_std'])} | {m['n_pairs']} "
                f"| {fmt(m.get('p_value'), 4)} | {star}{fmt(m.get('p_value_holm'), 4)}{star} "
                f"| {fmt(m.get('cliffs_delta'), 3)} | {m.get('effect_size') or '-'} |"
            )
        lines.append("")

    md_path = out_dir / "ablation_significance.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    json_path = out_dir / "ablation_significance.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"markdown": str(md_path), "json": str(json_path)}


def main() -> int:
    ap = argparse.ArgumentParser(description="消融/基线的逐篇配对显著性检验")
    ap.add_argument("--dir", default="data/final", help="逐篇 KG 所在目录")
    ap.add_argument("--configs", nargs="+", required=True, help="全部配置名（顺序即报告顺序）")
    ap.add_argument("--ref", default="Q8", help="参考配置（通常是完整配置）")
    ap.add_argument(
        "--alias",
        nargs="*",
        default=["Q1=P4"],
        help="配置别名，形如 Q1=P4（Q1 无逐篇文件，默认映射到 P4）",
    )
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument(
        "--raw-confidence",
        dest="restore_penalty",
        action="store_false",
        help="不还原置信度。**默认开启还原**：逐篇缓存里 Q2/Q4/Q6/Q8 未被罚、"
        "P1–P4/Q3 罚一次（×2）、Q5/Q7 罚两次（×4），不还原就无法跨配置比置信度，"
        "且「逐篇 vs 全局」自检会失败。还原只在内存里做，不改文件",
    )
    ap.add_argument(
        "--only-consistent",
        dest="only_consistent",
        action="store_true",
        help="只保留通过「逐篇 vs 全局」自检的配置（推荐用于论文口径）",
    )
    ap.add_argument("-o", "--output", default="output/stats")
    args = ap.parse_args()

    alias = dict(a.split("=", 1) for a in args.alias if "=" in a)
    root = Path(args.dir)
    if not root.is_dir():
        print(f"[ERR] 目录不存在：{root}")
        return 1

    data, factors = collect(root, args.configs, alias, restore_penalty=args.restore_penalty)
    check = consistency_check(root, data, alias)
    print_consistency(check)

    if args.only_consistent:
        keep = [c for c in data if check.get(c, {}).get("consistent")]
        dropped = [c for c in data if c not in keep]
        if dropped:
            print(f"[filter] 剔除未通过自检的配置：{', '.join(dropped)}")
        data = {c: data[c] for c in keep}

    if args.ref not in data:
        print(f"[ERR] 参考配置 {args.ref} 无数据（可用：{sorted(data)}）")
        return 1
    others = [c for c in args.configs if c != args.ref and c in data]
    report = compare(data, args.ref, others, args.alpha)
    report["consistency_check"] = check
    report["penalty_factors"] = factors
    files = write_outputs(report, others, Path(args.output))

    for cfg in others:
        b = report["configs"].get(cfg)
        if not b:
            continue
        sig = [
            zh for key, zh, _t, _m in METRICS if (b[key].get("p_value_holm") or 1.0) < args.alpha
        ]
        print(
            f"  {args.ref} vs {cfg:3s} 共同 {b['n_papers_common']:3d} 篇  显著指标: "
            f"{('、'.join(sig)) if sig else '无'}"
        )
    for k, v in files.items():
        print(f"  {k:9} -> {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
