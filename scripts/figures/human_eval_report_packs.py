#!/usr/bin/env python
"""human_eval_report_packs.py — 四类人工核验包的分析（题目质量 / 审计金标准 / 端到端盲评 / 超边语义）。

与 `human_eval_report.py`（来源忠实度那一包）互补：那一包的口径是"条目 vs 原文分块"，
这里四个包各自有自己的标签体系与统计量。输出直接对应论文表 7–9：

* 表 7 一致性：每个任务的专家间一致率 / Cohen's κ，以及裁判–专家一致率 / κ
* 表 8 审计金标准：以人工为准的精确率 / 召回率 / F1
* 表 9 端到端盲评：四种方法的完整性均分、每题排序、Kendall's W

用法::

    python scripts/figures/human_eval_report_packs.py --pack human_eval_pack
    # 只跑某一包：
    python scripts/figures/human_eval_report_packs.py --pack human_eval_pack --only audit

未填写的包会被跳过（打印"尚无标注"），所以随时可以先跑一部分。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Optional, Sequence, Tuple

PACKS = {
    "query": ("01_题目质量", "题目质量"),
    "audit": ("02_审计金标准", "审计金标准"),
    "e2e": ("03_端到端盲评", "端到端盲评"),
    "hyperedge": ("04_超边语义", "超边语义"),
}


# ----------------------------------------------------------------------
# 基础统计
# ----------------------------------------------------------------------


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def read_sheet(pack: Path, who: str) -> Dict[str, Dict[str, str]]:
    rows = read_csv(pack / f"标注表_专家{who}.csv")
    return {
        (r.get("id") or "").strip(): {k: (v or "").strip() for k, v in r.items()}
        for r in rows
        if (r.get("id") or "").strip()
    }


def filled(rec: Dict[str, str], keys: Sequence[str]) -> bool:
    return all(rec.get(k) for k in keys)


def cohen_kappa(a: Sequence[str], b: Sequence[str], labels: Sequence[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def weighted_kappa(a: Sequence[str], b: Sequence[str], order: Sequence[str], quadratic=True) -> float:
    # 只用双方都落在 order 里的条目（含"无法判断"这类被排除的标签）
    pairs = [(x, y) for x, y in zip(a, b) if x in order and y in order]
    a = [x for x, _ in pairs]
    b = [y for _, y in pairs]
    idx = {l: i for i, l in enumerate(order)}
    n = len(a)
    if n == 0:
        return float("nan")
    k = len(order)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    row = [sum(r) for r in obs]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) if quadratic else abs(i - j)
            num += w * obs[i][j]
            den += w * row[i] * col[j] / n
    return 1 - num / den if den else float("nan")


def kendall_w(rankings: List[List[float]]) -> float:
    """Kendall's W：rankings 为每位标注者对同一组对象的排序（数值越小越好）。"""
    m = len(rankings)
    if m < 2:
        return float("nan")
    n = len(rankings[0])
    sums = [sum(r[j] for r in rankings) for j in range(n)]
    mean_s = sum(sums) / n
    s = sum((x - mean_s) ** 2 for x in sums)
    return 12 * s / (m * m * (n ** 3 - n)) if n > 1 else float("nan")


def fmt(x: float, nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


# ----------------------------------------------------------------------
# 各包分析
# ----------------------------------------------------------------------


def analyze_query(pack: Path) -> Dict:
    A, B = read_sheet(pack, "A"), read_sheet(pack, "B")
    keys = ["multi", "answerable", "verdict"]
    ids = [i for i in A if filled(A[i], keys) and filled(B.get(i, {}), keys)]
    out = {"n": len(ids), "fields": {}}
    if not ids:
        return out
    for k, labels in (
        ("multi", ["明确多元", "偏二元", "说不清"]),
        ("answerable", ["能", "部分能", "不能", "无法判断"]),
        ("verdict", ["可留", "需改写", "建议删除"]),
    ):
        a = [A[i][k] for i in ids]
        b = [B[i][k] for i in ids]
        agree = sum(1 for x, y in zip(a, b) if x == y) / len(ids)
        out["fields"][k] = {
            "agreement": agree,
            "kappa": cohen_kappa(a, b, labels),
            "dist_A": dict(Counter(a)),
            "dist_B": dict(Counter(b)),
        }
    drop = [i for i in ids if A[i]["verdict"] == "建议删除" or B[i]["verdict"] == "建议删除"]
    out["suggest_drop"] = drop
    return out


def _binary_metrics(pairs: List[Tuple[bool, bool]]) -> Dict:
    tp = sum(1 for h, m in pairs if h and m)
    fp = sum(1 for h, m in pairs if not h and m)
    fn = sum(1 for h, m in pairs if h and not m)
    tn = sum(1 for h, m in pairs if not h and not m)
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else float("nan")
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1,
        "agreement": (tp + tn) / max(1, tp + tn + fp + fn),
        "kappa": cohen_kappa(
            ["有据" if h else "无据" for h, _ in pairs],
            ["有据" if m else "无据" for _, m in pairs],
            ["有据", "无据"],
        ),
    }


def _mean_metrics(ms: List[Dict]) -> Dict:
    if not ms:
        return {}
    out = {}
    for k in ("precision", "recall", "f1", "agreement", "kappa"):
        vals = [m[k] for m in ms if not (isinstance(m[k], float) and math.isnan(m[k]))]
        out[k] = mean(vals) if vals else float("nan")
    for k in ("tp", "fp", "fn", "tn"):
        out[k] = int(round(mean([m[k] for m in ms])))
    return out


def analyze_audit(pack: Path) -> Dict:
    """以人工判定为金标准，评估审计器（机器判定）的精确率/召回率/F1。

    两种口径：strict —— 只有「足以支持」算有据；lenient —— 「足以支持/部分支持」都算有据。
    每位标注者各自算一遍再取均值（比"只统计两人一致处"更充分地使用标注），
    同时单列两人一致子集上的结果作为补充。
    """
    A, B = read_sheet(pack, "A"), read_sheet(pack, "B")
    key = read_csv(pack / "密钥.csv")
    machine = {(r.get("编号") or "").strip(): (r.get("机器判定") or "").strip() for r in key}
    labels = ["足以支持", "部分支持", "不足以支持", "无法判断"]
    ids = [i for i in A if A[i].get("support") and B.get(i, {}).get("support")]
    out = {"n": len(ids)}
    if not ids:
        return out

    a = [A[i]["support"] for i in ids]
    b = [B[i]["support"] for i in ids]
    out["expert_agreement"] = sum(1 for x, y in zip(a, b) if x == y) / len(ids)
    out["expert_kappa"] = cohen_kappa(a, b, labels)
    out["expert_weighted_kappa"] = weighted_kappa(a, b, labels[:3])

    def to_pairs(recs: Dict[str, Dict[str, str]], strict: bool,
                 id_list: Optional[List[str]] = None) -> List[Tuple[bool, bool]]:
        pairs = []
        for i in (id_list or ids):
            lab = recs[i]["support"]
            if lab == "足以支持":
                human = True
            elif lab == "部分支持":
                human = (not strict)
            else:  # 不足以支持 / 无法判断
                human = False
            pairs.append((human, machine.get(i) == "supported"))
        return pairs

    out["per_rater"] = {}
    for who, recs in (("A", A), ("B", B)):
        out["per_rater"][who] = {
            "strict": _binary_metrics(to_pairs(recs, True)),
            "lenient": _binary_metrics(to_pairs(recs, False)),
        }
    out["mean"] = {
        "strict": _mean_metrics([out["per_rater"][w]["strict"] for w in ("A", "B")]),
        "lenient": _mean_metrics([out["per_rater"][w]["lenient"] for w in ("A", "B")]),
    }
    # 补充：两人一致子集
    consensus = [i for i in ids if A[i]["support"] == B[i]["support"]]
    out["n_consensus"] = len(consensus)
    if consensus:
        cons_recs = {i: {"support": A[i]["support"]} for i in consensus}
        out["consensus"] = {
            "strict": _binary_metrics(to_pairs(cons_recs, True, consensus)),
            "lenient": _binary_metrics(to_pairs(cons_recs, False, consensus)),
        }
    return out


def analyze_e2e(pack: Path) -> Dict:
    A, B = read_sheet(pack, "A"), read_sheet(pack, "B")
    key_rows = read_csv(pack / "密钥.csv")
    key = {(r.get("编号") or "").strip(): (r.get("方法") or "").strip() for r in key_rows}
    # 字段形如 A_complete / B_complete / ...
    ids = [i for i in A if any(k.endswith("_complete") and A[i].get(k) for k in A[i])]
    out = {"n": len(ids)}
    if not ids:
        return out

    per_method = defaultdict(list)
    ranking_A, ranking_B = [], []
    for q in ids:
        scored = []
        for lab in "ABCD":
            v = A[q].get(f"{lab}_complete")
            m = key.get(f"{q}-{lab}")
            if v and m:
                per_method[m].append(float(v))
                scored.append((m, float(v)))
        if len(scored) == 4:
            order = sorted(scored, key=lambda t: -t[1])
            ranking_A.append({m: r for r, (m, _) in enumerate(order, start=1)})
    for q in ids:
        scored = []
        for lab in "ABCD":
            v = B.get(q, {}).get(f"{lab}_complete")
            m = key.get(f"{q}-{lab}")
            if v and m:
                scored.append((m, float(v)))
        if len(scored) == 4:
            order = sorted(scored, key=lambda t: -t[1])
            ranking_B.append({m: r for r, (m, _) in enumerate(order, start=1)})

    out["by_method"] = {
        m: {"n": len(v), "mean": mean(v) if v else float("nan"),
            "sd": pstdev(v) if len(v) > 1 else 0.0}
        for m, v in sorted(per_method.items())
    }

    # 每题内按 1..4 排序（1 = 最好），再对题目取平均；W 衡量两位标注者把四种方法
    # 排成同一顺序的程度（n = 4 个方法，m = 2 位标注者）。
    def mean_ranks(rankings: List[Dict[str, int]], methods: List[str]) -> List[float]:
        rows = [r for r in rankings if set(r) == set(methods)]
        if not rows:
            return []
        return [mean([r[m] for r in rows]) for m in methods]

    methods = sorted({m for r in ranking_A for m in r})
    if methods:
        ms_A = mean_ranks(ranking_A, methods)
        ms_B = mean_ranks(ranking_B, methods)
        if ms_A and ms_B:
            out["kendall_w"] = kendall_w([ms_A, ms_B])
            out["mean_rank"] = {
                m: mean([ms_A[i], ms_B[i]]) for i, m in enumerate(methods)
            }
        elif ms_A:
            out["mean_rank"] = {m: ms_A[i] for i, m in enumerate(methods)}
    return out


def analyze_hyperedge(pack: Path) -> Dict:
    A, B = read_sheet(pack, "A"), read_sheet(pack, "B")
    labels = ["是", "部分", "否", "原文不足"]
    ids = [i for i in A if A[i].get("same_unit") and B.get(i, {}).get("same_unit")]
    out = {"n": len(ids)}
    if not ids:
        return out
    a = [A[i]["same_unit"] for i in ids]
    b = [B[i]["same_unit"] for i in ids]
    out["expert_agreement"] = sum(1 for x, y in zip(a, b) if x == y) / len(ids)
    out["expert_kappa"] = cohen_kappa(a, b, labels)
    # 语义正确率：是=1、部分=0.5、否=0、原文不足不计入分母（并单列比例）
    for who, seq in (("A", a), ("B", b)):
        scored = [1.0 if x == "是" else 0.5 if x == "部分" else 0.0 for x in seq if x in ("是", "部分", "否")]
        out[f"accuracy_{who}"] = mean(scored) if scored else float("nan")
        out[f"insufficient_{who}"] = sum(1 for x in seq if x == "原文不足") / len(seq)
    out["dist_A"] = dict(Counter(a))
    out["dist_B"] = dict(Counter(b))
    return out


ANALYZERS = {
    "query": analyze_query,
    "audit": analyze_audit,
    "e2e": analyze_e2e,
    "hyperedge": analyze_hyperedge,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="四类人工核验包的分析")
    ap.add_argument("--pack", default="human_eval_pack")
    ap.add_argument("--only", choices=list(PACKS), action="append", default=None)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    base = Path(args.pack)
    results, lines = {}, ["# 人工核验结果（自动生成）\n"]
    for key, (dirname, label) in PACKS.items():
        if args.only and key not in args.only:
            continue
        pack = base / dirname
        if not pack.exists():
            continue
        res = ANALYZERS[key](pack)
        results[key] = res
        if not res.get("n"):
            lines.append(f"## {label}\n\n尚无标注（两份标注表都为空或未对齐）。\n")
            continue
        lines.append(f"## {label}（n = {res['n']}）\n")
        if key == "query":
            for f, v in res["fields"].items():
                lines.append(f"- {f}: 一致率 {v['agreement']:.3f}，κ {fmt(v['kappa'])}；"
                             f"专家A 分布 {v['dist_A']}，专家B 分布 {v['dist_B']}")
            if res["suggest_drop"]:
                lines.append(f"- 被判“建议删除”的题目：{', '.join(res['suggest_drop'])}")
        elif key == "audit":
            lines.append(f"- 专家间一致率 {res['expert_agreement']:.3f}，Cohen's κ {fmt(res['expert_kappa'])}"
                         f"（有序三分类加权 κ {fmt(res['expert_weighted_kappa'])}）")
            for name, lab in (("strict", "严格（部分支持不计为有据）"), ("lenient", "宽松（部分支持计为有据）")):
                v = res["mean"][name]
                lines.append(f"- {lab}：精确率 {fmt(v['precision'])}，召回率 {fmt(v['recall'])}，"
                             f"F1 {fmt(v['f1'])}，一致率 {v['agreement']:.3f}，κ {fmt(v['kappa'])}"
                             f"（TP {v['tp']} / FP {v['fp']} / FN {v['fn']} / TN {v['tn']}，两位标注者均值）")
                for who in ("A", "B"):
                    w = res["per_rater"][who][name]
                    lines.append(f"    - 专家{who}：P {fmt(w['precision'])} / R {fmt(w['recall'])} / "
                                 f"F1 {fmt(w['f1'])} / κ {fmt(w['kappa'])}")
            if res.get("consensus"):
                c = res["consensus"]["strict"]
                lines.append(f"- 补充：两人一致子集（n={res['n_consensus']}）严格口径 "
                             f"P {fmt(c['precision'])} / R {fmt(c['recall'])} / F1 {fmt(c['f1'])}")
        elif key == "e2e":
            for m, v in res["by_method"].items():
                lines.append(f"- {m}: 完整性 {v['mean']:.2f} ± {v['sd']:.2f}（n={v['n']}）")
            if res.get("mean_rank"):
                lines.append(f"- 平均排序：{ {m: round(x, 2) for m, x in res['mean_rank'].items()} }"
                             f"（1 = 最好）；Kendall's W = {fmt(res.get('kendall_w'))}")
        elif key == "hyperedge":
            lines.append(f"- 专家间一致率 {res['expert_agreement']:.3f}，Cohen's κ {fmt(res['expert_kappa'])}")
            lines.append(f"- 语义正确率：专家A {fmt(res['accuracy_A'])}，专家B {fmt(res['accuracy_B'])}；"
                         f"“原文不足”占比：A {res['insufficient_A']:.1%} / B {res['insufficient_B']:.1%}")
            lines.append(f"- 分布：A {res['dist_A']}；B {res['dist_B']}")
        lines.append("")

    if not results:
        print("没有可分析的包（检查 --pack 路径）")
        return 1
    text = "\n".join(lines)
    print(text)
    out = Path(args.output or (base / "核验结果.md"))
    out.write_text(text, encoding="utf-8")
    (base / "核验结果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out} 与 {base / '核验结果.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
