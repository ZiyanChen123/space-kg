#!/usr/bin/env python
"""human_eval_report.py — 人工校核结果分析：专家间一致性、裁判与专家一致性。

输入（``human_eval_pack/``）::

    标注表_专家A.csv   填好的「判定」列
    标注表_专家B.csv   同上
    裁判判定_密钥.csv  裁判的判定（分析阶段才读）

输出（同时打印并写 ``human_eval_report.json`` / ``human_eval_report.md``）::

    - 专家 A 与 B 的一致率、Cohen's κ（四类与「找不到表述并入不忠实」的三类两种口径）
    - 裁判与专家（两者一致处）的一致率、κ
    - 混淆矩阵、按条目类型/配置分层
    - 双方各自的加权忠实率（与表 5 口径一致：忠实=1、部分=0.5、其余=0）

用法::

    python scripts/figures/human_eval_report.py --pack human_eval_pack
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS4 = ["忠实", "部分忠实", "不忠实", "原文中找不到该表述"]
MERGE3 = {
    "忠实": "忠实",
    "部分忠实": "部分忠实",
    "不忠实": "不忠实",
    "原文中找不到该表述": "不忠实",
}
WEIGHT = {"忠实": 1.0, "部分忠实": 0.5, "不忠实": 0.0, "原文中找不到该表述": 0.0}
COL = "判定"


def read_sheet(path: Path) -> dict:
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            no = (row.get("编号") or "").strip()
            v = (row.get(COL) or "").strip()
            if not no:
                continue
            if v not in LABELS4:
                v = next((k for k in LABELS4 if k and k in v), "") if v else ""
            out[no] = v
    return out


def read_key(path: Path) -> dict:
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["编号"] or "").strip()] = {
                "config": row.get("配置", ""),
                "kind": row.get("条目类型", ""),
                "verdict": (row.get("裁判判定") or "").strip(),
            }
    return out


def cohen_kappa(a, b, labels):
    """Cohen's κ（顺序无关的类别配对）。"""
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca.get(k, 0) / n) * (cb.get(k, 0) / n) for k in labels)
    if abs(1 - pe) < 1e-12:
        return 1.0 if po > 1 - 1e-9 else 0.0  # 浮点比较不能写 po == 1
    return (po - pe) / (1 - pe)


def weighted_rate(labels):
    vals = [WEIGHT[k] for k in labels if k in WEIGHT]
    return sum(vals) / len(vals) if vals else None


def weighted_kappa(a, b, labels, quadratic: bool = False) -> float:
    """线性/二次加权 Cohen's κ（用于**有序**标签）。

    四分类里 忠实 > 部分忠实 > 不忠实 是有序的，而「原文中找不到该表述」不在这个序上。
    因此对「找不到表述并入不忠实」后的三分类再算一次加权 κ：它把
    「忠实 vs 部分忠实」与「忠实 vs 不忠实」区分为不同严重程度，
    比非加权 κ 更贴合这类有序判断。
    """
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    n = len(a)
    if n == 0 or k < 2:
        return 0.0
    ca, cb = Counter(a), Counter(b)
    pa = {lab: ca[lab] / n for lab in labels}
    pb = {lab: cb[lab] / n for lab in labels}

    po = 0.0
    for x, y in zip(a, b):
        d = abs(idx[x] - idx[y]) / (k - 1)
        po += (1 - (d * d if quadratic else d)) / n

    # 期望一致度必须在**完整 k×k 网格**上求和：只累加观测到的格子会
    # 得到大于 1 的 κ（不可解释）。
    pe = 0.0
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            d = abs(i - j) / (k - 1)
            w = 1 - (d * d if quadratic else d)
            pe += w * pa[li] * pb[lj]
    if abs(1 - pe) < 1e-12:
        return 1.0 if po > 1 - 1e-9 else 0.0  # 浮点比较不能写 po == 1
    return (po - pe) / (1 - pe)


def fmt(x):
    return "—" if x is None else f"{x:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser(description="人工校核结果分析")
    ap.add_argument("--pack", default="human_eval_pack")
    args = ap.parse_args()
    pack = Path(args.pack)
    A = read_sheet(pack / "标注表_专家A.csv")
    B = read_sheet(pack / "标注表_专家B.csv")
    KEY = read_key(pack / "裁判判定_密钥.csv")
    if not A or not B:
        print("!! 标注表为空或不存在")
        return 1

    ids = [k for k in KEY if k in A or k in B]
    filled_a = [k for k in ids if A.get(k)]
    filled_b = [k for k in ids if B.get(k)]
    both = [k for k in ids if A.get(k) and B.get(k)]
    print(
        f"条目 {len(ids)}；专家A 已填 {len(filled_a)}；专家B 已填 {len(filled_b)}；"
        f"两人都填 {len(both)}"
    )
    if not both:
        print("!! 还没有两人都完成的条目")
        return 2

    a4 = [A[k] for k in both]
    b4 = [B[k] for k in both]
    j4 = [KEY[k]["verdict"] for k in both]
    valid = [i for i in range(len(both)) if j4[i] in LABELS4]
    print(f"其中裁判判定可解析 {len(valid)} 条")

    rep: dict = {"n_items": len(ids), "n_both": len(both), "n_judge_valid": len(valid)}
    lines = ["# 人工校核结果", ""]

    def block(name, xs, ys, labels):
        agree = sum(1 for x, y in zip(xs, ys) if x == y) / len(xs)
        k = cohen_kappa(xs, ys, labels)
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"- 条目数 {len(xs)}")
        lines.append(f"- 一致率 {100 * agree:.1f}%")
        lines.append(f"- Cohen's κ **{k:.3f}**")
        lines.append("")
        rep[name] = {"n": len(xs), "agreement": round(agree, 4), "kappa": round(k, 4)}
        for lab in labels:
            sub = [(x, y) for x, y in zip(xs, ys) if x == lab]
            if sub:
                c = sum(1 for x, y in sub if x == y) / len(sub)
                lines.append(f"  - 真值={lab} 时一致率 {100 * c:.1f}%（n={len(sub)}）")
        lines.append("")

    block("专家A vs 专家B（四类）", a4, b4, LABELS4)
    block(
        "专家A vs 专家B（找不到表述并入不忠实）",
        [MERGE3[x] for x in a4],
        [MERGE3[x] for x in b4],
        ["忠实", "部分忠实", "不忠实"],
    )
    # 有序三分类的加权 κ：把分歧按严重程度打折，比非加权更适合这类判定
    a3 = [MERGE3[x] for x in a4]
    b3 = [MERGE3[x] for x in b4]
    L3 = ["忠实", "部分忠实", "不忠实"]
    kw_lin = weighted_kappa(a3, b3, L3)
    kw_quad = weighted_kappa(a3, b3, L3, quadratic=True)
    lines.append("## 专家A vs 专家B（有序三分类，加权 κ）")
    lines.append("")
    lines.append(f"- 线性加权 κ **{kw_lin:.3f}**")
    lines.append(f"- 二次加权 κ **{kw_quad:.3f}**")
    lines.append("")
    rep["expert_agreement_weighted"] = {"linear": round(kw_lin, 4), "quadratic": round(kw_quad, 4)}

    if valid:
        av = [a4[i] for i in valid]
        bv = [b4[i] for i in valid]
        jv = [j4[i] for i in valid]
        cons = [(x if x == y else "") for x, y in zip(av, bv)]
        idx = [i for i, c in enumerate(cons) if c]
        if idx:
            block(
                "裁判 vs 专家共识（两人一致的条目，四类）",
                [jv[i] for i in idx],
                [cons[i] for i in idx],
                LABELS4,
            )
        block("裁判 vs 专家A（四类）", jv, av, LABELS4)
        block("裁判 vs 专家B（四类）", jv, bv, LABELS4)

        lines.append("## 加权忠实率对比（忠实=1、部分=0.5、其余=0）")
        lines.append("")
        for name, seq in (("裁判", jv), ("专家A", av), ("专家B", bv)):
            lines.append(f"- {name}: {100 * weighted_rate(seq):.1f}%")
        lines.append("")
        rep["weighted"] = {
            n: (None if weighted_rate(s) is None else round(100 * weighted_rate(s), 1))
            for n, s in (("judge", jv), ("expertA", av), ("expertB", bv))
        }

        cm = defaultdict(Counter)
        for x, y in zip(jv, av):
            cm[y][x] += 1
        lines.append("## 混淆矩阵（行=专家A 判定，列=裁判判定）")
        lines.append("")
        lines.append("| 专家A \\ 裁判 | " + " | ".join(LABELS4) + " |")
        lines.append("|---" * (len(LABELS4) + 1) + "|")
        for lab in LABELS4:
            lines.append(f"| {lab} | " + " | ".join(str(cm[lab][c]) for c in LABELS4) + " |")
        lines.append("")

        strat = defaultdict(lambda: [[], []])
        for i, k in enumerate(both):
            if i not in valid:
                continue
            key = (KEY[k]["config"], KEY[k]["kind"])
            strat[key][0].append(j4[i])
            strat[key][1].append(a4[i])
        lines.append("## 分层（裁判 vs 专家A）")
        lines.append("")
        for key in sorted(strat):
            js, eas = strat[key]
            if not js:
                continue
            ag = sum(1 for x, y in zip(js, eas) if x == y) / len(js)
            k = cohen_kappa(js, eas, LABELS4)
            lines.append(f"- {key[0]} / {key[1]}: n={len(js)}，一致率 {100 * ag:.1f}%，κ={k:.3f}")

    md = "\n".join(lines)
    (pack / "human_eval_report.md").write_text(md, encoding="utf-8")
    (pack / "human_eval_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("\n" + md)
    print(f"\n已写 {pack / 'human_eval_report.md'} 与 .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
