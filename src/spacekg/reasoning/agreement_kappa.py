#!/usr/bin/env python
"""裁判–人类一致性：Cohen's κ 矩阵、观测一致率与标注模板。"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from spacekg.agents.analysis.statistics import cohen_kappa, kappa_ci

LABELS = ("a", "b", "tie")

def _load_rows(path: Path) -> List[Dict[str, str]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return [dict(row) for row in csv.DictReader(f)]
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def _wide(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """long 格式（id/rater/label）转 wide；已是 wide 的原样返回。"""
    if rows and "rater" in rows[0] and "label" in rows[0]:
        by_id: Dict[str, Dict[str, str]] = {}
        for r in rows:
            by_id.setdefault(str(r["id"]), {})[str(r["rater"])] = str(r["label"])
        return [{"id": k, **v} for k, v in by_id.items()]
    return [{k: str(v) for k, v in r.items()} for r in rows]

def _majority(labels: Sequence[str]) -> Optional[str]:
    labels = [x for x in labels if x in LABELS]
    if not labels:
        return None
    counts = Counter(labels)
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return None
    return top[0][0]

def _apply_sides(rows: List[Dict[str, str]], sides: Dict[str, Dict[str, str]],
                 humans: Sequence[str]) -> None:
    """模板里左右随机过；把人工的 a/b 映射回方法级 a/b。"""
    for row in rows:
        info = sides.get(str(row.get("id")))
        if not info:
            continue
        flipped = str(info.get("flipped", "0")).strip() in ("1", "true", "True")
        if not flipped:
            continue
        for rater in humans:
            value = str(row.get(rater, "")).strip().lower()
            if value == "a":
                row[rater] = "b"
            elif value == "b":
                row[rater] = "a"

def compute_matrix(
    rows: Sequence[Dict[str, Any]],
    humans: Sequence[str],
    model: str,
    sides: Optional[Dict[str, Dict[str, str]]] = None,
    bootstrap: int = 2000,
) -> Dict[str, Any]:
    wide = _wide(rows)
    if sides:
        _apply_sides(wide, sides, humans)

    items = []
    for row in wide:
        h = [str(row.get(k, "")).strip().lower() for k in humans]
        h = [x if x in LABELS else None for x in h]
        if sum(1 for x in h if x) < 2:
            continue
        items.append((row, h))

    pairs: List[Dict[str, Any]] = []
    all_raters = list(humans) + ([model] if model else [])
    for i in range(len(all_raters)):
        for j in range(i + 1, len(all_raters)):
            a_name, b_name = all_raters[i], all_raters[j]
            va, vb = [], []
            for row, _ in items:
                x = str(row.get(a_name, "")).strip().lower()
                y = str(row.get(b_name, "")).strip().lower()
                if x in LABELS and y in LABELS:
                    va.append(x)
                    vb.append(y)
            stats = cohen_kappa(va, vb)
            lo, hi = kappa_ci(va, vb, n_boot=bootstrap)
            stats.update({
                "a": a_name, "b": b_name,
                "kappa_ci95": [None if lo is None else round(lo, 4),
                               None if hi is None else round(hi, 4)],
            })
            pairs.append(stats)

    majority: List[str] = []
    model_labels: List[str] = []
    for row, h in items:
        mv = _majority([x for x in h if x])
        m = str(row.get(model, "")).strip().lower() if model else ""
        if mv and m in LABELS:
            majority.append(mv)
            model_labels.append(m)
    majority_stats = cohen_kappa(model_labels, majority) if majority else {
        "n": 0, "observed_agreement": None, "kappa": None}
    if majority:
        lo, hi = kappa_ci(model_labels, majority, n_boot=bootstrap)
        majority_stats["kappa_ci95"] = [None if lo is None else round(lo, 4),
                                        None if hi is None else round(hi, 4)]
    majority_stats["excluded_no_majority"] = sum(
        1 for _, h in items if _majority([x for x in h if x]) is None)

    def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
        vals = [v for v in values if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    human_pairs = [p for p in pairs if p["a"] in humans and p["b"] in humans]
    model_pairs = [p for p in pairs if model and model in (p["a"], p["b"])
                   and (p["b"] in humans or p["a"] in humans)]
    human_kappas = [p["kappa"] for p in human_pairs]
    model_kappas = [p["kappa"] for p in model_pairs]
    return {
        "n_items": len(items),
        "humans": list(humans),
        "model": model,
        "pairs": pairs,
        "human_mean_kappa": _mean(human_kappas),
        "human_kappa_range": [min(human_kappas), max(human_kappas)]
        if human_kappas else None,
        "model_mean_kappa": _mean(model_kappas),
        "model_vs_majority": majority_stats,
    }

def _markdown(result: Dict[str, Any]) -> str:
    lines = ["| 对比 | 观测一致率 | Cohen's κ | 95% CI |", "|---|---|---|---|"]
    for p in result["pairs"]:
        ci = p.get("kappa_ci95") or [None, None]
        lines.append(
            f"| {p['a']} vs {p['b']} | "
            f"{p['observed_agreement'] if p['observed_agreement'] is not None else '—'} | "
            f"{p['kappa'] if p['kappa'] is not None else '—'} | "
            f"[{ci[0]}, {ci[1]}] |"
        )
    mv = result["model_vs_majority"]
    if mv.get("n"):
        ci = mv.get("kappa_ci95") or [None, None]
        lines.append(
            f"| {result['model']} vs 多数票 | {mv['observed_agreement']} | "
            f"{mv['kappa']} | [{ci[0]}, {ci[1]}] |"
        )
    return "\n".join(lines)

def run_template(args: argparse.Namespace) -> int:
    def load(path: str) -> Dict[str, Dict[str, Any]]:
        out = {}
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    out[str(row.get("id"))] = row
        return out

    a_rows, b_rows = load(args.a), load(args.b)
    ids = [q for q in a_rows if q in b_rows]
    if args.limit:
        ids = ids[: args.limit]
    rng = random.Random(args.seed)
    if args.sample:
        if args.sample > len(ids):
            raise SystemExit(
                f"[fail] --sample {args.sample} 超过可用题数 {len(ids)}"
            )
        ids = sorted(rng.sample(ids, args.sample))
    if not ids:
        raise SystemExit("[fail] 两份 JSONL 没有共同的 id")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sides_path = Path(args.sides_out) if args.sides_out else None
    sides = []
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "flipped", "question", "answer_a", "answer_b"]
                        + [f"ann{i}" for i in range(1, args.raters + 1)])
        for qid in ids:
            a, b = a_rows[qid], b_rows[qid]
            flipped = 1 if args.randomize and rng.random() < 0.5 else 0
            left, right = (b, a) if flipped else (a, b)
            writer.writerow([
                qid, flipped,
                str(a.get("question") or b.get("question") or ""),
                str(left.get("answer") or ""),
                str(right.get("answer") or ""),
            ] + [""] * args.raters)
            sides.append({"id": qid, "flipped": flipped})
    if sides_path:
        sides_path.parent.mkdir(parents=True, exist_ok=True)
        sides_path.write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in sides) + "\n",
            encoding="utf-8",
        )
    print(f"wrote {out} ({len(ids)} pairs) and {sides_path}")
    return 0

def run_matrix(args: argparse.Namespace) -> int:
    rows = _wide(_load_rows(Path(args.ratings)))
    if args.merge_pairwise:
        judge = {}
        with Path(args.merge_pairwise).open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    judge[str(r.get("id"))] = str(r.get("final"))
        for row in rows:
            if str(row.get("id")) in judge:
                row[args.model] = judge[str(row["id"])]
    if args.sides:
        sides = {str(r["id"]): r for r in _load_rows(Path(args.sides))}
    else:
        sides = None
    humans = [h.strip() for h in args.humans.split(",") if h.strip()]
    result = compute_matrix(rows, humans, args.model, sides, args.bootstrap)
    result["ratings"] = str(Path(args.ratings))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kappa.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    table = _markdown(result)
    (out_dir / "kappa_table.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\nhuman mean κ={result['human_mean_kappa']} "
          f"range={result['human_kappa_range']}; "
          f"model mean κ={result['model_mean_kappa']}; "
          f"model vs majority κ={result['model_vs_majority'].get('kappa')}")
    return 0

def selftest() -> int:
    problems = []
    rows = [
        {"id": f"Q{i}", "ann1": "a", "ann2": "a", "ann3": "a", "judge": "a"}
        for i in range(10)
    ]
    result = compute_matrix(rows, ["ann1", "ann2", "ann3"], "judge", None, 200)
    if result["human_mean_kappa"] != 1.0:
        problems.append(f"人-人 κ 应为 1：{result['human_mean_kappa']}")
    if result["model_vs_majority"]["kappa"] != 1.0:
        problems.append(f"裁判-多数票 κ 应为 1：{result['model_vs_majority']}")

    rows = [
        {"id": "Q1", "ann1": "a", "ann2": "a", "ann3": "b", "judge": "a"},
        {"id": "Q2", "ann1": "a", "ann2": "b", "ann3": "b", "judge": "b"},
        {"id": "Q3", "ann1": "b", "ann2": "b", "ann3": "b", "judge": "tie"},
        {"id": "Q4", "ann1": "a", "ann2": "a", "ann3": "a", "judge": "a"},
    ]
    result = compute_matrix(rows, ["ann1", "ann2", "ann3"], "judge", None, 200)
    if not (0.0 <= result["human_mean_kappa"] < 1.0):
        problems.append(f"人-人 κ 应在 [0,1)：{result['human_mean_kappa']}")
    if result["model_vs_majority"]["n"] != 4:
        problems.append(f"多数票样本数错误：{result['model_vs_majority']}")

    rows = [
        {"id": "Q1", "ann1": "a", "ann2": "b", "ann3": "tie", "judge": "a"},
        {"id": "Q2", "ann1": "a", "ann2": "a", "ann3": "b", "judge": "a"},
    ]
    result = compute_matrix(rows, ["ann1", "ann2", "ann3"], "judge", None, 100)
    if result["model_vs_majority"]["excluded_no_majority"] != 1:
        problems.append(f"平票未排除：{result['model_vs_majority']}")

    rows = [{"id": "Q1", "ann1": "a", "ann2": "a", "ann3": "a", "judge": "b"}]
    result = compute_matrix(rows, ["ann1", "ann2", "ann3"], "judge",
                            {"Q1": {"id": "Q1", "flipped": "1"}}, 50)
    if result["model_vs_majority"].get("kappa") != 1.0:
        problems.append(f"翻转映射错误：{result['model_vs_majority']}")

    if problems:
        for item in problems:
            print(f"[FAIL] {item}")
        return 1
    print("[ok] κ 矩阵、多数票、平票排除、左右翻转全部通过")
    return 0

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="裁判-人类一致性（Cohen's κ）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("template", help="生成盲标 CSV（左右随机）")
    pt.add_argument("--a", required=True)
    pt.add_argument("--b", required=True)
    pt.add_argument("--raters", type=int, default=3)
    pt.add_argument("--limit", type=int, default=0,
                    help="按 id 顺序前缀截断（调试用；要随机抽样用 --sample）")
    pt.add_argument("--sample", type=int, default=0,
                    help="按 --seed 随机抽 N 组（论文抽 50 组人工标注用这个）")
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--no-randomize", dest="randomize", action="store_false")
    pt.set_defaults(randomize=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--sides-out", default=None)
    pt.set_defaults(func=run_template)

    pm = sub.add_parser("matrix", help="计算 κ 矩阵")
    pm.add_argument("--ratings", required=True, help="wide JSONL/CSV（id + 各标注者/裁判列）")
    pm.add_argument("--merge-pairwise", default=None,
                    help="pairwise_judge 的 pairwise.jsonl，取 final 作为裁判列")
    pm.add_argument("--model", default="judge")
    pm.add_argument("--humans", default="ann1,ann2,ann3")
    pm.add_argument("--sides", default=None, help="template 输出的 sides.jsonl")
    pm.add_argument("--bootstrap", type=int, default=2000)
    pm.add_argument("--out", required=True)
    pm.set_defaults(func=run_matrix)

    ps = sub.add_parser("selftest", help="不联网自检")
    ps.set_defaults(func=lambda _a: selftest())
    return ap

def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
