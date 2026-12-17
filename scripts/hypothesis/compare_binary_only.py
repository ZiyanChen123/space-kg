"""Compare Hypergraph PPR, Binary-only KG PPR and Text RAG arms."""
from __future__ import annotations

import os

import glob
import json
import statistics
from pathlib import Path

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("novelty", "relevance", "significance", "verifiability")
OUT = ROOT / "runs/20261217_hypothesis_graph_binary_only/COMPARISON_BINARY_ONLY.json"

ARMS = {
    "hyper": "runs/20261215_hypothesis_graph_v41/*/*.verify.json",
    "binary_only": "runs/20261217_hypothesis_graph_binary_only/*/*.verify.json",
    "rag": "runs/20261215_hypothesis_rag_v41/*/*.verify.json",
}

def load(pattern: str) -> dict[str, list[dict]]:
    by_branch: dict[str, list[dict]] = {}
    for p in sorted(glob.glob(str(ROOT / pattern))):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        branch = Path(p).parent.name
        for h in d["hypotheses"]:
            c = h["critique"]
            rounds = h.get("rounds") or []
            graph_added = sum(len(s.get("graph_units_added") or []) for s in rounds)
            by_branch.setdefault(branch, []).append({
                **{m: c[m]["score"] for m in METRICS},
                "initial": c["overall"], "best": h["best_score"],
                "already": bool(c.get("already_published")),
                "n_units": h.get("units_used") and len(h.get("units_used")) or 0,
                "graph_units_added": graph_added,
                "n_lit": len(h.get("literature") or []),
                "n_rounds": len(rounds),
            })
    return by_branch

def safe_wilcoxon(a: list[float], b: list[float]) -> dict:
    diffs = [x - y for x, y in zip(a, b)]
    if all(abs(d) < 1e-12 for d in diffs):
        return {"n": len(diffs), "stat": None, "p": 1.0, "note": "all ties"}
    try:
        res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return {"n": len(diffs), "stat": float(res.statistic), "p": float(res.pvalue), "note": ""}
    except Exception as exc:  # noqa: BLE001
        return {"n": len(diffs), "stat": None, "p": None, "note": str(exc)}

def main() -> None:
    arms = {k: load(p) for k, p in ARMS.items()}
    branches = sorted(set.intersection(*(set(v) for v in arms.values())))
    print(f"branches common: {len(branches)}  {branches}")
    for k, v in arms.items():
        print(f"  {k}: branches={len(v)} n_hyp={sum(len(x) for x in v.values())}")

    rows = {k: [h for b in branches for h in v.get(b, [])] for k, v in arms.items()}

    summary: dict = {"branches": branches, "n": {k: len(v) for k, v in rows.items()},
                     "arms": {}, "branch_best": {}, "tests": {}}

    print("\n=== 各臂均值（24 条/臂） ===")
    hdr = f"{'arm':12s}" + "".join(f"{m:>14s}" for m in METRICS) + f"{'initial':>9s}{'best':>8s}{'pub':>6s}{'units':>7s}{'gadd':>7s}"
    print(hdr)
    for k, r in rows.items():
        rec = {
            "metrics": {m: round(statistics.mean([h[m] for h in r]), 4) for m in METRICS},
            "initial": round(statistics.mean([h["initial"] for h in r]), 4),
            "best": round(statistics.mean([h["best"] for h in r]), 4),
            "already_published": sum(h["already"] for h in r),
            "n_hypotheses": len(r),
            "mean_units_cited": round(statistics.mean([h["n_units"] for h in r]), 2),
            "mean_graph_units_added": round(statistics.mean([h["graph_units_added"] for h in r]), 2),
            "mean_literature": round(statistics.mean([h["n_lit"] for h in r]), 2),
            "best_sd": round(statistics.stdev([h["best"] for h in r]), 4),
        }
        summary["arms"][k] = rec
        print(f"{k:12s}" + "".join(f"{rec['metrics'][m]:>14.2f}" for m in METRICS)
              + f"{rec['initial']:>9.2f}{rec['best']:>8.2f}{rec['already_published']:>6d}"
              + f"{rec['mean_units_cited']:>7.1f}{rec['mean_graph_units_added']:>7.1f}")

    print("\n=== 分方向 best 均值 ===")
    print(f"{'branch':12s}" + "".join(f"{k:>14s}" for k in ("hyper", "binary_only", "rag")))
    for b in branches:
        vals = {k: statistics.mean([h["best"] for h in arms[k][b]]) for k in arms}
        summary["branch_best"][b] = {k: round(v, 3) for k, v in vals.items()}
        print(f"{b:12s}" + "".join(f"{vals[k]:>14.2f}" for k in ("hyper", "binary_only", "rag")))

    def compare(a_name: str, b_name: str) -> dict:
        a, b = rows[a_name], rows[b_name]
        # 分支层级（n=8）：每个方向取 3 条均值
        ab = [statistics.mean([h["best"] for h in arms[a_name][br]]) for br in branches]
        bb = [statistics.mean([h["best"] for h in arms[b_name][br]]) for br in branches]
        branch_stats = {
            "best_mean_diff": round(statistics.mean(ab) - statistics.mean(bb), 4),
            "a_wins": sum(1 for x, y in zip(ab, bb) if x > y),
            "b_wins": sum(1 for x, y in zip(ab, bb) if y > x),
            "ties": sum(1 for x, y in zip(ab, bb) if abs(x - y) < 1e-9),
            "wilcoxon_best": safe_wilcoxon(ab, bb),
            "wilcoxon_metrics": {m: safe_wilcoxon(
                [statistics.mean([h[m] for h in arms[a_name][br]]) for br in branches],
                [statistics.mean([h[m] for h in arms[b_name][br]]) for br in branches])
                for m in METRICS},
        }
        # 假说层级（n=24，按分支内序号配对）
        a_h = [h for br in branches for h in arms[a_name][br]]
        b_h = [h for br in branches for h in arms[b_name][br]]
        hyp_stats = {
            "best_mean_diff": round(statistics.mean([h["best"] for h in a_h])
                                    - statistics.mean([h["best"] for h in b_h]), 4),
            "a_wins": sum(1 for x, y in zip(a_h, b_h) if x["best"] > y["best"]),
            "b_wins": sum(1 for x, y in zip(a_h, b_h) if y["best"] > x["best"]),
            "ties": sum(1 for x, y in zip(a_h, b_h) if x["best"] == y["best"]),
            "wilcoxon_best": safe_wilcoxon([h["best"] for h in a_h], [h["best"] for h in b_h]),
            "wilcoxon_metrics": {m: safe_wilcoxon([h[m] for h in a_h], [h[m] for h in b_h])
                                 for m in METRICS},
        }
        return {"branch_level": branch_stats, "hypothesis_level": hyp_stats}

    for pair in (("hyper", "binary_only"), ("binary_only", "rag"), ("hyper", "rag")):
        key = f"{pair[0]}_vs_{pair[1]}"
        summary["tests"][key] = compare(*pair)
        t = summary["tests"][key]
        print(f"\n=== {key} ===")
        for lvl in ("branch_level", "hypothesis_level"):
            s = t[lvl]
            print(f"  [{lvl}] best diff={s['best_mean_diff']:+.2f}  "
                  f"win/loss/tie={s['a_wins']}/{s['b_wins']}/{s['ties']}  "
                  f"wilcoxon best p={s['wilcoxon_best']['p']:.4f}")
            print("    metrics p: " + "  ".join(
                f"{m}={s['wilcoxon_metrics'][m]['p']:.4f}" for m in METRICS))

    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")

if __name__ == "__main__":
    main()
