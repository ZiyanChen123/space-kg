"""Binary-only KG PPR arm under the matched 2,000-token v5 causal protocol."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
V5 = Path(__file__).resolve().parent
PACK = ROOT / "runs"
OUT = PACK / "binary_only_2k"
ARM_DIR = OUT / "binary_only_2k"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(V5))

import run_causal as v5rc  # noqa: E402
from spacekg.hypothesis.stages import generate as gen_stage  # noqa: E402
from spacekg.hypothesis.graph.subgraph import run_subgraph  # noqa: E402

BUDGET = v5rc.BUDGET  # 2000
BRANCHES = v5rc.BRANCHES
ARM = "binary_only_2k"

# ---------------------------------------------------------------- generate
def stage_generate() -> None:
    ARM_DIR.mkdir(parents=True, exist_ok=True)
    stats_rows = []
    for branch in BRANCHES:
        f = ARM_DIR / f"{branch}.json"
        direction, background, seeds, entities = v5rc.intake(branch)
        if f.exists():
            gen = json.loads(f.read_text(encoding="utf-8"))
            print(f"[{branch}] exists, skip generate", flush=True)
        else:
            t0 = time.time()
            material = run_subgraph(seeds, top_units=200, alpha=0.85,
                                    db=ROOT / "data/graph/frozen/t0_2023.db",
                                    include_hyperedges=False)
            n_total = material["n_units_total"]
            material = v5rc.truncate_token_budget(material, BUDGET)
            kinds = sorted({u["kind"] for u in material["units"]})
            assert kinds == ["binary"], kinds
            gen = gen_stage.run_generate(direction, background, entities, material,
                                         n_hypotheses=3, llm=v5rc.llm(), max_tokens=5000)
            gen["material_tokens"] = v5rc.count_material_tokens(material)
            gen["arm"] = ARM
            gen["branch"] = branch
            gen["n_units_total_ppr"] = n_total
            f.write_text(json.dumps(gen, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{branch}] {gen['n_hypotheses']} hyp  material_tokens="
                  f"{gen['material_tokens']}  n_binary_units={material['n_units_kept']}  "
                  f"{time.time()-t0:.0f}s", flush=True)
        stats_rows.append({
            "branch": branch,
            "material_tokens": gen["material_tokens"],
            "n_binary_units_kept": gen["subgraph"]["n_units_kept"],
            "n_units_total_ppr": gen.get("n_units_total_ppr", gen["subgraph"]["n_units_total"]),
            "kinds": "binary",
            "n_hypotheses": gen["n_hypotheses"],
            "top_unit_ppr": gen["subgraph"]["units"][0]["ppr"] if gen["subgraph"]["units"] else None,
            "last_unit_ppr": gen["subgraph"]["units"][-1]["ppr"] if gen["subgraph"]["units"] else None,
            "seeds": len(gen["subgraph"]["seeds"]),
        })
    with open(OUT / "material_stats.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats_rows[0]))
        w.writeheader()
        w.writerows(stats_rows)
    print("wrote", OUT / "material_stats.csv")

# ---------------------------------------------------------------- eval
def stage_eval() -> None:
    import evaluate as v5ev
    from spacekg.hypothesis_rag.retrieval.rag import RagIndex
    rag = RagIndex()
    rows = []
    for p in sorted(ARM_DIR.glob("*.json")):
        if p.stem.endswith(".critic"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for seq, h in enumerate(d.get("hypotheses") or []):
            text = " ".join(str(h.get(k) or "") for k in ("statement", "mechanism", "prediction"))
            usrc_doc, docs = v5ev.sources(text, rag)
            rows.append({"branch": p.stem, "seq": seq, "index": None, "text": text,
                         "Usrc_doc": round(usrc_doc, 4), "source_docs": docs,
                         "material_tokens": d.get("material_tokens", 0)})
    (OUT / "binary_only_2k_eval.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"eval done: n={len(rows)} mean Usrc_doc="
          f"{statistics.mean(r['Usrc_doc'] for r in rows):.4f}")

# ---------------------------------------------------------------- critic
def stage_critic() -> None:
    from spacekg.hypothesis.stages.verify import critique
    from spacekg.hypothesis_rag.retrieval.rag import RagIndex
    rag = RagIndex()
    for p in sorted(ARM_DIR.glob("*.json")):
        if p.stem.endswith(".critic"):
            continue
        out = p.parent / f"{p.stem}.critic.json"
        if out.exists():
            print(f"[{p.stem}] critic exists, skip", flush=True)
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        crits = []
        for h in d.get("hypotheses") or []:
            text = " ".join(str(h.get(k) or "") for k in ("statement", "mechanism"))
            v = rag.embed(text[:6000])
            v = v / max(float((v * v).sum() ** 0.5), 1e-8)
            sims = (rag.mat / rag._norm) @ v
            top = []
            for j in np.argsort(-sims)[:10]:
                doc = rag.docs[rag.ids[j]]
                top.append(f"[{doc}, {rag.years[rag.ids[j]]}] {rag.texts[rag.ids[j]][:300]}")
            lit = "\n\n".join(top)
            c = critique(v5rc.llm(), d.get("direction", ""), d.get("background", ""), lit, text)
            crits.append({"index": h.get("index"),
                          "scores": {m: c[m]["score"] for m in
                                     ("novelty", "relevance", "significance", "verifiability")},
                          "overall": c["overall"],
                          "already_published": bool(c.get("already_published"))})
        out.write_text(json.dumps(crits, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{p.stem}] critic done ({len(crits)})", flush=True)

# ---------------------------------------------------------------- summary
METRICS = [
    ("Usrc_doc", "eval"),
    ("crit_novelty", "critic"),
    ("crit_relevance", "critic"),
    ("crit_significance", "critic"),
    ("crit_verifiability", "critic"),
    ("crit_overall", "critic"),
]

def _load_arm_eval(arm: str) -> dict:
    if arm == ARM:
        rows = json.loads((OUT / "binary_only_2k_eval.json").read_text(encoding="utf-8"))
        return {(r["branch"], r["seq"]): r for r in rows}
    rows = json.loads((ROOT / "runs" / "v5_causal" / f"{arm}_eval.json").read_text(encoding="utf-8"))
    out, seq = {}, {}
    for r in rows:
        k = (r["branch"], r.get("index"))
        n = seq.get(k, 0)
        seq[k] = n + 1
        out[(r["branch"], n)] = r
    return out

def _load_arm_critic(arm: str) -> dict:
    base = ARM_DIR if arm == ARM else (ROOT / "runs" / "v5_causal" / arm)
    out = {}
    for p in sorted(base.glob("*.critic.json")):
        branch = p.stem.replace(".critic", "")
        d = json.loads(p.read_text(encoding="utf-8"))
        for i, c in enumerate(d):
            out[(branch, i)] = c
    return out

def _val(arm: str, key: tuple, metric: str, src: str, ev: dict, cr: dict) -> float:
    if src == "eval":
        return float(ev[arm][key][metric])
    field = metric.replace("crit_", "")
    c = cr[arm][key]
    return float(c["overall"] if field == "overall" else c["scores"][field])

def _wilcoxon(a: list[float], b: list[float]) -> float:
    from scipy.stats import wilcoxon
    diffs = [x - y for x, y in zip(a, b)]
    if all(abs(d) < 1e-12 for d in diffs):
        return 1.0
    return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)

def _cluster_bootstrap(diffs_by_branch: dict[str, list[float]], n_boot: int = 10000,
                       seed: int = 42) -> tuple[float, float]:
    """Resample the 8 direction clusters with replacement; percentile 95% CI of the mean diff."""
    rng = np.random.default_rng(seed)
    branches = sorted(diffs_by_branch)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(len(branches), size=len(branches), replace=True)
        vals = []
        for idx in pick:
            vals.extend(diffs_by_branch[branches[idx]])
        means.append(statistics.mean(vals))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)

def _cluster_bootstrap_mean(values_by_branch: dict[str, list[float]], n_boot: int = 10000,
                            seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    branches = sorted(values_by_branch)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(len(branches), size=len(branches), replace=True)
        vals = []
        for idx in pick:
            vals.extend(values_by_branch[branches[idx]])
        means.append(statistics.mean(vals))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)

def stage_summary() -> None:
    arms = ["graph", "binary_only_2k", "rag"]
    ev = {a: _load_arm_eval(a) for a in arms}
    cr = {a: _load_arm_critic(a) for a in arms}
    keys = {a: sorted(set(ev[a]) & set(cr[a])) for a in arms}
    print("n per arm:", {a: len(keys[a]) for a in arms})

    # per-branch counts
    branch_counts = {a: {b: sum(1 for k in keys[a] if k[0] == b) for b in BRANCHES} for a in arms}

    # arm means + cluster bootstrap CI (of the arm mean)
    arm_summary = {}
    for a in arms:
        rec = {"n": len(keys[a])}
        for metric, src in METRICS:
            vals = [_val(a, k, metric, src, ev, cr) for k in keys[a]]
            by_b = {b: [_val(a, k, metric, src, ev, cr) for k in keys[a] if k[0] == b]
                    for b in BRANCHES}
            lo, hi = _cluster_bootstrap_mean(by_b)
            rec[metric] = {"mean": round(statistics.mean(vals), 4),
                           "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                           "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
        # already published count (only recorded for the new binary arm; v5 critic files
        # did not store this field, so it is left as None for graph/rag)
        if a == ARM:
            rec["already_published"] = int(sum(bool(cr[a][k].get("already_published"))
                                               for k in keys[a]))
        else:
            rec["already_published"] = None
        rec["branch_n"] = branch_counts[a]
        arm_summary[a] = rec

    # pairwise comparisons
    comparisons = [("graph", "binary_only_2k"), ("binary_only_2k", "rag"), ("graph", "rag")]
    rows = []
    pair_json = {}
    for a, b in comparisons:
        common = sorted(set(keys[a]) & set(keys[b]))
        pair_json[f"{a}_vs_{b}"] = {"n_pairs": len(common), "metrics": {}}
        # branch means per arm
        br_a = {br: [_val(a, k, "Usrc_doc", "eval", ev, cr) for k in common if k[0] == br] for br in BRANCHES}
        for metric, src in METRICS:
            va = [_val(a, k, metric, src, ev, cr) for k in common]
            vb = [_val(b, k, metric, src, ev, cr) for k in common]
            diffs_by_branch = {}
            for br in BRANCHES:
                ks = [k for k in common if k[0] == br]
                if ks:
                    diffs_by_branch[br] = [_val(a, k, metric, src, ev, cr)
                                           - _val(b, k, metric, src, ev, cr) for k in ks]
            lo, hi = _cluster_bootstrap(diffs_by_branch)
            p_pair = _wilcoxon(va, vb)
            pair_rec = {
                "n": len(common),
                "mean_a": round(statistics.mean(va), 4), "mean_b": round(statistics.mean(vb), 4),
                "diff": round(statistics.mean(va) - statistics.mean(vb), 4),
                "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                "wins_a": int(sum(x > y for x, y in zip(va, vb))),
                "wins_b": int(sum(y > x for x, y in zip(va, vb))),
                "ties": int(sum(abs(x - y) < 1e-12 for x, y in zip(va, vb))),
                "wilcoxon_p": round(p_pair, 4),
            }
            pair_json[f"{a}_vs_{b}"]["metrics"][metric] = {"pair_level": pair_rec}
            rows.append({"comparison": f"{a}_vs_{b}", "level": "pair", "metric": metric,
                         **{k: pair_rec[k] for k in ("n", "mean_a", "mean_b", "diff", "ci_low",
                                                     "ci_high", "wins_a", "wins_b", "ties",
                                                     "wilcoxon_p")}})
            # branch level (n=8)
            ba = [statistics.mean([_val(a, k, metric, src, ev, cr) for k in common if k[0] == br])
                  for br in BRANCHES]
            bb = [statistics.mean([_val(b, k, metric, src, ev, cr) for k in common if k[0] == br])
                  for br in BRANCHES]
            diffs_branch = {br: [x - y] for br, x, y in zip(BRANCHES, ba, bb)}
            lo_b, hi_b = _cluster_bootstrap(diffs_branch)
            p_branch = _wilcoxon(ba, bb)
            branch_rec = {
                "n": len(BRANCHES),
                "mean_a": round(statistics.mean(ba), 4), "mean_b": round(statistics.mean(bb), 4),
                "diff": round(statistics.mean(ba) - statistics.mean(bb), 4),
                "ci_low": round(lo_b, 4), "ci_high": round(hi_b, 4),
                "wins_a": int(sum(x > y for x, y in zip(ba, bb))),
                "wins_b": int(sum(y > x for x, y in zip(ba, bb))),
                "ties": int(sum(abs(x - y) < 1e-12 for x, y in zip(ba, bb))),
                "wilcoxon_p": round(p_branch, 4),
            }
            pair_json[f"{a}_vs_{b}"]["metrics"][metric]["branch_level"] = branch_rec
            rows.append({"comparison": f"{a}_vs_{b}", "level": "branch", "metric": metric,
                         **{k: branch_rec[k] for k in ("n", "mean_a", "mean_b", "diff", "ci_low",
                                                       "ci_high", "wins_a", "wins_b", "ties",
                                                       "wilcoxon_p")}})

    # per-branch table (branch means of Usrc_doc and crit_overall)
    branch_table = []
    for br in BRANCHES:
        rec = {"branch": br}
        for a in arms:
            ks = [k for k in keys[a] if k[0] == br]
            rec[f"{a}_Usrc_doc"] = round(statistics.mean(
                [_val(a, k, "Usrc_doc", "eval", ev, cr) for k in ks]), 4)
            rec[f"{a}_crit_overall"] = round(statistics.mean(
                [_val(a, k, "crit_overall", "critic", ev, cr) for k in ks]), 4)
            rec[f"{a}_n"] = len(ks)
        branch_table.append(rec)

    out_json = {"arms": arm_summary, "comparisons": pair_json, "branch_table": branch_table,
                "n_boot": 10000, "bootstrap_seed": 42,
                "protocol": "v5 causal protocol (same intake/prompt/model, 2000-token budget, "
                            "initial generation only); binary arm: include_hyperedges=False"}
    (OUT / "THREE_ARM_SUMMARY.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT / "THREE_ARM_SUMMARY.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["comparison", "level", "metric", "n", "mean_a",
                                           "mean_b", "diff", "ci_low", "ci_high", "wins_a",
                                           "wins_b", "ties", "wilcoxon_p"])
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "branch_table.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(branch_table[0]))
        w.writeheader()
        w.writerows(branch_table)

    # console table
    print("\n=== ARM MEANS (cluster bootstrap 95% CI over 8 branches) ===")
    for a in arms:
        rec = arm_summary[a]
        print(f"{a:16s} n={rec['n']:2d}  Usrc={rec['Usrc_doc']['mean']:.4f} "
              f"[{rec['Usrc_doc']['ci_low']:.4f},{rec['Usrc_doc']['ci_high']:.4f}]  "
              f"overall={rec['crit_overall']['mean']:.2f} "
              f"[{rec['crit_overall']['ci_low']:.2f},{rec['crit_overall']['ci_high']:.2f}]  "
              f"rel={rec['crit_relevance']['mean']:.2f} nov={rec['crit_novelty']['mean']:.2f} "
              f"sig={rec['crit_significance']['mean']:.2f} ver={rec['crit_verifiability']['mean']:.2f}")
    print("\n=== PAIRWISE ===")
    for r in rows:
        print(f"{r['comparison']:26s} {r['level']:6s} {r['metric']:20s} n={r['n']:2d} "
              f"diff={r['diff']:+.4f} CI=[{r['ci_low']:+.4f},{r['ci_high']:+.4f}] "
              f"p={r['wilcoxon_p']:.4f} win {r['wins_a']}/{r['wins_b']}/{r['ties']}")
    print("wrote", OUT / "THREE_ARM_SUMMARY.csv")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "eval", "critic", "summary", "all"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("generate", "all"):
        stage_generate()
    if args.stage in ("eval", "all"):
        stage_eval()
    if args.stage in ("critic", "all"):
        stage_critic()
    if args.stage in ("summary", "all"):
        stage_summary()

if __name__ == "__main__":
    main()
