"""Structural analyses used for the revision (no LLM calls).

Outputs JSON with:
  - hyperedge composition stats for a set of graphs
  - structural (exact-match) duplicate / relation-multiplicity rates
  - size-matched subsampling of the duplicate rate
  - per-paper paired duplicate rates vs the full system
"""
import collections
import glob
import json
import os
import random
import sys

BASE = os.path.expanduser("~/space_kg")


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def norm_rel(r):
    return (r.get("relation") or "").strip().lower().replace(" ", "_")


def rel_key(r):
    return (str(r.get("head", "")).strip().lower(), str(r.get("tail", "")).strip().lower(), norm_rel(r))


def struct_stats(rels):
    exact = collections.Counter(rel_key(r) for r in rels)
    dup = sum(c - 1 for c in exact.values() if c > 1)
    pair_labels = collections.defaultdict(set)
    pair_count = collections.Counter()
    for r in rels:
        k = (str(r.get("head", "")).strip().lower(), str(r.get("tail", "")).strip().lower())
        pair_labels[k].add(norm_rel(r))
        pair_count[k] += 1
    multi = sum(1 for v in pair_labels.values() if len(v) > 1)
    return {
        "n_relations": len(rels),
        "exact_dup": dup,
        "exact_dup_rate": dup / len(rels) if rels else 0.0,
        "pairs": len(pair_count),
        "pairs_multi_label": multi,
        "multi_label_rate": multi / len(pair_count) if pair_count else 0.0,
    }


def hy_stats(d):
    hes = d.get("hyperedges", [])
    rels = d.get("binary_relations", [])
    nodes = d.get("knowledge_nodes", [])
    sizes = collections.Counter(len(h.get("entities") or []) for h in hes)
    in_he = set()
    he_pairs = set()
    for h in hes:
        ents = [str(e) for e in (h.get("entities") or [])]
        in_he.update(ents)
        for i in range(len(ents)):
            for j in range(i + 1, len(ents)):
                he_pairs.add(tuple(sorted((ents[i], ents[j]))))
    bin_pairs = set()
    for r in rels:
        bin_pairs.add(tuple(sorted((str(r.get("head", "")), str(r.get("tail", ""))))))
    only = he_pairs - bin_pairs
    return {
        "n_hyperedge": len(hes),
        "n_entities": len(nodes),
        "size_dist": {str(k): v for k, v in sorted(sizes.items())},
        "share_ge4": sum(v for k, v in sizes.items() if k >= 4) / len(hes) if hes else 0,
        "max_size": max(sizes) if sizes else 0,
        "entities_in_hyperedge": len(in_he),
        "entity_hyperedge_coverage": len(in_he) / len(nodes) if nodes else 0,
        "hyperedge_pairs": len(he_pairs),
        "pairs_only_in_hyperedge": len(only),
        "pair_only_hyperedge_rate": len(only) / len(he_pairs) if he_pairs else 0,
        "binary_pairs": len(bin_pairs),
    }


def examples(d, k=12):
    out = []
    hes = sorted(
        d.get("hyperedges", []),
        key=lambda h: (h.get("confidence") or 0) * (h.get("clarity") or 0) * (h.get("relevance") or 0),
        reverse=True,
    )
    for h in hes[: k * 6]:
        ents = h.get("entities") or []
        types = h.get("entity_types") or []
        if len(ents) < 4:
            continue
        out.append({
            "entities": ents,
            "types": types,
            "description": h.get("description"),
            "evidence": (h.get("evidence_sentence") or "")[:400],
            "conf": h.get("confidence"),
        })
        if len(out) >= k:
            break
    return out


def subsample_dup(rels, n, trials=2000, seed=7):
    rng = random.Random(seed)
    rates = []
    for _ in range(trials):
        s = rng.sample(rels, min(n, len(rels)))
        c = collections.Counter(rel_key(r) for r in s)
        rates.append(sum(v - 1 for v in c.values() if v > 1) / len(s))
    rates.sort()
    mean = sum(rates) / len(rates)
    return {"n": n, "mean": mean, "lo": rates[int(0.025 * len(rates))], "hi": rates[int(0.975 * len(rates))]}


def per_paper(pattern, key="binary_relations"):
    rates = {}
    for p in glob.glob(os.path.join(BASE, "data/final", pattern)):
        try:
            d = load(p)
        except Exception:
            continue
        rels = d.get(key) or []
        if not rels:
            continue
        st = struct_stats(rels)
        rates[os.path.basename(p).rsplit("_", 4)[0]] = (st["exact_dup_rate"], len(rels))
    return rates


def main():
    graphs = {
        "Q8": os.path.join(BASE, "data/final/kg_global_Q8.json"),
        "Q1": os.path.join(BASE, "data/final/kg_global_Q1.json"),
        "KARMA": os.path.join(BASE, "data/final/kg_global_KARMA.json"),
        "KGGEN": os.path.join(BASE, "data/final/kg_global_KGGEN.json"),
        "SINGLE": os.path.join(BASE, "output/baseline_single_agent/kg_global.json"),
    }
    res = {"graphs": {}, "hyper": {}, "examples": {}, "per_paper": {}}
    ref_n = None
    for name, path in graphs.items():
        if not os.path.exists(path):
            continue
        d = load(path)
        rels = d.get("binary_relations") or []
        st = struct_stats(rels)
        st["subsample"] = subsample_dup(rels, 4017)
        res["graphs"][name] = st
        if name == "Q8":
            ref_n = len(rels)
    if ref_n:
        for name in res["graphs"]:
            res["graphs"][name]["subsample_4017"] = subsample_dup(
                load(graphs[name]).get("binary_relations") or [], ref_n
            )
    for name in ("Q8", "Q1"):
        res["hyper"][name] = hy_stats(load(graphs[name]))
    res["examples"]["Q8"] = examples(load(graphs["Q8"]), k=10)
    for name, pat in [
        ("Q8", "*_abl_Q8_agent_kg.json"),
        ("KARMA", "*_abl_karma_kg.json"),
        ("KGGEN", "*_kggen_baseline_kg.json"),
    ]:
        res["per_paper"][name] = per_paper(pat)
    with open(os.path.join(BASE, "output/stats/structural_analysis.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("papers per config:", {k: len(v) for k, v in res["per_paper"].items()})
    for k, v in res["graphs"].items():
        print(k, "n=%d dup=%.3f%% multi=%.3f%% sub=%s" % (
            v["n_relations"], 100 * v["exact_dup_rate"], 100 * v["multi_label_rate"],
            {kk: round(100 * vv, 3) if isinstance(vv, float) else vv for kk, vv in v["subsample_4017"].items()}))


if __name__ == "__main__":
    main()
