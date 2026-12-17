"""Independent <=2023 Leiden topic snapshot from the frozen t0 knowledge graph."""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import graspologic_native as gn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

SEED = 0xDEADBEEF
RESOLUTION = 1.0
RANDOMNESS = 0.001
USE_MODULARITY = True
ITERATIONS = 1
SPAN, STEP, FLOOR, MCS = 3, 2, 50, 1000
BRANCHES = ["sans", "immune", "bone", "cardio", "hematology", "microbiome", "muscle", "radiation"]
WINDOWS = [(s, s + SPAN - 1, "paper_step2") for s in range(2008, 2021, STEP)]
WINDOWS.append((2021, 2023, "cutoff_aligned_frontier"))

# ------------------------------------------------------------------ Leiden helpers
def load_years(path: Path) -> dict[str, int]:
    years: dict[str, int] = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = (row.get("year") or "").strip()
            if raw.isdigit():
                years[(row.get("doi") or "").strip().lower()] = int(raw)
    return years

def min_year(record: dict, years: dict[str, int]) -> int | None:
    found = []
    for source in record.get("source_files") or []:
        y = years.get((source.get("paper_id") or "").strip().lower())
        if y:
            found.append(y)
    return min(found) if found else None

def largest_component(pair_weight: dict[tuple[str, str], float]) -> set[str]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        root = x
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(x, x) != x:
            parent[x], x = root, parent[x]
        return root

    for a, b in pair_weight:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict[str, list[str]] = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)
    return set(max(groups.values(), key=len)) if groups else set()

def run_leiden(edge_list: list[tuple[str, str, float]], max_cluster_size: int):
    return gn.hierarchical_leiden(
        edges=edge_list,
        starting_communities=None,
        resolution=RESOLUTION,
        randomness=RANDOMNESS,
        use_modularity=USE_MODULARITY,
        iterations=ITERATIONS,
        max_cluster_size=max_cluster_size,
        seed=SEED,
    )

def partition(results, final: bool = True) -> dict[str, int]:
    if final:
        return {e.node: e.cluster for e in results if e.is_final_cluster}
    return {e.node: e.cluster for e in results if e.level == 0}

def incidence_partition(window: list[dict], mcs: int):
    """Leiden on the entity<->unit bipartite incidence graph."""
    pair: dict[tuple[str, str], float] = {}
    for index, u in enumerate(window):
        unit = f"u{index}"
        for member in u["members"]:
            pair[(member, unit)] = 1.0
    lcc = largest_component(pair)
    edges = sorted((a, b, 1.0) for (a, b) in pair if a in lcc and b in lcc)
    membership = partition(run_leiden(edges, mcs), final=True)
    entities = {node: c for node, c in membership.items()
                if not node.startswith("u") or node.startswith("ent_")}
    units = {int(node[1:]): c for node, c in membership.items()
             if node.startswith("u") and not node.startswith("unit_")}
    return entities, units

def projection_stats(window: list[dict], mcs: int, min_size: int) -> dict:
    """Sensitivity: pairwise entity projection (clique expansion of hyperedges)."""
    pair_weight: dict[tuple[str, str], int] = defaultdict(int)
    nodes: set[str] = set()
    for u in window:
        members = u["members"]
        nodes.update(members)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                pair_weight[(a, b) if a < b else (b, a)] += 1
    if not pair_weight:
        return {"units": len(window), "nodes": len(nodes), "lcc_nodes": 0, "edges": 0,
                "communities": 0, "kept": 0, "coverage": 0.0, "max_size": 0,
                "median_size": 0, "kept_median": 0}
    lcc = largest_component(pair_weight)
    edges = sorted((a, b, float(w)) for (a, b), w in pair_weight.items()
                   if a in lcc and b in lcc)
    membership = partition(run_leiden(edges, mcs), final=True)
    counts = Counter(membership.values())
    sizes = sorted(counts.values(), reverse=True)
    kept = [s for s in sizes if s >= min_size]
    return {
        "units": len(window), "nodes": len(nodes), "lcc_nodes": len(lcc),
        "edges": len(edges), "communities": len(sizes), "kept": len(kept),
        "coverage": round(sum(kept) / len(membership), 4) if membership else 0.0,
        "max_size": sizes[0] if sizes else 0,
        "median_size": statistics.median(sizes) if sizes else 0,
        "kept_median": statistics.median(kept) if kept else 0,
    }

# ------------------------------------------------------------------ data loading
def load_t0_units(db: Path, resolved: Path, years: dict[str, int]):
    from spacekg.hypothesis.graph.loader import KnowledgeGraph
    kg = KnowledgeGraph.from_frozen_db(db, include_hyperedges=True)
    entities = {eid: {"name": e.name, "type": e.type or "Unknown"}
                for eid, e in kg.entities.items()}
    rels = list(kg.binary.values())
    hyps = list(kg.hyper.values())
    rel_ids = {r.id for r in rels}
    hyp_ids = {h.id for h in hyps}
    rel_year, hyp_year = {}, {}
    with open(resolved / "relations.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("id") in rel_ids:
                y = min_year(r, years)
                if y is not None:
                    rel_year[r["id"]] = y
    with open(resolved / "hyperedges.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("id") in hyp_ids:
                y = min_year(r, years)
                if y is not None:
                    hyp_year[r["id"]] = y

    units, skipped = [], Counter()
    for r in rels:
        y = rel_year.get(r.id)
        head, tail = r.head_id, r.tail_id
        if y is None:
            skipped["relation_no_year"] += 1
            continue
        if not head or not tail or head == tail or head not in entities or tail not in entities:
            skipped["relation_degenerate"] += 1
            continue
        if y > 2023:
            skipped["relation_after_2023"] += 1
            continue
        units.append({"unit_id": r.id, "kind": "binary", "year": y,
                      "members": [head, tail], "description": r.statement})
    for h in hyps:
        y = hyp_year.get(h.id)
        mem = [e for e in h.entity_ids if e in entities]
        if y is None:
            skipped["hyperedge_no_year"] += 1
            continue
        if len(mem) < 2:
            skipped["hyperedge_degenerate"] += 1
            continue
        if y > 2023:
            skipped["hyperedge_after_2023"] += 1
            continue
        units.append({"unit_id": h.id, "kind": "hyperedge", "year": y,
                      "members": mem, "description": h.description or ""})
    return entities, units, skipped

def communities_incidence(window: list[dict], entities: dict):
    entity_membership, unit_membership = incidence_partition(window, MCS)
    degree: dict[str, int] = defaultdict(int)
    for idx, u in enumerate(window):
        cluster = unit_membership.get(idx)
        if cluster is None:
            continue
        for m in u["members"]:
            if entity_membership.get(m) == cluster:
                degree[m] += 1
    entity_by_cluster: dict[int, list[str]] = defaultdict(list)
    for eid, cluster in entity_membership.items():
        entity_by_cluster[cluster].append(eid)
    sizes = sorted((len(v) for v in entity_by_cluster.values()), reverse=True)
    kept_clusters = sorted(((c, v) for c, v in entity_by_cluster.items() if len(v) >= FLOOR),
                           key=lambda kv: (-len(kv[1]), kv[0]))
    kept = []
    for rank, (cluster, members) in enumerate(kept_clusters, 1):
        members_sorted = sorted(members, key=lambda n: (-degree.get(n, 0), n))
        kept.append({
            "rank": rank, "cluster": cluster, "members": members_sorted,
            "size": len(members_sorted),
            "core": [(n, entities.get(n, {}).get("name", n),
                      entities.get(n, {}).get("type", "Unknown"), degree.get(n, 0))
                     for n in members_sorted[:10]],
        })
    summary = {
        "units": len(window),
        "nodes": len(entity_membership),
        "edges": sum(len(u["members"]) for u in window),
        "communities": len(sizes),
        "kept": len(kept),
        "coverage": round(sum(len(c["members"]) for c in kept) / max(1, len(entity_membership)), 4),
        "max_size": sizes[0] if sizes else 0,
        "median_size": sorted(sizes)[len(sizes) // 2] if sizes else 0,
        "kept_median": sorted(len(c["members"]) for c in kept)[len(kept) // 2] if kept else 0,
    }
    return summary, kept, set(entity_membership)

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=ROOT / "data/graph/frozen/t0_2023.db")
    ap.add_argument("--resolved", type=Path,
                    default=ROOT / "data/graph/resolved/full_main_pruned.resolved")
    ap.add_argument("--papers", type=Path,
                    default=ROOT / "results/paper_tables/papers_1835.csv")
    ap.add_argument("--temporal", type=Path, default=ROOT / "runs/temporal")
    ap.add_argument("--full-windows", type=Path,
                    default=ROOT / "results/paper_tables/gpt_lineage_package/windows.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/t0_leiden_snapshot")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    years = load_years(args.papers)
    entities, units, skipped = load_t0_units(args.db, args.resolved, years)
    print(f"t0_2023 units: {len(units)} (skipped={dict(skipped)})", flush=True)

    full_counts = {}
    if args.full_windows.exists():
        with open(args.full_windows, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                full_counts[row["window"]] = int(row["communities"])

    rows, proj_rows, comm_rows, core_json = [], [], [], []
    prev_entities = None
    window_kept = {}
    for start, stop, grid in WINDOWS:
        label = f"{start}-{stop}"
        window = [u for u in units if start <= u["year"] <= stop]
        summary, kept, cur_entities = communities_incidence(window, entities)
        shared = len(cur_entities & prev_entities) if prev_entities is not None else 0
        prev_entities = cur_entities
        window_kept[label] = kept
        full_ge50 = full_counts.get(label, "")
        rows.append({
            "window": label, "start": start, "stop": stop, "grid": grid,
            "method": "bipartite_incidence",
            "units": summary["units"], "entity_nodes_in_lcc": summary["nodes"],
            "unit_entity_edges": summary["edges"], "communities_all": summary["communities"],
            "communities_ge_50": summary["kept"],
            "coverage_of_entity_nodes": summary["coverage"],
            "max_size": summary["max_size"], "median_size": summary["median_size"],
            "kept_median_size": summary["kept_median"], "shared_entities_with_prev": shared,
            "full_graph_communities_ge_50": full_ge50,
            "diff_vs_full_graph": (summary["kept"] - full_ge50) if full_ge50 != "" else "",
        })
        print(f"[incidence] {label}: units={summary['units']} comms={summary['communities']} "
              f"kept>=50={summary['kept']} max={summary['max_size']} full_graph={full_ge50}",
              flush=True)
        for c in kept:
            cid = f"{label}#{c['rank']}"
            comm_rows.append({
                "community_id": cid, "window": label, "rank": c["rank"], "size": c["size"],
                "core_entities": "; ".join(x[1] for x in c["core"]),
                "core_entity_ids": "; ".join(x[0] for x in c["core"]),
                "core_entity_degrees": "; ".join(str(x[3]) for x in c["core"]),
            })
            core_json.append({
                "community_id": cid, "window": label, "rank": c["rank"], "size": c["size"],
                "core_entities": [{"entity_id": x[0], "name": x[1], "type": x[2],
                                   "degree_in_community": x[3]} for x in c["core"]],
                "n_units_in_window": summary["units"],
            })
        s2 = projection_stats(window, MCS, FLOOR)
        proj_rows.append({
            "window": label, "start": start, "stop": stop, "grid": grid,
            "method": "pairwise_projection",
            "units": s2["units"], "entity_nodes": s2["nodes"], "lcc_nodes": s2["lcc_nodes"],
            "edges": s2["edges"], "communities_all": s2["communities"],
            "communities_ge_50": s2["kept"], "coverage_of_entity_nodes": s2["coverage"],
            "max_size": s2["max_size"], "median_size": s2["median_size"],
            "kept_median_size": s2["kept_median"],
            "full_graph_communities_ge_50": full_ge50,
            "diff_vs_full_graph": (s2["kept"] - full_ge50) if full_ge50 != "" else "",
        })
        print(f"[projection] {label}: kept>=50={s2['kept']} max={s2['max_size']}", flush=True)

    write_csv(args.out / "t0_leiden_summary.csv", rows)
    write_csv(args.out / "t0_leiden_summary_projection_sensitivity.csv", proj_rows)
    write_csv(args.out / "t0_leiden_communities.csv", comm_rows)
    (args.out / "t0_leiden_core_entities.json").write_text(
        json.dumps(core_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- frontier coverage (requires runs/temporal/<branch>/intake.json) ----
    coverage_rows, summary_rows = [], []
    for branch in BRANCHES:
        intake = args.temporal / branch / "intake.json"
        if not intake.exists():
            continue
        rec = json.loads(intake.read_text(encoding="utf-8"))
        shown = (rec.get("graph") or {}).get("shown") or []
        seeds = []
        for n in rec.get("entity_numbers") or []:
            if 1 <= int(n) <= len(shown):
                node = shown[int(n) - 1]
                seeds.append((node["entity_id"], node.get("name") or node["entity_id"],
                              node.get("type") or "Unknown"))
        seed_ids = {s[0] for s in seeds}
        best = {"window": "", "community_id": "", "overlap": 0, "frac": 0.0}
        any_window_match, covered_le2023, covered_2123 = [], set(), set()
        n_comm_le2023 = n_comm_2123 = 0
        for label, kept in window_kept.items():
            for c in kept:
                hit = seed_ids & set(c["members"])
                if not hit:
                    continue
                hit_names = [s[1] for s in seeds if s[0] in hit]
                frac = round(len(hit) / max(1, len(seeds)), 4)
                coverage_rows.append({
                    "branch": branch, "window": label,
                    "community_id": f"{label}#{c['rank']}", "community_size": c["size"],
                    "n_seeds_total": len(seeds), "n_seeds_matched": len(hit),
                    "frac_seeds_matched": frac, "matched_seed_names": "; ".join(hit_names),
                    "community_core_entities": "; ".join(x[1] for x in c["core"][:5]),
                })
                any_window_match.append(label)
                covered_le2023 |= hit
                n_comm_le2023 += 1
                if label == "2021-2023":
                    covered_2123 |= hit
                    n_comm_2123 += 1
                if (len(hit), frac) > (best["overlap"], best["frac"]):
                    best = {"window": label, "community_id": f"{label}#{c['rank']}",
                            "overlap": len(hit), "frac": frac}
        summary_rows.append({
            "branch": branch, "direction": (rec.get("direction") or "")[:120],
            "n_seed_entities": len(seeds),
            "seeds_in_t0_2023_entities": sum(1 for s in seeds if s[0] in entities),
            "windows_with_seed_match": len(set(any_window_match)),
            "windows_list": "; ".join(sorted(set(any_window_match),
                                             key=lambda w: int(w.split("-")[0]))),
            "best_window": best["window"], "best_community_id": best["community_id"],
            "best_seed_overlap": best["overlap"], "best_seed_overlap_frac": best["frac"],
            "distinct_seeds_covered_le2023": len(covered_le2023),
            "frac_seeds_covered_le2023": round(len(covered_le2023) / max(1, len(seeds)), 4),
            "n_communities_with_seed_le2023": n_comm_le2023,
            "distinct_seeds_covered_2021_2023": len(covered_2123),
            "frac_seeds_covered_2021_2023": round(len(covered_2123) / max(1, len(seeds)), 4),
            "n_communities_with_seed_2021_2023": n_comm_2123,
            "present_in_le_2023_snapshot": "yes" if best["overlap"] > 0 else "no",
        })
        print(f"[frontier] {branch}: seeds={len(seeds)} best={best}", flush=True)
    write_csv(args.out / "t0_frontier_coverage.csv", coverage_rows)
    write_csv(args.out / "t0_frontier_coverage_summary.csv", summary_rows)

    meta = {
        "source_db": str(args.db), "source_db_counts": {"entities": len(entities)},
        "units_used": len(units), "units_skipped": dict(skipped),
        "window_params": {"span": SPAN, "step": STEP, "floor": FLOOR, "mcs": MCS,
                          "resolution": RESOLUTION, "seed": hex(SEED),
                          "randomness": RANDOMNESS, "iterations": ITERATIONS,
                          "use_modularity": USE_MODULARITY},
        "windows": [f"{a}-{b} ({g})" for a, b, g in WINDOWS],
    }
    (args.out / "t0_leiden_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print("done")

if __name__ == "__main__":
    main()
