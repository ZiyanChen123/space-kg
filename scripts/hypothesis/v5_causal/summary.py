"""v5 最终汇总：多样性 + 切题度 + critic 质量，一体化护栏判定。

配对键 = (branch, 假说在分支内的序号)。generate 产物无 index 字段，用列表序号。
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from scipy import stats

OUT = Path(__file__).resolve().parents[3] / "runs" / "v5_causal"
def load_eval(arm):
    key = lambda x: (x["branch"], x["_seq"])
    rows = json.loads((OUT / f"{arm}_eval.json").read_text(encoding="utf-8"))
    seq = {}
    out = {}
    for x in rows:
        k = (x["branch"], x.get("index"))
        n = seq.get(k, 0)
        seq[k] = n + 1
        x["_seq"] = n
        out[(x["branch"], n)] = x
    return out


def load_critic(arm):
    out = {}
    for p in sorted((OUT / arm).glob("*.critic.json")):
        branch = p.stem.replace(".critic", "")
        d = json.loads(p.read_text(encoding="utf-8"))
        for i, c in enumerate(d):
            out[(branch, i)] = c
    return out


def main():
    ge, re_ = load_eval("graph"), load_eval("rag")
    gc, rc = load_critic("graph"), load_critic("rag")
    common = sorted(set(ge) & set(re_) & set(gc) & set(rc))
    print(f"paired n={len(common)}")

    keys = [("Usrc_doc", "eval"), ("crit_relevance", "critic"),
            ("crit_novelty", "critic"), ("crit_overall", "critic")]
    summary = {}
    for k, src in keys:
        ga, rb = [], []
        for kk in common:
            if src == "eval":
                a, b = ge[kk][k], re_[kk][k]
            else:
                field = k.replace("crit_", "")
                a = gc[kk]["scores"][field] if field != "overall" else gc[kk]["overall"]
                b = rc[kk]["scores"][field] if field != "overall" else rc[kk]["overall"]
            ga.append(a)
            rb.append(b)
        w_p = float(stats.wilcoxon(ga, rb, zero_method="wilcox").pvalue)
        wins = sum(a > b for a, b in zip(ga, rb))
        summary[k] = {"graph": statistics.mean(ga), "rag": statistics.mean(rb),
                      "diff": statistics.mean(ga) - statistics.mean(rb),
                      "wilcoxon_p": w_p, "wins": f"{wins}/{len(ga)}"}
        print(f"{k:16s} graph={statistics.mean(ga):.4f} rag={statistics.mean(rb):.4f} "
              f"diff={summary[k]['diff']:+.4f} p={w_p:.4f} wins={wins}/{len(ga)}")

    (OUT / "FINAL_SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    gate = {
        "diversity_graph_higher_sig": bool(summary["Usrc_doc"]["wilcoxon_p"] < 0.05
                                           and summary["Usrc_doc"]["diff"] > 0),
        "relevance_not_lower": bool(summary.get("crit_relevance", {}).get("diff", -99) >= -0.3),
        "quality_not_lower": bool(summary.get("crit_overall", {}).get("diff", -99) >= -0.5),
    }
    gate["pass"] = all(gate.values())
    print("\n最终护栏判定:", gate)
    (OUT / "FINAL_GATE.json").write_text(
        json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
