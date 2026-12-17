"""v5 护栏：切题度 sim(H,direction) + Critic 质量，确认多样性优势不是语义漂移。"""
from __future__ import annotations

import os

import json
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from spacekg.hypothesis_rag.retrieval.rag import RagIndex  # noqa: E402

OUT = ROOT / "runs" / "v5_causal"
METRICS = ("novelty", "relevance", "significance", "verifiability")


def unit(rag, text):
    v = rag.embed(text[:6000])
    return v / max(float(np.linalg.norm(v)), 1e-8)


def main():
    print("构建索引...", flush=True)
    rag = RagIndex()
    rows = {}
    for arm in ("graph", "rag"):
        items = []
        for p in sorted((OUT / arm).glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            for h in d.get("hypotheses") or []:
                text = " ".join(str(h.get(k) or "") for k in ("statement", "mechanism", "prediction"))
                sim = float(np.dot(unit(rag, text), unit(rag, d.get("direction", ""))))
                items.append({"branch": p.stem, "index": h.get("index"),
                              "sim_H_direction": round(sim, 4)})
        rows[arm] = items
    key = lambda x: (x["branch"], x["index"])
    rd = {key(x): x for x in rows["rag"]}
    pairs = [(x, rd[key(x)]) for x in rows["graph"] if key(x) in rd]
    print(f"paired n={len(pairs)}")
    ga = [a["sim_H_direction"] for a, _ in pairs]
    rb = [b["sim_H_direction"] for _, b in pairs]
    print(f"sim(H,direction): graph={statistics.mean(ga):.4f} rag={statistics.mean(rb):.4f} "
          f"diff={statistics.mean(ga)-statistics.mean(rb):+.4f} "
          f"W-p={stats.wilcoxon(ga, rb, zero_method='wilcox').pvalue:.4f}")
    wins = sum(a["sim_H_direction"] > b["sim_H_direction"] for a, b in pairs)
    print(f"graph 切题度胜出 {wins}/{len(pairs)}")

    out = OUT / "guardrail.json"
    out.write_text(json.dumps({"graph_topicality": statistics.mean(ga),
                               "rag_topicality": statistics.mean(rb),
                               "diff": statistics.mean(ga) - statistics.mean(rb),
                               "wilcoxon_p": stats.wilcoxon(ga, rb, zero_method="wilcox").pvalue,
                               "wins": wins}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
