"""v5 评估：因果对照生成结果的去重来源多样性 + 切题度 + Critic 质量。"""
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
from spacekg.hypothesis import prompts  # noqa: E402

OUT = ROOT / "runs" / "v5_causal"
TOP_K = 10
METRICS = ("novelty", "relevance", "significance", "verifiability")


def cos(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b) / (na * nb) if na > 1e-8 and nb > 1e-8 else 0.0


def unit(rag, text):
    v = rag.embed(text[:6000])
    return v / max(float(np.linalg.norm(v)), 1e-8)


def sources(text, rag):
    q = unit(rag, text)
    sims = (rag.mat / rag._norm) @ q
    order, seen = [], set()
    for j in np.argsort(-sims):
        d = rag.docs[rag.ids[j]]
        if d in seen:
            continue
        seen.add(d)
        order.append(j)
        if len(order) >= TOP_K:
            break
    vecs = [rag.mat[j] / rag._norm[j] for j in order]
    pairs = [cos(vecs[i], vecs[j]) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
    return 1 - statistics.mean(pairs) if pairs else 0.0, [rag.docs[rag.ids[j]] for j in order]


def load(arm, rag):
    rows = []
    for p in sorted((OUT / arm).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for h in d.get("hypotheses") or []:
            text = " ".join(str(h.get(k) or "") for k in ("statement", "mechanism", "prediction"))
            usrc_doc, docs = sources(text, rag)
            rows.append({"branch": p.stem, "index": h.get("index"), "text": text,
                         "Usrc_doc": round(usrc_doc, 4), "source_docs": docs,
                         "material_tokens": d.get("material_tokens", 0)})
    return rows


def main():
    print("构建索引...", flush=True)
    rag = RagIndex()
    rows = {arm: load(arm, rag) for arm in ("graph", "rag")}
    for arm in rows:
        (OUT / f"{arm}_eval.json").write_text(
            json.dumps(rows[arm], ensure_ascii=False, indent=1), encoding="utf-8")

    key = lambda x: (x["branch"], x["index"])
    rd = {key(x): x for x in rows["rag"]}
    pairs = [(x, rd[key(x)]) for x in rows["graph"] if key(x) in rd]
    print(f"paired n={len(pairs)}")
    gtok = statistics.mean(a["material_tokens"] for a, _ in pairs)
    rtok = statistics.mean(b["material_tokens"] for _, b in pairs)
    print(f"material tokens: graph={gtok:.0f} rag={rtok:.0f}")

    ga = [a["Usrc_doc"] for a, _ in pairs]
    rb = [b["Usrc_doc"] for _, b in pairs]
    print(f"Usrc_doc: graph={statistics.mean(ga):.4f} rag={statistics.mean(rb):.4f} "
          f"diff={statistics.mean(ga)-statistics.mean(rb):+.4f} "
          f"W-p={stats.wilcoxon(ga, rb, zero_method='wilcox').pvalue:.4f} "
          f"t-p={stats.ttest_rel(ga, rb).pvalue:.4f}")
    wins = sum(a["Usrc_doc"] > b["Usrc_doc"] for a, b in pairs)
    print(f"graph wins {wins}/{len(pairs)}")


if __name__ == "__main__":
    main()
