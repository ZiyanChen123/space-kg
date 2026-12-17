"""v5 critic-only：对因果臂 24×2 条假说打四指标（同一 prompt/模型，文献=冻结池 top-10）。

目的：给"跨文献多样性优势不是语义漂移"提供 LLM 判的相关性护栏。
"""
from __future__ import annotations

import os

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from spacekg.hypothesis import prompts  # noqa: E402
from spacekg.hypothesis.stages.verify import critique  # noqa: E402
from spacekg.hypothesis_rag.retrieval.rag import RagIndex  # noqa: E402
from run_causal import llm  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "v5_causal"


def main():
    print("构建索引...", flush=True)
    rag = RagIndex()
    for arm in ("graph", "rag"):
        for p in sorted((OUT / arm).glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            crits = []
            for h in d.get("hypotheses") or []:
                text = " ".join(str(h.get(k) or "") for k in ("statement", "mechanism"))
                # 冻结池 top-10 作为 critic 的 retrieved literature
                v = rag.embed(text[:6000])
                v = v / max(float((v * v).sum() ** 0.5), 1e-8)
                sims = (rag.mat / rag._norm) @ v
                top = []
                for j in __import__("numpy").argsort(-sims)[:10]:
                    doc = rag.docs[rag.ids[j]]
                    top.append(f"[{doc}, {rag.years[rag.ids[j]]}] {rag.texts[rag.ids[j]][:300]}")
                lit = "\n\n".join(top)
                c = critique(llm(), d.get("direction", ""), d.get("background", ""), lit, text)
                crits.append({"index": h.get("index"),
                              "scores": {m: c[m]["score"] for m in
                                         ("novelty", "relevance", "significance", "verifiability")},
                              "overall": c["overall"]})
            out = p.parent / f"{p.stem}.critic.json"
            out.write_text(json.dumps(crits, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{arm}/{p.stem}] critic done", flush=True)


if __name__ == "__main__":
    main()
