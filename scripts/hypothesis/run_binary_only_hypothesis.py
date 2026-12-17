"""Binary-only KG PPR arm of the hypothesis-generation experiment."""
from __future__ import annotations

import os

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spacekg.hypothesis.llm import LLM  # noqa: E402
import spacekg.hypothesis as _hyp_pkg  # noqa: E402
from spacekg.hypothesis_rag import pubmed as _pubmed_rag  # noqa: E402
_hyp_pkg.pubmed = _pubmed_rag
import spacekg.hypothesis.stages.verify as _verify_mod  # noqa: E402
_verify_mod.pubmed = _pubmed_rag
from spacekg.hypothesis.stages import generate as gen_stage  # noqa: E402
from spacekg.hypothesis.stages import verify as verify_stage  # noqa: E402
from spacekg.hypothesis.graph.subgraph import run_subgraph  # noqa: E402
from spacekg.hypothesis.common import slug  # noqa: E402

BASE_URL = os.environ.get("LLM_BASE_URL", "https://maas.qianwenaiapi.com/compatible-mode/v1")
API_KEY = os.environ.get("LLM_API_KEY", "")
MODEL = os.environ.get("LLM_MODEL", "deepseek-v4.1-flash-1017")
TEMPORAL = ROOT / "runs/temporal"
OUT = ROOT / "runs/20261217_hypothesis_graph_binary_only"
START, END = "2015/01/01", "2023/12/31"
BRANCHES = ["sans", "immune", "bone", "cardio", "hematology", "microbiome", "muscle", "radiation"]

class RetryLLM(LLM):
    """只加网络重试，不改提示词/温度/seed。"""

    def chat_raw(self, messages, *, tools=None, tool_choice="auto", max_tokens=4000):
        import time as _time
        last = None
        for attempt in range(5):
            try:
                return super().chat_raw(messages, tools=tools, tool_choice=tool_choice,
                                        max_tokens=max_tokens)
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < 4:
                    _time.sleep(2 * (attempt + 1))
        raise last  # type: ignore[misc]

def llm() -> LLM:
    return RetryLLM(base_url=BASE_URL, model=MODEL, api_key=API_KEY, seed=42)

def run_branch(branch: str, *, rounds: int = 1) -> None:
    out_dir = OUT / branch
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = json.loads((TEMPORAL / branch / "intake.json").read_text(encoding="utf-8"))
    direction = rec.get("direction") or ""
    background = rec.get("background") or ""
    shown = (rec.get("graph") or {}).get("shown") or []
    nums = rec.get("entity_numbers") or []
    seeds, entities = [], []
    for n in nums:
        if 1 <= int(n) <= len(shown):
            node = shown[int(n) - 1]
            seeds.append(node["entity_id"])
            entities.append(f"{node['name']} ({node['type']})")

    stem = slug(direction)
    vp = out_dir / f"20261217_{stem}.verify.json"
    if vp.exists():
        print(f"[{branch}] SKIP (exists) {vp.name}", flush=True)
        return

    t0 = time.time()
    subgraph = run_subgraph(seeds, top_units=60, alpha=0.85,
                            db=ROOT / "data/graph/frozen/t0_2023.db",
                            include_hyperedges=False)
    kinds = sorted({u["kind"] for u in subgraph["units"]})
    print(f"[{branch}] Binary-only PPR 子图 {subgraph['n_units_kept']} 单元 / "
          f"{subgraph['n_units_total']} 正分 kinds={kinds}  {time.time()-t0:.0f}s", flush=True)

    gen = gen_stage.run_generate(direction, background, entities, subgraph,
                                 n_hypotheses=3, llm=llm(), max_tokens=5000)
    gp = out_dir / f"{stem}.hypotheses.json"
    gp.write_text(json.dumps(gen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{branch}] 生成 {gen['n_hypotheses']} 条", flush=True)

    ver = verify_stage.run_verify(gen, rounds=rounds, n_queries=2, per_query=10,
                                  max_articles=20, start=START, end=END, llm=llm(),
                                  include_hyperedges=False)
    vp.write_text(json.dumps(ver, ensure_ascii=False, indent=1), encoding="utf-8")
    for h in ver["hypotheses"]:
        c = h["critique"]
        print(f"[{branch}] H{h['index']} init {c['overall']}/20 "
              f"(n/r/s/v={c['novelty']['score']}/{c['relevance']['score']}/"
              f"{c['significance']['score']}/{c['verifiability']['score']}) → "
              f"best {h['best_score']}/20", flush=True)
    print(f"[{branch}] DONE {vp.name}  {time.time()-t0:.0f}s", flush=True)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()
    branches = [args.branch] if args.branch else (BRANCHES if args.all else [])
    if not branches:
        raise SystemExit("--branch X or --all")
    OUT.mkdir(parents=True, exist_ok=True)
    for b in branches:
        try:
            run_branch(b, rounds=args.rounds)
        except Exception as exc:  # noqa: BLE001
            print(f"[{b}] FAILED: {type(exc).__name__}: {exc}", flush=True)

if __name__ == "__main__":
    main()
