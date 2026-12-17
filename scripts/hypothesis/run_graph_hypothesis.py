"""Hypergraph PPR arm of the hypothesis-generation experiment."""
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
# 用带重试的 RAG 副本 pubmed 替换原版（只影响本 runner 进程，不改原系统文件）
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
OUT = ROOT / "runs/20261215_hypothesis_graph_v41"
START, END = "2015/01/01", "2023/12/31"

class RetryLLM(LLM):
    """只加网络重试，不改提示词/温度/seed，保持与原图臂流程一致。"""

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

    t0 = time.time()
    # 图臂原始 verify 用 t0_2023 子图（已核对 60/60 单元对得上）
    from pathlib import Path as P
    subgraph = run_subgraph(seeds, top_units=60, alpha=0.85,
                            db=P(str(ROOT / "data/graph/frozen/t0_2023.db")))
    print(f"[{branch}] PPR 子图 {subgraph['n_units_kept']} 单元 / "
          f"{subgraph['n_units_total']} 正分  {time.time()-t0:.0f}s", flush=True)

    gen = gen_stage.run_generate(direction, background, entities, subgraph,
                                 n_hypotheses=3, llm=llm(), max_tokens=5000)
    stem = slug(direction)
    gp = out_dir / f"{stem}.hypotheses.json"
    gp.write_text(json.dumps(gen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{branch}] 生成 {gen['n_hypotheses']} 条", flush=True)

    ver = verify_stage.run_verify(gen, rounds=rounds, n_queries=2, per_query=10,
                                  max_articles=20, start=START, end=END, llm=llm())
    vp = out_dir / f"20261215_{stem}.verify.json"
    vp.write_text(json.dumps(ver, ensure_ascii=False, indent=1), encoding="utf-8")
    for h in ver["hypotheses"]:
        c = h["critique"]
        print(f"[{branch}] H{h['index']} init {c['overall']}/20 "
              f"(n/r/s/v={c['novelty']['score']}/{c['relevance']['score']}/"
              f"{c['significance']['score']}/{c['verifiability']['score']}) → "
              f"best {h['best_score']}/20", flush=True)
    print(f"[{branch}] DONE {vp.name}", flush=True)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()
    branches = [args.branch] if args.branch else (["sans", "immune", "bone", "cardio",
                "hematology", "microbiome", "muscle", "radiation"] if args.all else [])
    if not branches:
        raise SystemExit("--branch X or --all")
    for b in branches:
        try:
            run_branch(b, rounds=args.rounds)
        except Exception as exc:  # noqa: BLE001
            print(f"[{b}] FAILED: {type(exc).__name__}: {exc}", flush=True)

if __name__ == "__main__":
    main()
