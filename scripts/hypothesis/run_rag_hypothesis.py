"""Text RAG arm of the hypothesis-generation experiment."""
from __future__ import annotations

import os

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spacekg.hypothesis_rag.llm import LLM  # noqa: E402
from spacekg.hypothesis_rag.retrieval.rag import RagIndex  # noqa: E402
from spacekg.hypothesis_rag.stages import generate as gen_stage  # noqa: E402
from spacekg.hypothesis_rag.stages import verify as verify_stage  # noqa: E402

BASE_URL = os.environ.get("LLM_BASE_URL", "https://maas.qianwenaiapi.com/compatible-mode/v1")
API_KEY = os.environ.get("LLM_API_KEY", "")
MODEL = os.environ.get("LLM_MODEL", "deepseek-v4.1-flash-1017")
BUDGET = 2500
OUT = ROOT / "runs/20261215_hypothesis_rag"

# 通过命令行覆盖：--base-url / --model / --api-key / --out
_CLI = {"base_url": BASE_URL, "model": MODEL, "api_key": API_KEY, "out": OUT}

def llm() -> LLM:
    return LLM(base_url=_CLI["base_url"], model=_CLI["model"],
               api_key=_CLI["api_key"], seed=42)
TEMPORAL = ROOT / "runs/temporal"
START = "2015/01/01"
END = "2023/12/31"

def llm() -> LLM:
    return LLM(base_url=_CLI["base_url"], model=_CLI["model"],
               api_key=_CLI["api_key"], seed=42)

def branch_intake(branch: str) -> dict:
    p = TEMPORAL / branch / "intake.json"
    return json.loads(p.read_text(encoding="utf-8"))

def run_branch(branch: str, rag: RagIndex, *, rounds: int = 1, verify_only: bool = False) -> None:
    out_dir = _CLI["out"] / branch
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = branch_intake(branch)
    direction = rec.get("direction") or ""
    background = rec.get("background") or ""
    gen_path = sorted(out_dir.glob("*.hypotheses.json"))

    if verify_only:
        if not gen_path:
            print(f"[{branch}] 无 hypotheses.json，先跑 generate", flush=True)
            return
        gen = json.loads(gen_path[-1].read_text(encoding="utf-8"))
        print(f"[{branch}] verify-only，复用 {gen_path[-1].name}", flush=True)
    else:
        shown = (rec.get("graph") or {}).get("shown") or []
        nums = rec.get("entity_numbers") or []
        entities = []
        for n in nums:
            if 1 <= int(n) <= len(shown):
                node = shown[int(n) - 1]
                entities.append(f"{node['name']} ({node['type']})")

        query = (direction + "\n" + " ".join(entities)).strip()
        t0 = time.time()
        retrieval = rag.retrieve(query, budget_tokens=BUDGET)
        print(f"[{branch}] RAG 检索 {retrieval['n_units_kept']} 块 / "
              f"{retrieval['n_units_total']} 候选  {time.time()-t0:.0f}s", flush=True)

        # --- generate ---
        gen = gen_stage.run_generate(direction, background, entities, retrieval,
                                     n_hypotheses=3, llm=llm(), max_tokens=5000)
        gen_path, _ = gen_stage.save(gen, out_dir)
        print(f"[{branch}] 生成 {gen['n_hypotheses']} 条假说", flush=True)

    # --- verify（同一 critic/refine 流程，补材料臂=retrieve） ---
    ver = verify_stage.run_verify(
        gen, rounds=rounds, n_queries=2, per_query=10, max_articles=20,
        start=START, end=END, llm=llm(), rag=rag,
    )
    ver_path, _ = verify_stage.save(ver, out_dir)
    for h in ver["hypotheses"]:
        c = h["critique"]
        print(f"[{branch}] H{h['index']} init {c['overall']}/20 "
              f"(n/r/s/v={c['novelty']['score']}/{c['relevance']['score']}/"
              f"{c['significance']['score']}/{c['verifiability']['score']}) → "
              f"best {h['best_score']}/20", flush=True)
    gp = gen_path[-1] if isinstance(gen_path, list) else gen_path
    print(f"[{branch}] DONE gen={gp.name} verify={ver_path.name}", flush=True)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--api-key", default=API_KEY)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    _CLI["base_url"] = args.base_url
    _CLI["model"] = args.model
    _CLI["api_key"] = args.api_key
    _CLI["out"] = Path(args.out)

    branches = [args.branch] if args.branch else (["sans", "immune", "bone", "cardio",
                "hematology", "microbiome", "muscle", "radiation"] if args.all else [])
    if not branches:
        raise SystemExit("give --branch X or --all")

    print("构建 RAG 索引（冻结语料 year≤2023）...", flush=True)
    rag = RagIndex()
    print(f"索引 {len(rag.ids)} 块", flush=True)
    for b in branches:
        try:
            run_branch(b, rag, rounds=args.rounds, verify_only=args.verify_only)
        except Exception as exc:  # noqa: BLE001
            print(f"[{b}] FAILED: {type(exc).__name__}: {exc}", flush=True)
    if args.verify_only:
        return
    print("generate 全部完成；verify 单独跑：python run_rag_hypothesis.py --all --verify-only", flush=True)

if __name__ == "__main__":
    main()
