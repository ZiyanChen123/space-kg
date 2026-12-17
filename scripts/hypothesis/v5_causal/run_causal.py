"""Run v5 causal-protocol generation arms at a matched token budget."""
from __future__ import annotations

import os

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from spacekg.hypothesis.llm import LLM  # noqa: E402
from spacekg.hypothesis.stages import generate as gen_stage  # noqa: E402
from spacekg.hypothesis.graph.subgraph import run_subgraph  # noqa: E402
from spacekg.hypothesis_rag.retrieval.rag import RagIndex  # noqa: E402

BASE_URL = os.environ.get("LLM_BASE_URL", "https://maas.qianwenaiapi.com/compatible-mode/v1")
API_KEY = os.environ.get("LLM_API_KEY", "")
MODEL = os.environ.get("LLM_MODEL", "deepseek-v4.1-flash-1017")
TEMPORAL = ROOT / "runs/temporal"
OUT = ROOT / "runs" / "v5_causal"
BUDGET = 2000  # 严格 token 上限，两臂完全一致
BRANCHES = ["sans", "immune", "bone", "cardio", "hematology", "microbiome", "muscle", "radiation"]

import tiktoken  # noqa: E402
_ENC = tiktoken.get_encoding("cl100k_base")

def count_material_tokens(material: dict) -> int:
    return len(_ENC.encode(material.get("material") or "", disallowed_special=()))

def truncate_token_budget(material: dict, budget: int) -> dict:
    """逐 unit 渲染，累加到精确 token 预算；最后一个 unit 按 token 截断。"""
    lines = []
    used = 0
    kept = []
    for u in material["units"]:
        if u["kind"] == "hyperedge":
            line = f"#{u['rank']} [hyperedge, ppr={u['ppr']:.6f}]\n  {u['description']}"
        else:
            line = f"#{u['rank']} [binary, ppr={u['ppr']:.6f}]\n  {u['statement']}"
        toks = _ENC.encode(line, disallowed_special=())
        if used + len(toks) > budget:
            room = budget - used
            if room > 20:  # 还有空间就放截断的部分
                line = _ENC.decode(toks[:room])
                lines.append(line)
                kept.append(u)
            break
        lines.append(line)
        kept.append(u)
        used += len(toks)
    out = dict(material)
    out["material"] = "\n\n".join(lines)
    out["units"] = kept
    out["n_units_kept"] = len(kept)
    return out

class RetryLLM(LLM):
    def chat_raw(self, messages, *, tools=None, tool_choice="auto", max_tokens=4000):
        import time as t
        last = None
        for attempt in range(5):
            try:
                return super().chat_raw(messages, tools=tools, tool_choice=tool_choice,
                                        max_tokens=max_tokens)
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < 4:
                    t.sleep(2 * (attempt + 1))
        raise last  # type: ignore[misc]

def llm():
    return RetryLLM(base_url=BASE_URL, model=MODEL, api_key=API_KEY, seed=42)

def intake(branch):
    rec = json.loads((TEMPORAL / branch / "intake.json").read_text(encoding="utf-8"))
    shown = (rec.get("graph") or {}).get("shown") or []
    seeds, entities = [], []
    for n in rec.get("entity_numbers") or []:
        if 1 <= int(n) <= len(shown):
            node = shown[int(n) - 1]
            seeds.append(node["entity_id"])
            entities.append(f"{node['name']} ({node['type']})")
    return rec.get("direction", ""), rec.get("background", ""), seeds, entities

def run_arm(arm, rag):
    for branch in BRANCHES:
        out = OUT / arm
        out.mkdir(parents=True, exist_ok=True)
        f = out / f"{branch}.json"
        if f.exists():
            print(f"[{arm}/{branch}] 已存在，跳过", flush=True)
            continue
        direction, background, seeds, entities = intake(branch)
        if arm == "graph":
            material = run_subgraph(seeds, top_units=200, alpha=0.85,
                                    db=ROOT / "data/graph/frozen/t0_2023.db")
            material = truncate_token_budget(material, BUDGET)
        else:
            query = (direction + "\n" + " ".join(entities)).strip()
            material = rag.retrieve(query, budget_tokens=BUDGET)
            material = truncate_token_budget(material, BUDGET)
        gen = gen_stage.run_generate(direction, background, entities, material,
                                     n_hypotheses=3, llm=llm(), max_tokens=5000)
        gen["material_tokens"] = count_material_tokens(material)
        gen["arm"] = arm
        gen["branch"] = branch
        f.write_text(json.dumps(gen, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{arm}/{branch}] {gen['n_hypotheses']} 条  "
              f"material_units={material['n_units_kept']}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--branch", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("构建 RAG 索引...", flush=True)
    rag = RagIndex()
    if args.branch:
        for arm in ("graph", "rag"):
            globals()["BRANCHES"] = [args.branch]
            run_arm(arm, rag)
    elif args.all:
        for arm in ("graph", "rag"):
            run_arm(arm, rag)
    else:
        raise SystemExit("use --all or --branch X")

if __name__ == "__main__":
    main()
