"""`python -m spacekg.hypothesis intake --direction "..."`

实现见 :mod:`spacekg.hypothesis.intake`。需要 `PYTHONPATH=src`（或 `pip install -e .`）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from spacekg.paths import ROOT

from .stages import generate as stage_generate
from .stages import verify as stage_verify
from .stages import intake as stage_intake
from .graph.linking import EntityIndex
from .llm import LLM
from .graph.subgraph import run_subgraph


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spacekg.hypothesis", description="假说生成管线")
    sub = ap.add_subparsers(dest="cmd", required=True)

    it = sub.add_parser("intake", help="方向 → 六轮会话 → 背景 / 实体节点 / 关键方向")
    it.add_argument("--direction", required=True, help="调研方向（一句话）")
    it.add_argument("--max-abstracts", type=int, default=40)
    it.add_argument("--max-entities", type=int, default=30)
    it.add_argument("--max-directions", type=int, default=4)
    it.add_argument("--max-rounds", type=int, default=6, help="总请求轮数；3..N-1 为工具轮")
    it.add_argument("--start", default="2015/01/01", help="PubMed 起始日期 YYYY/MM/DD")
    it.add_argument("--end", default="2024/12/31", help="PubMed 截止日期，默认冻结在 T0")
    it.add_argument("--out", default=str(ROOT / "runs" / "hypothesis_intake"))
    it.add_argument("--base-url", default="", help="OpenAI 兼容端点，默认取 HYPOTHESIS_LLM_BASE_URL")
    it.add_argument("--model", default="")
    it.add_argument("--api-key", default="")

    lk = sub.add_parser("link", help="intake 产出的实体 → T0 图节点（BM25 + bge-m3 + RRF）")
    lk.add_argument("--from-json", required=True, help="intake 产出的 json")
    lk.add_argument("--top-k", type=int, default=None,
                    help="节点预算；缺省 = 输入实体数（每个输入至多换回一个节点）")
    lk.add_argument("--recall", type=int, default=20, help="每路各取多少候选")

    hp = sub.add_parser("hypothesize", help="intake 的实体 → PPR 子图 → 生成假说")
    hp.add_argument("--from-json", required=True, help="intake 产出的 json")
    hp.add_argument("--top-units", type=int, default=60, help="按 PPR 分数保留多少个单元")
    hp.add_argument("--n-hypotheses", type=int, default=3)
    hp.add_argument("--alpha", type=float, default=0.85, help="PPR 重启概率的补")
    hp.add_argument("--db", default="", help="冻结图路径，缺省 t0_2024.db")
    hp.add_argument("--out", default=str(ROOT / "runs" / "hypothesis_gen"))
    hp.add_argument("--base-url", default="")
    hp.add_argument("--model", default="")
    hp.add_argument("--api-key", default="")

    vf = sub.add_parser("verify", help="假说 → T0 文献检索 → 四指标 → 补材料 → 改写复评")
    vf.add_argument("--from-json", required=True, help="hypothesize 产出的 json")
    vf.add_argument("--rounds", type=int, default=3, help="最多几轮 批评→补材料→改写；0 = 只打分")
    vf.add_argument("--n-queries", type=int, default=2)
    vf.add_argument("--per-query", type=int, default=10, help="每条查询留几篇（按年份取新）")
    vf.add_argument("--max-articles", type=int, default=20, help="每条假说总共留几篇")
    vf.add_argument("--start", default="2015/01/01")
    vf.add_argument("--db", default="", help="冻结图路径；与 --end 用同一个截止年")
    vf.add_argument("--end", default="2024/12/31",
                    help="核验检索也冻结在 T0；T0 之后是否有人提出由人工核验")
    vf.add_argument("--out", default=str(ROOT / "runs" / "hypothesis_verify"))
    vf.add_argument("--base-url", default="")
    vf.add_argument("--model", default="")
    vf.add_argument("--api-key", default="")

    args = ap.parse_args(argv)

    if args.cmd == "link":
        return run_link(args)
    if args.cmd == "hypothesize":
        return run_hypothesize(args)
    if args.cmd == "verify":
        return run_verify(args)

    cfg = stage_intake.IntakeConfig(
        direction=args.direction,
        max_abstracts=args.max_abstracts,
        max_entities=args.max_entities,
        max_directions=args.max_directions,
        max_rounds=args.max_rounds,
        start_date=args.start,
        end_date=args.end,
        out_dir=Path(args.out),
    )
    record = stage_intake.run_intake(cfg, LLM(base_url=args.base_url, model=args.model, api_key=args.api_key))
    json_path, md_path = stage_intake.save(record, cfg.out_dir)

    graph = record["graph"]
    print(f"PubMed：{record['pubmed']['n_queries']} 条查询 / 取到 {record['pubmed']['n_fetched']} 篇",
          file=sys.stderr)
    print(f"图：给模型看过 {graph['n_shown']} 个节点；"
          + (f"中途交付，保留 {len(graph['kept_by_reader'])} 个" if graph["delivered_early"]
             else "轮次用完后由最后一轮定稿"), file=sys.stderr)
    if graph["rejected_numbers"]:
        print(f"剔除 {len(graph['rejected_numbers'])} 个无效编号："
              f"{graph['rejected_numbers'][:8]}", file=sys.stderr)
    print(f"定稿实体 {len(record['entities'])} 个；关键方向 {len(record['directions'])} 条",
          file=sys.stderr)
    for d in record["directions"]:
        print(f"  {d.get('weight', 0):.3f}  {d.get('name', '')}", file=sys.stderr)
    print(f"-> {json_path}", file=sys.stderr)
    print(f"-> {md_path}", file=sys.stderr)
    print(f"-> {record['trace']}", file=sys.stderr)
    return 0


def run_link(args) -> int:
    src = Path(args.from_json)
    record = json.loads(src.read_text(encoding="utf-8"))
    entities = record.get("entities") or []
    if not entities:
        raise SystemExit(f"{src} 里没有 entities 字段")

    index = EntityIndex()
    result = index.link(entities, top_k=args.top_k, recall=args.recall)
    result["direction"] = record.get("direction", "")
    out_path = src.with_suffix(".links.json")
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"输入实体 {len(entities)} 个 → 候选 {result['n_candidates']} 个 → "
          f"保留 {len(result['nodes'])} 个（预算 {result['top_k']}）", file=sys.stderr)
    for node in result["nodes"]:
        print(f"  {node['score']:.4f}  {node['name']}  ({node['type']})", file=sys.stderr)
    if result["inputs_dropped"]:
        print(f"未进入预算的输入实体 {len(result['inputs_dropped'])} 个："
              f"{'、'.join(result['inputs_dropped'][:8])}", file=sys.stderr)
    print(f"-> {out_path}", file=sys.stderr)
    return 0


def run_hypothesize(args) -> int:
    src = Path(args.from_json)
    record = json.loads(src.read_text(encoding="utf-8"))
    shown = (record.get("graph") or {}).get("shown") or []
    numbers = record.get("entity_numbers") or []
    if not numbers:
        raise SystemExit(f"{src} 缺 entity_numbers，无法唯一确定实体节点；请用当前版本重跑 intake")

    # 用编号定位节点：同名实体在图里可能存在多次，按名字建字典会静默覆盖。
    picked = []
    for num in numbers:
        try:
            pos = int(num)
        except (TypeError, ValueError):
            continue
        if 1 <= pos <= len(shown):
            picked.append(shown[pos - 1])
    if not picked:
        raise SystemExit(f"{src} 的 entity_numbers 与 graph.shown 不匹配")

    seeds = [node["entity_id"] for node in picked]
    entities = [f"{node['name']} ({node['type']})" for node in picked]

    db = Path(args.db) if args.db else None
    subgraph = run_subgraph(seeds, top_units=args.top_units, alpha=args.alpha,
                            **({"db": db} if db else {}))
    print(f"种子 {len(seeds)} 个 → 正分单元 {subgraph['n_units_total']} 个 → "
          f"按 PPR 保留 {subgraph['n_units_kept']} 个", file=sys.stderr)
    kinds = {}
    for u in subgraph["units"]:
        kinds[u["kind"]] = kinds.get(u["kind"], 0) + 1
    print(f"  其中 {kinds}", file=sys.stderr)

    gen = stage_generate.run_generate(
        record.get("direction", ""), record.get("background", ""), entities, subgraph,
        n_hypotheses=args.n_hypotheses,
        llm=LLM(base_url=args.base_url, model=args.model, api_key=args.api_key),
    )
    json_path, md_path = stage_generate.save(gen, Path(args.out))
    print(f"假说 {gen['n_hypotheses']} 条", file=sys.stderr)
    for i, h in enumerate(gen["hypotheses"], 1):
        print(f"  {i}. [{len(h['units_used'])} 单元] {h['statement'][:110]}", file=sys.stderr)
    print(f"-> {json_path}", file=sys.stderr)
    print(f"-> {md_path}", file=sys.stderr)
    return 0


def run_verify(args) -> int:
    src = Path(args.from_json)
    record = json.loads(src.read_text(encoding="utf-8"))
    if not record.get("hypotheses"):
        raise SystemExit(f"{src} 里没有 hypotheses 字段")

    out = stage_verify.run_verify(
        record, rounds=args.rounds, n_queries=args.n_queries,
        per_query=args.per_query, max_articles=args.max_articles,
        start=args.start, end=args.end,
        llm=LLM(base_url=args.base_url, model=args.model, api_key=args.api_key),
        db=Path(args.db) if args.db else None,
    )
    json_path, md_path = stage_verify.save(out, Path(args.out))

    print(f"假说 {out['n_hypotheses']} 条，检索到文献 {out['n_articles']} 篇", file=sys.stderr)
    for h in out["hypotheses"]:
        crit = h["critique"]
        flag = "  已发表！" if crit.get("already_published") else ""
        weak = f"  弱项:{','.join(crit['weak'])}" if crit["weak"] else ""
        print(f"  {h['index']}. 初评 {crit['overall']}/20{weak}{flag}", file=sys.stderr)
        for step in h.get("rounds") or []:
            rc = step.get("critique") or {}
            acts = ",".join((step.get("review") or {}).get("actions") or [])
            print(f"      第{step['round']}轮 [{acts}] → "
                  + (f"复评 {rc.get('overall', '-')}/20" if rc else "未改写"),
                  file=sys.stderr)
        print(f"      采用 {h['best_version']}（{h['best_score']}/20）", file=sys.stderr)
    print(f"-> {json_path}", file=sys.stderr)
    print(f"-> {md_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())