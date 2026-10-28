#!/usr/bin/env python
"""collect_hypergraphrag.py — 单独采集 HyperGraphRAG 臂（不改动现有评测脚本）。

为什么单独一个脚本：集群上的 ``scripts/evaluate_comparison.py`` 是产出表 6 的版本，
本地仓库的 ``scripts/evaluation/evaluate_comparison.py`` 已经进一步重构；直接覆盖会
让"已发表的表 6"和"新跑的结果"来自两份不同的代码。这个脚本动态加载**集群那一份**
评测脚本，复用它里面的 ``concurrent_map`` / ``_generate`` / ``build_prompt`` /
``TrajectoryAuditor`` 接入方式，只把检索器换成 HyperGraphRAG，因此：

* 生成提示与审计口径与表 6 其余方法逐字一致；
* 记录结构与 ``collect_lightrag`` 同构（"retrieval": "hypergraphrag"）；
* 采集完可用 ``--merge-into`` 把这一臂并进已有 raw，再跑原有的统计脚本。

用法（在集群 ``~/space_kg`` 下，hgrag_env）::

    PYTHONPATH=$HOME/HyperGraphRAG:$PWD \
    ~/miniconda3/envs/hgrag_env/bin/python scripts/collect_hypergraphrag.py \
        --queries output/query_set/queries.txt \
        --working-dir data/processed/hypergraphrag_index \
        --output output/table6_hgrag/hypergraphrag_raw.json \
        --merge-into output/table6/table6_comparison_raw.json

先跑 ``--limit 3`` 校准。
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_evaluator():
    """加载同目录（或 scripts/evaluation/）下的 evaluate_comparison。"""
    for cand in (
        ROOT / "scripts" / "evaluate_comparison.py",
        ROOT / "scripts" / "evaluation" / "evaluate_comparison.py",
    ):
        if cand.exists():
            spec = importlib.util.spec_from_file_location("_evalcmp", cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            return mod
    raise SystemExit("找不到 evaluate_comparison.py")


async def main_async(args) -> int:
    ev = load_evaluator()
    from agent.hypergraphrag_adapter import (
        HyperGraphRAGConfig,
        create_hypergraphrag,
        import_hypergraphrag,
        index_status,
        parse_context,
        source_counts_from_sections,
        to_material,
    )
    from agent.llm_factory import LLMFactory
    from agent.reasoning.trajectory_audit import TrajectoryAuditor
    from agent.validation.assertion import normalize_sequence

    queries = ev.load_queries(Path(args.queries))
    if args.limit:
        queries = queries[: args.limit]

    work = Path(args.working_dir)
    if not work.is_absolute():
        work = ROOT / work
    status = index_status(str(work))
    if not status["ok"]:
        raise SystemExit(f"索引不可用：{work}（{status['reason']}）")
    print(f"  索引: {work}  documents={status.get('documents')}")

    endpoint = getattr(args, "endpoint", None)
    cfg = HyperGraphRAGConfig.from_env(
        working_dir=str(work), endpoint=endpoint, mode=args.mode, top_k=args.top_k
    )
    cfg.llm_max_async = args.concurrency
    print(f"  接入点: {cfg.resolved()}")

    factory = LLMFactory(endpoint=endpoint)
    auditor = TrajectoryAuditor(factory)
    rag = create_hypergraphrag(cfg)
    _, QueryParam = import_hypergraphrag()

    async def one(_i: int, q: str) -> Dict[str, Any]:
        started = time.monotonic()
        try:
            context = await rag.aquery(
                q, param=QueryParam(mode=cfg.mode, only_need_context=True, top_k=cfg.top_k)
            )
            sections = parse_context(context)
            material = to_material(sections)
            gen = await ev._generate(factory, q, material)
            retrieval = {
                "mode": cfg.mode,
                "n_contexts": len([ln for ln in sections.get("Sources", "").splitlines() if ln.strip()]),
                "top_score": 0.0,
                "retrieved": [
                    {"section": k, "rows": len([ln for ln in v.splitlines() if ln.strip()])}
                    for k, v in sections.items()
                ],
                "source_counts": source_counts_from_sections(sections),
                "stats": {
                    "entities": len([ln for ln in sections.get("Entities", "").splitlines() if ln.strip()]),
                    "relations": len(
                        [ln for ln in sections.get("Relationships", "").splitlines() if ln.strip()]
                    ),
                    "sources": len([ln for ln in sections.get("Sources", "").splitlines() if ln.strip()]),
                },
            }
        except Exception as e:  # noqa: BLE001
            gen = {"answer": f"HyperGraphRAG 调用失败: {e}", "entities": [], "assertions": [],
                   "error": str(e)}
            retrieval = {"mode": cfg.mode, "n_contexts": 0, "top_score": 0.0, "retrieved": [],
                         "source_counts": {"internal": 0, "external": 0, "unsupported": 0},
                         "stats": {}}
            material = ""

        assertions = normalize_sequence(gen["assertions"])
        audit = await auditor.audit(q, [a.to_text() for a in assertions], material)
        rec = ev.make_lightrag_record(q, gen, retrieval, audit, material,
                                      elapsed_seconds=time.monotonic() - started)
        rec["retrieval"] = "hypergraphrag"
        rec["hypergraphrag_mode"] = retrieval.get("mode")
        rec["hypergraphrag"] = dict(retrieval.get("stats") or {})
        rec.pop("lightrag_mode", None)
        rec.pop("lightrag", None)
        return rec

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out.with_name(out.stem + "_partial.json")

    # ---- 断点：每题完成即写 partial；--resume 时跳过已完成的题 ----
    # 意义在于：SiliconFlow 余额/网络中断时不必整轮重跑（125 题约 1 小时）。
    done: Dict[int, dict] = {}
    if args.resume and partial_path.exists():
        try:
            raw = json.loads(partial_path.read_text(encoding="utf-8"))
            done = {int(k): v for k, v in raw.items()}
            print(f"  从检查点续跑：已完成 {len(done)}/{len(queries)} 题")
        except Exception as e:  # noqa: BLE001
            print(f"  [WARN] 检查点读取失败（{e}），从头开始")
            done = {}

    todo_idx = [i for i in range(len(queries)) if i not in done]
    if done and not todo_idx:
        print("  检查点已完整，跳过检索阶段")
        results: List[Optional[dict]] = [done[i] for i in range(len(queries))]
    else:
        results = [None] * len(queries)
        for i, rec in done.items():
            results[i] = rec

        def on_done(sub_results) -> None:
            for j, rec in enumerate(sub_results):
                if rec is not None:
                    results[todo_idx[j]] = rec
            payload = {str(i): r for i, r in enumerate(results) if r is not None}
            partial_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        await ev.concurrent_map([queries[i] for i in todo_idx], one,
                                args.concurrency, "HyperGraphRAG", on_done)

    missing = [i for i, r in enumerate(results) if r is None]
    if missing:
        print(f"  [WARN] 仍有 {len(missing)} 题没有结果：{missing[:10]}")
        results = [r for r in results if r is not None]

    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  写入 {out}（{len(results)} 条）")

    if args.surprise and not results:
        print("  [WARN] 没有检索结果，跳过惊奇度")
    elif args.surprise:
        # 贝叶斯惊奇度：与表 6 其余方法同口径（每题一个值，先验只看断言、后验看生成上下文）。
        # 采样量很大（2n 次/断言），默认走独立端点，与评测脚本的 --surprise-* 参数一致。
        try:
            s = await ev.surprise_stats(
                results,
                ev._surprise_factory(args, factory),
                samples=args.surprise_samples,
                concurrency=args.surprise_concurrency,
            )
            sp = out.with_name(out.stem + "_surprise.json")
            sp.write_text(
                json.dumps({"summary": {"hypergraphrag": {"surprise": s}}},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"  惊奇度写入 {sp}")
        except Exception as e:  # noqa: BLE001
            # 余额不足/端点故障时不要让整轮检索白跑：检索结果已落盘，
            # 充值后可只补惊奇度（重跑同一命令，--resume 会跳过检索）。
            print(f"  [WARN] 惊奇度采样失败：{type(e).__name__}: {e}")
            print("         检索结果已保存；充值后重跑本命令（加 --resume）即可只补惊奇度。")
            return 2

    if args.merge_into:
        merged_path = Path(args.merge_into)
        raw = json.loads(merged_path.read_text(encoding="utf-8"))
        raw["hypergraphrag"] = results
        dst = merged_path.with_name(merged_path.stem + "_with_hgrag.json")
        dst.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        print(f"  合并写入 {dst}（方法：{', '.join(raw.keys())}）")

    errs = [r for r in results if r.get("error")]
    print(f"  失败 {len(errs)} 题")
    return 0 if not errs else 1


def build_parser() -> argparse.ArgumentParser:
    from agent.llm_factory import add_llm_cli_args

    p = argparse.ArgumentParser(description="采集 HyperGraphRAG 臂")
    p.add_argument("--queries", "-Q", default="output/query_set/queries.txt")
    p.add_argument("--working-dir", default="data/processed/hypergraphrag_index")
    p.add_argument("--output", "-o", default="output/table6_hgrag/hypergraphrag_raw.json")
    p.add_argument("--merge-into", default="", help="把结果并进已有的 table6 raw（另存 *_with_hgrag.json）")
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "local", "global"])
    p.add_argument("--top-k", type=int, default=60)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true",
                   help="从 <output>_partial.json 续跑：已完成的题直接跳过（SiliconFlow 中断后不用整轮重跑）")
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--surprise", action="store_true",
                   help="额外计算贝叶斯惊奇度（与表 6 其余方法同口径）")
    p.add_argument("--surprise-samples", type=int, default=30,
                   help="惊奇度先验/后验各采样次数 n")
    p.add_argument("--surprise-concurrency", type=int, default=8)
    p.add_argument("--surprise-base-url", default=None)
    p.add_argument("--surprise-api-key", default=None)
    p.add_argument("--surprise-model", default=None)
    add_llm_cli_args(p)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    raise SystemExit(asyncio.run(main_async(args)))