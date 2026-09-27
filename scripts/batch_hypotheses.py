#!/usr/bin/env python
"""批量假说生成脚本。

输出三类文件：
  *_hypotheses.json     完整机器可读记录
  *_lab_selection.csv   实验挑选表
  *_hypotheses.md       人类可读清单

用法：
    python scripts/batch_hypotheses.py --kg data/final/kg_global_Q8.json \
        --keywords microgravity bone --count 200 -o output/batch_bone
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from agent.logging_utils import setup_logging, print_header, print_info  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="批量假说生成 + 外部断言核验 + 专家评分表导出",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--kg", "-k", default="data/final/kg_global_Q8.json",
                   help="知识图谱 JSON 路径")
    p.add_argument("--count", "-n", type=int, default=150, help="目标假说条数（默认 150）")
    p.add_argument("--keywords", nargs="*", default=None,
                   help="主题关键词（空格分隔），如 --keywords microgravity bone")
    p.add_argument("--scope", default="", help="自由文本范围描述")
    p.add_argument("--quota", action="append", default=None,
                   help="类型配额，如 --quota disease=30 --quota drug=20（可重复）")
    p.add_argument("--with-llm", action="store_true", help="额外用 LLM 生成开放式假说")
    p.add_argument("--llm-count", type=int, default=20, help="LLM 生成通路的目标条数")
    p.add_argument("--no-validate", action="store_true", help="跳过外部知识库断言核验")
    p.add_argument("--max-validate", type=int, default=200,
                   help="最多对多少条假说做外部断言核验（控制 API 调用量）")
    p.add_argument("--output", "-o", default="output/batch_hypotheses",
                   help="输出目录")
    p.add_argument("--prefix", default="batch", help="输出文件名前缀")
    p.add_argument("--title", default="批量假说清单", help="Markdown 清单标题")
    p.add_argument("--seed", type=int, default=42, help="随机种子（保证可复现）")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def parse_quotas(raw) -> dict:
    out = {}
    for item in raw or []:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        try:
            out[k.strip()] = int(v.strip())
        except ValueError:
            continue
    return out


def main() -> int:
    args = build_parser().parse_args()
    setup_logging(verbose=args.verbose)

    print_header("批量假说生成")
    print_info(f"知识图谱: {args.kg}")
    print_info(f"目标条数: {args.count}")

    kg_path = Path(args.kg)
    if not kg_path.is_absolute():
        kg_path = ROOT_DIR / kg_path
    if not kg_path.exists():
        print(f"[ERR] 知识图谱文件不存在: {kg_path}")
        return 1

    with open(kg_path, "r", encoding="utf-8") as f:
        kg_data = json.load(f)

    from agent.reasoning.kg_interface import KGInterface
    from agent.hypothesis_batch import BatchHypothesisPipeline

    kg = KGInterface(kg_data, llm_factory=None)

    # 外部断言核验由 ReAct 智能体执行，需要 LLM 骨干；
    # `--with-llm` 只控制「LLM 开放式假说生成」这条通路，二者相互独立。
    need_llm = args.with_llm or not args.no_validate
    llm_factory = None
    if need_llm:
        try:
            from agent.llm_factory import LLMFactory
            llm_factory = LLMFactory()
            print_info(f"LLM 骨干已就绪（模型: {llm_factory.llm_model}）")
            if args.with_llm:
                print_info("LLM 开放式假说生成通路：已启用")
            if not args.no_validate:
                print_info("外部断言核验（ReAct 智能体）：已启用")
        except Exception as exc:
            print(f"[WARN] LLMFactory 初始化失败：{exc}")
            if not args.no_validate:
                print("[WARN] 外部断言核验将跳过，排序分中该项按 0 计（可用 --no-validate 显式关闭）")

    quotas = parse_quotas(args.quota)
    pipeline = BatchHypothesisPipeline(
        kg=kg,
        llm_factory=llm_factory,
        seed=args.seed,
    )

    out_dir = Path(args.output)
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir

    result = asyncio.run(pipeline.run(
        target_count=args.count,
        quotas=quotas or None,
        keywords=args.keywords,
        scope_text=args.scope,
        include_llm=args.with_llm,
        llm_count=args.llm_count,
        validate_external=not args.no_validate,
        max_validate=args.max_validate,
        out_dir=out_dir,
        prefix=args.prefix,
        title=args.title,
    ))

    summary = result.get("summary") or {}
    if not summary:
        print("[WARN] 未生成任何假说。建议放宽关键词、降低门槛，或换用规模更大的 KG。")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{args.prefix}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "scope": result.get("scope", {}),
            "summary": summary,
            "files": result.get("files", {}),
        }, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 66)
    print("批量假说生成完成")
    print("=" * 66)
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"      {kk}: {vv}")
        else:
            print(f"  {k}: {v}")

    print("\n输出文件:")
    for k, v in (result.get("files") or {}).items():
        print(f"  [{k}] {v}")
    print(f"  [summary] {summary_path}")
    print("\n下一步：把 *_lab_selection.csv 发给做实验的同学挑选方向。")
    return 0


if __name__ == "__main__":
    sys.exit(main())