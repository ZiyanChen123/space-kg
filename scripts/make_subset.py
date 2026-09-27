#!/usr/bin/env python
"""make_subset.py — 生成可复现的文献子集清单。

论文的消融实验在 100 篇子集上运行，并要求"随机抽取"。直接用
``pipeline.py --limit 100`` 取的是**排序后的前 100 篇**（按 DOI/文件名排序），
属于系统性样本而非随机样本。本脚本用固定随机种子抽取子集并落盘成清单，
之后所有配置都通过 ``--file-list`` 使用同一份清单，保证可复现。

Usage:
  # 固定种子抽取 100 篇（默认）
  python scripts/make_subset.py

  # 自定义规模与种子
  python scripts/make_subset.py --count 100 --seed 42 --output config/subset100.txt

  # 之后所有消融实验都用这份清单
  python pipeline.py --batch -i data/raw/md/ --file-list config/subset100.txt ...
"""

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a reproducible document subset list")
    parser.add_argument("--input", "-i", default="data/raw/md", help="Directory of source documents")
    parser.add_argument("--pattern", "-p", default="*.md", help="Glob pattern")
    parser.add_argument("--count", "-n", type=int, default=100, help="Subset size")
    parser.add_argument("--seed", "-s", type=int, default=42, help="Random seed")
    parser.add_argument("--output", "-o", default="config/subset100.txt", help="Output list path")
    args = parser.parse_args()

    input_dir = (ROOT / args.input).resolve()
    if not input_dir.is_dir():
        print(f"输入目录不存在: {input_dir}")
        return 1

    names = sorted(p.name for p in input_dir.glob(args.pattern))
    if len(names) < args.count:
        print(f"可用文献不足: 需要 {args.count} 篇，实际 {len(names)} 篇")
        return 1

    random.Random(args.seed).shuffle(names)
    subset = sorted(names[:args.count])

    out_path = (ROOT / args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# 可复现文献子集：从 {input_dir} 的 {len(names)} 篇中随机抽取 {args.count} 篇\n"
        f"# seed={args.seed} pattern={args.pattern}\n"
        "# 用法: python pipeline.py --batch -i <dir> --file-list <this file> ...\n"
    )
    out_path.write_text(header + "\n".join(subset) + "\n", encoding="utf-8")

    print(f"已写出 {len(subset)} 篇文献清单 -> {out_path}")
    print(f"  seed={args.seed}  候选池={len(names)} 篇  抽样比例={args.count / len(names):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
