#!/usr/bin/env python
"""Dispatch reasoning subcommands to their modules."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent

from . import SUBCOMMANDS  # noqa: E402

def _subcommand_help() -> str:
    width = max(len(name) for name in SUBCOMMANDS)
    rows = [f"  {name:<{width}}  {desc}" for name, desc in SUBCOMMANDS.items()]
    return (
        "子命令:\n"
        + "\n".join(rows)
        + "\n\n示例:\n"
        + "  python -m spacekg.reasoning pairwise_judge --a a.jsonl --b b.jsonl --out out.json\n"
        + "  python -m spacekg.reasoning agreement_kappa --help"
    )

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m spacekg.reasoning",
        description="spacekg.reasoning 统一入口：转发到单个评测脚本的 main()。",
        epilog=_subcommand_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )
    ap.add_argument(
        "module",
        nargs="?",
        metavar="<module>",
        choices=sorted(SUBCOMMANDS),
        help="子命令（脚本名，不带 .py）",
    )
    ap.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        metavar="[args ...]",
        help="原样转发给子脚本的参数（如 --help、--a runs/a.jsonl）",
    )
    return ap

def _load_module(name: str):
    """按包内模块名 import 子模块。"""
    return importlib.import_module(f"{__package__}.{name}")

def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        build_parser().print_help()
        return 2
    if argv[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0

    ns = build_parser().parse_args(argv)
    name: str = ns.module
    target = PKG_DIR / f"{name}.py"
    module = _load_module(name)
    entry = getattr(module, "main", None)
    if entry is None:
        print(f"[fail] {target} 没有 main()，无法通过统一入口调用", file=sys.stderr)
        return 2

    sys.argv = [str(target)] + list(ns.args)
    return int(entry() or 0)

if __name__ == "__main__":
    raise SystemExit(main())