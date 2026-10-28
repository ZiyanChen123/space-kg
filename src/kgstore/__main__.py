"""知识图谱存储命令行：``python -m src.kgstore <command>``。

命令：
    convert   把 JSON 图谱导入为 SQLite（默认同名 .db，默认做往返校验）
    export    把 SQLite 图谱导出为 JSON
    migrate   批量把目录下的 kg_global*.json 转成 .db
    verify    比较两张图（支持 json/db 任意组合）
    stats     打印规模、来源文件数、文件大小
    vacuum    压缩数据库
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.kgstore.io import (  # noqa: E402
    compare_graphs,
    export_json,
    import_json,
    load_kg,
    sibling_db,
)
from src.kgstore.sqlite_store import SQLiteKGStore  # noqa: E402


def _cmd_convert(args) -> int:
    src = Path(args.json)
    target = Path(args.db) if args.db else sibling_db(src)
    store = import_json(src, target, overwrite=args.overwrite, verify=not args.no_verify)
    try:
        print(f"[convert] {src} -> {store.path}")
        print(f"          {store.stats()}")
    finally:
        store.close()
    return 0


def _cmd_export(args) -> int:
    out = export_json(args.db, args.json, verify=not args.no_verify)
    print(f"[export] {args.db} -> {out}")
    return 0


def _cmd_migrate(args) -> int:
    root = Path(args.dir)
    files = sorted(root.glob(args.pattern))
    if not files:
        print(f"[migrate] {root} 下没有匹配 {args.pattern} 的文件")
        return 1
    failed = 0
    for src in files:
        target = src.with_suffix(".db")
        if target.exists() and not args.overwrite:
            print(f"[skip]    {target} 已存在（--overwrite 可覆盖）")
            continue
        try:
            store = import_json(src, target, overwrite=args.overwrite, verify=not args.no_verify)
            print(f"[ok]      {src.name} -> {target.name}  {store.stats()}")
            store.close()
        except Exception as exc:  # noqa: BLE001 - 批量迁移要逐条报错继续
            failed += 1
            print(f"[fail]    {src.name}: {exc}")
    return 1 if failed else 0


def _cmd_verify(args) -> int:
    ok, problems = compare_graphs(args.a, args.b)
    if ok:
        print("[verify] 两张图字段级一致")
        return 0
    print("[verify] 存在差异：")
    for problem in problems:
        print(f"  - {problem}")
    return 1


def _cmd_stats(args) -> int:
    kg = load_kg(args.path)
    print(f"path: {args.path}")
    for key in ("knowledge_nodes", "binary_relations", "hyperedges"):
        print(f"{key}: {len(kg.get(key) or [])}")
    if Path(args.path).suffix.lower() == ".db":
        with SQLiteKGStore(args.path, create=False) as store:
            print(f"db: {store.stats()}")
            print(f"integrity: {store.integrity_check()}")
    return 0


def _cmd_vacuum(args) -> int:
    with SQLiteKGStore(args.db, create=False) as store:
        before = store.path.stat().st_size
        store.vacuum()
        after = store.path.stat().st_size
        print(f"[vacuum] {before} -> {after} bytes")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.kgstore",
        description="知识图谱 JSON / SQLite 存储工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="JSON -> SQLite")
    p.add_argument("json")
    p.add_argument("--db", default=None, help="目标 .db（默认同名）")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-verify", action="store_true", help="跳过字段级往返校验")
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser("export", help="SQLite -> JSON")
    p.add_argument("db")
    p.add_argument("--json", default=None, help="目标 .json（默认同名）")
    p.add_argument("--no-verify", action="store_true")
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("migrate", help="批量 JSON -> SQLite")
    p.add_argument("--dir", default="data/final")
    p.add_argument("--pattern", default="kg_global*.json")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    p.set_defaults(func=_cmd_migrate)

    p = sub.add_parser("verify", help="比较两张图")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("stats", help="打印图谱规模")
    p.add_argument("path")
    p.set_defaults(func=_cmd_stats)

    p = sub.add_parser("vacuum", help="压缩数据库")
    p.add_argument("db")
    p.set_defaults(func=_cmd_vacuum)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
