#!/usr/bin/env python
"""merge_csv.py — 合并两个 CSV 并去重（纵向拼接）。

原来是一次性小工具，散落在集群的 ``data/raw/`` 下，参数写死在 ``__main__`` 里
（``publications.csv`` / ``pub.csv`` / ``publications1.csv``），没法重复使用。
这里保留原来的合并与去重逻辑，补上命令行入口。

用法::

    python scripts/data_prep/merge_csv.py a.csv b.csv -o merged.csv
    python scripts/data_prep/merge_csv.py a.csv b.csv -o merged.csv --dedup-column doi
    python scripts/data_prep/merge_csv.py a.csv b.csv -o merged.csv --dedup-column doi --keep last
    python scripts/data_prep/merge_csv.py a.csv b.csv -o merged.csv --drop-all-duplicates

``--drop-all-duplicates`` 对应 pandas 的 ``keep=False``：**所有**出现重复的行都删掉，
只保留唯一出现的行；默认 ``--keep first`` 是保留第一条。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def merge_csv_with_dedup(file1, file2, output_file, dedup_column=None, keep="first"):
    """合并两个 CSV 并去重，返回统计信息字典。

    Args:
        file1: 第一个 CSV 路径。
        file2: 第二个 CSV 路径。
        output_file: 输出路径（``utf-8-sig``，方便 Excel 直接打开）。
        dedup_column: 用于去重的列名；``None`` 表示整行去重。
        keep: ``'first'`` / ``'last'`` / ``False``（删掉所有重复项）。

    Returns:
        ``{before, after, removed, unique}``；``unique`` 只在按列去重时给出。
    """
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)
    print(f"  文件1: {len(df1)} 行")
    print(f"  文件2: {len(df2)} 行")

    merged = pd.concat([df1, df2], ignore_index=True)
    before = len(merged)
    print(f"  合并后（去重前）: {before} 行")

    if dedup_column:
        if dedup_column not in merged.columns:
            raise KeyError(f"没有列 {dedup_column!r}；现有列: {list(merged.columns)[:8]}")
        print(f"  按 {dedup_column!r} 列去重")
        merged = merged.drop_duplicates(subset=[dedup_column], keep=keep)
    else:
        print("  按整行去重")
        merged = merged.drop_duplicates(keep=keep)

    after = len(merged)
    merged.to_csv(output_file, index=False, encoding="utf-8-sig")

    stats = {"before": before, "after": after, "removed": before - after}
    print(f"  去重后: {after} 行（删除 {before - after} 行）")
    if dedup_column:
        stats["unique"] = int(merged[dedup_column].nunique())
        print(f"  {dedup_column!r} 列唯一值: {stats['unique']}")
    print(f"  输出: {output_file}")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="合并两个 CSV 并去重")
    ap.add_argument("file1", help="第一个 CSV")
    ap.add_argument("file2", help="第二个 CSV")
    ap.add_argument("-o", "--out", required=True, help="输出 CSV")
    ap.add_argument("--dedup-column", default=None, help="按该列去重；不传则整行去重")
    ap.add_argument(
        "--keep", choices=("first", "last"), default="first", help="重复时保留哪一条（默认 first）"
    )
    ap.add_argument(
        "--drop-all-duplicates",
        action="store_true",
        help="删掉所有出现重复的行（对应 keep=False），覆盖 --keep",
    )
    args = ap.parse_args()

    out = Path(args.out)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    keep = False if args.drop_all_duplicates else args.keep
    try:
        merge_csv_with_dedup(
            args.file1, args.file2, str(out), dedup_column=args.dedup_column, keep=keep
        )
    except FileNotFoundError as e:
        print(f"错误：找不到文件 - {e}")
        return 2
    except KeyError as e:
        print(f"错误：{e}")
        return 2
    except Exception as e:  # noqa: BLE001 - 命令行工具，出错给一行原因即可
        print(f"错误：{type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
