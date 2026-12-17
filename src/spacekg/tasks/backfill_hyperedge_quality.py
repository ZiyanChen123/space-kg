#!/usr/bin/env python
"""回填 resolved 超边的 confidence/clarity：从 raw 构建产物读取，默认 dry-run。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import argparse
import json
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

DB_RAW = {
    "P1_R7": "P1",
    "P2_R7": "P2",
    "P3_R7": "P3",
    "P4_I0_R7": "P4_I0",
    **{f"P4_I1_R{i}": "P4_I1" for i in range(9)},
}

def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _max_opt(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)

def read_raw_quality(raw_dir: Path) -> Tuple[Dict[str, Tuple[float | None, float | None]], int]:
    """超边 id -> (confidence, clarity)；重复 id 取较高值。"""
    out: Dict[str, Tuple[float | None, float | None]] = {}
    conflicts = 0
    for path in sorted(raw_dir.glob("*.json")):
        if path.name.endswith(".error.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for row in data.get("hyperedges") or []:
            if not isinstance(row, dict):
                continue
            hid = str(row.get("id") or "").strip()
            if not hid:
                continue
            pair = (_opt_float(row.get("confidence")), _opt_float(row.get("clarity")))
            if hid in out:
                old = out[hid]
                merged = (_max_opt(old[0], pair[0]), _max_opt(old[1], pair[1]))
                if merged != old:
                    conflicts += 1
                out[hid] = merged
            else:
                out[hid] = pair
    return out, conflicts

def _columns(con: sqlite3.Connection) -> set[str]:
    return {row[1] for row in con.execute("pragma table_info(hyperedges)")}

def backfill_db(
    db_path: Path,
    raw_quality: Dict[str, Tuple[float | None, float | None]],
    *,
    write: bool,
    backup_dir: Path,
) -> Dict[str, Any]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        try:
            schema_row = con.execute("select value from meta where key='schema_version'").fetchone()
            schema_version = json.loads(schema_row[0]) if schema_row else ""
        except Exception:
            schema_version = ""
        if str(schema_version).startswith("kgnext.resolved/2026-11"):
            return {
                "db": db_path.name,
                "raw": len(raw_quality),
                "resolved": 0,
                "matched": 0,
                "missing": 0,
                "missing_ids": [],
                "missing_columns": [],
                "updated": 0,
                "non_null_after": 0,
                "backup": "",
                "skipped": "resolved-graph bundle is canonical; rerun resolve instead of patching SQLite",
            }
        cols = _columns(con)
        missing_cols = [c for c in ("confidence", "clarity") if c not in cols]
        ids = [str(r["id"]) for r in con.execute("select id from hyperedges")]
        updates = [
            (raw_quality[hid][0], raw_quality[hid][1], hid)
            for hid in ids
            if hid in raw_quality
        ]
        missing = [hid for hid in ids if hid not in raw_quality]

        backup_path = None
        if write:
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = backup_dir / db_path.name
            if not backup_path.exists():
                shutil.copy2(db_path, backup_path)
            for name in missing_cols:
                con.execute(f"ALTER TABLE hyperedges ADD COLUMN {name} REAL")
            with con:
                con.executemany(
                    "update hyperedges set confidence=?, clarity=? where id=?",
                    updates,
                )
                con.execute(
                    "insert or replace into meta values ('schema_version', ?)",
                    (json.dumps("kgnext.resolved/2"),),
                )
            con.commit()

        if write or "confidence" in cols:
            non_null = con.execute(
                "select count(*) from hyperedges where confidence is not null"
            ).fetchone()[0]
        else:
            non_null = 0
        return {
            "db": db_path.name,
            "raw": len(raw_quality),
            "resolved": len(ids),
            "matched": len(updates),
            "missing": len(missing),
            "missing_ids": missing[:5],
            "missing_columns": missing_cols,
            "updated": len(updates) if write else 0,
            "non_null_after": non_null,
            "backup": str(backup_path) if backup_path else "",
        }
    finally:
        con.close()

def _selected_dbs(names: Iterable[str]) -> List[str]:
    wanted = [n.strip() for n in names if n.strip()]
    if not wanted:
        return list(DB_RAW)
    unknown = [n for n in wanted if n not in DB_RAW]
    if unknown:
        raise SystemExit(f"[fail] 未知 DB: {', '.join(unknown)}")
    return wanted

def main() -> int:
    ap = argparse.ArgumentParser(description="回填 resolved hyperedge confidence/clarity")
    ap.add_argument("--resolved-root", default=str(ROOT / "data/graph/resolved"))
    ap.add_argument("--raw-root", default=str(ROOT / "data/graph/raw"))
    ap.add_argument("--backup-root",
                    default=str(ROOT / "data/graph/resolved/_backup_20261111_hyperedge_quality"))
    ap.add_argument("--db", action="append", default=[],
                    help="只处理指定 DB 名，可重复；默认全部")
    ap.add_argument("--write", action="store_true", help="备份并写入；默认只 dry-run")
    args = ap.parse_args()

    resolved_root = Path(args.resolved_root)
    raw_root = Path(args.raw_root)
    backup_root = Path(args.backup_root)
    names = _selected_dbs(args.db)
    print(f"mode={'WRITE' if args.write else 'DRY-RUN'} dbs={len(names)}")
    print(f"backup_root={backup_root}")

    failures = 0
    for name in names:
        db_path = resolved_root / f"{name}.db"
        raw_dir = raw_root / DB_RAW[name]
        if not db_path.is_file():
            print(f"[skip] {name}: missing {db_path}")
            failures += 1
            continue
        raw_quality, conflicts = read_raw_quality(raw_dir)
        stats = backfill_db(
            db_path, raw_quality, write=args.write, backup_dir=backup_root
        )
        print(
            f"[{'write' if args.write else 'dry'}] {name}: "
            f"raw={stats['raw']} resolved={stats['resolved']} "
            f"matched={stats['matched']} missing={stats['missing']} "
            f"updated={stats['updated']} non_null={stats['non_null_after']} "
            f"missing_cols={stats['missing_columns']} conflicts={conflicts}"
        )
        if stats["missing"]:
            print(f"  missing ids sample: {stats['missing_ids']}")
            failures += 1
    print(f"done failures={failures}")
    return 0 if failures == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
