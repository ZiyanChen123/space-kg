"""Helpers for creating and indexing evaluation run directories."""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

META_NAME = "meta.json"
INDEX_NAME = "index.jsonl"
QUESTIONS_NAME = "questions.jsonl"
SUMMARY_NAME = "summary.json"
SUB_DIRS = ("logs", "pairwise")

_REPO_ROOT = ROOT  # noqa: E402
def repo_root() -> Path:
    return _REPO_ROOT

def runs_root(root: Optional[Any] = None) -> Path:
    return Path(root) if root else _REPO_ROOT / "runs"

def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default

def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp, path)

def read_meta(run_dir: Path) -> Dict[str, Any]:
    data = read_json(Path(run_dir) / META_NAME, {})
    return data if isinstance(data, dict) else {}

def is_run_dir(path: Any) -> bool:
    return (Path(path) / META_NAME).is_file()

def ensure_run(
    run_dir: Any,
    run_id: Optional[str] = None,
    purpose: str = "",
    arms: Optional[Iterable[str]] = None,
    command: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """建好运行目录骨架并写 ``meta.json``（已存在则合并，不覆盖历史字段）。"""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in SUB_DIRS:
        (run_dir / name).mkdir(exist_ok=True)
    meta = read_meta(run_dir)
    meta.setdefault("run_id", run_id or run_dir.name)
    meta.setdefault("created_at", _now())
    meta["updated_at"] = _now()
    if purpose:
        meta["purpose"] = purpose
    if arms:
        merged = list(dict.fromkeys(list(meta.get("arms") or []) + list(arms)))
        meta["arms"] = merged
    if command:
        meta["command"] = command
    for key, value in (extra or {}).items():
        meta[key] = value
    write_json(run_dir / META_NAME, meta)
    return meta

def update_meta(run_dir: Any, **fields: Any) -> Dict[str, Any]:
    meta = read_meta(Path(run_dir))
    meta.update(fields)
    meta["updated_at"] = _now()
    write_json(Path(run_dir) / META_NAME, meta)
    return meta

def snapshot_questions(run_dir: Any, source: Any) -> Dict[str, Any]:
    """把题集原文件复制进运行目录，并在 meta 里记来源与哈希。"""
    source = Path(source)
    if not source.is_file():
        return {}
    run_dir = Path(run_dir)
    target = run_dir / QUESTIONS_NAME
    name = source.name
    if source.suffix.lower() == ".jsonl":
        shutil.copyfile(source, target)
    else:
        lines = [
            line.strip()
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        rows = [
            json.dumps({"id": f"Q{i:04d}", "question": question}, ensure_ascii=False)
            for i, question in enumerate(lines, 1)
        ]
        target.write_text("\n".join(rows) + "\n", encoding="utf-8")
    info = {
        "source": str(source),
        "name": name,
        "sha256": sha256_file(source),
        "snapshot_sha256": sha256_file(target),
        "bytes": target.stat().st_size,
    }
    update_meta(run_dir, questions=info)
    return info

def write_questions(run_dir: Any, rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """把内存里的题表写成 ``questions.jsonl`` 快照（内联单题或程序内生成题时用）。"""
    run_dir = Path(run_dir)
    payload = [
        {"id": str(r.get("id") or f"Q{i:04d}"), "question": str(r.get("question") or "")}
        for i, r in enumerate(rows, 1)
        if str(r.get("question") or "").strip()
    ]
    target = run_dir / QUESTIONS_NAME
    target.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in payload),
        encoding="utf-8",
    )
    info = {
        "source": "<inline>",
        "name": QUESTIONS_NAME,
        "sha256": sha256_file(target),
        "snapshot_sha256": sha256_file(target),
        "bytes": target.stat().st_size,
        "rows": len(payload),
    }
    update_meta(run_dir, questions=info)
    return info

def arm_file(run_dir: Any, arm: str) -> Path:
    return Path(run_dir) / f"{arm}.jsonl"

def summary_file(run_dir: Any) -> Path:
    return Path(run_dir) / SUMMARY_NAME

def index_path(root: Optional[Any] = None) -> Path:
    return runs_root(root) / INDEX_NAME

def _index_entry(run_dir: Path) -> Dict[str, Any]:
    meta = read_meta(run_dir)
    summary = read_json(summary_file(run_dir), {}) or {}
    arms = {}
    for arm in meta.get("arms") or []:
        payload = summary.get(arm) if isinstance(summary, dict) else None
        if isinstance(payload, dict):
            arms[arm] = {
                "questions": payload.get("questions"),
                "rows_usable": payload.get("rows_usable"),
                "assertion_support_rate": (
                    (payload.get("assertion_support_rate") or {}).get("mean")
                ),
                "qualified_rate": ((payload.get("qualified_rate") or {}).get("mean")),
            }
    return {
        "run_id": meta.get("run_id") or run_dir.name,
        "dir": str(run_dir),
        "created_at": meta.get("created_at"),
        "updated_at": meta.get("updated_at"),
        "purpose": meta.get("purpose", ""),
        "arms": list(meta.get("arms") or []),
        "questions": (meta.get("questions") or {}).get("source", ""),
        "questions_sha256": (meta.get("questions") or {}).get("sha256", ""),
        "metrics": arms,
    }

def register(run_dir: Any, root: Optional[Any] = None) -> bool:
    """把运行目录写进索引；不在 ``runs/`` 下或没有 meta 时跳过。"""
    run_dir = Path(run_dir).resolve()
    base = runs_root(root).resolve()
    try:
        run_dir.relative_to(base)
    except ValueError:
        return False
    if not is_run_dir(run_dir):
        return False
    base.mkdir(parents=True, exist_ok=True)
    entry = _index_entry(run_dir)
    entries = [
        row
        for row in read_index(root)
        if str(row.get("run_id")) != str(entry["run_id"])
    ]
    entries.append(entry)
    entries.sort(key=lambda r: str(r.get("run_id")))
    path = index_path(root)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in entries),
        encoding="utf-8",
    )
    return True

def read_index(root: Optional[Any] = None) -> List[Dict[str, Any]]:
    path = index_path(root)
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows

def scan_runs(root: Optional[Any] = None) -> List[Path]:
    base = runs_root(root)
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if p.is_dir() and is_run_dir(p))

def rebuild_index(root: Optional[Any] = None) -> int:
    runs = scan_runs(root)
    base = runs_root(root)
    base.mkdir(parents=True, exist_ok=True)
    entries = [_index_entry(p) for p in runs]
    entries.sort(key=lambda r: str(r.get("run_id")))
    index_path(root).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in entries),
        encoding="utf-8",
    )
    return len(entries)

__all__ = [
    "INDEX_NAME",
    "META_NAME",
    "QUESTIONS_NAME",
    "SUMMARY_NAME",
    "arm_file",
    "ensure_run",
    "index_path",
    "is_run_dir",
    "read_index",
    "read_meta",
    "rebuild_index",
    "register",
    "repo_root",
    "runs_root",
    "scan_runs",
    "sha256_file",
    "snapshot_questions",
    "summary_file",
    "update_meta",
    "write_json",
    "write_questions",
]