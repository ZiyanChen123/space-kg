"""JSON / SQLite 知识图谱的统一读写入口。

调用方只需把路径交给 :func:`load_kg` / :func:`save_kg`，后缀决定后端：

* ``.db`` / ``.sqlite`` / ``.sqlite3`` → :class:`SQLiteKGStore`
* ``.json`` → 原有 JSON 文件
* 不带后缀 → 先找同名 ``.db``，再找 ``.json``（默认偏好数据库）

这样既能把新构建切到数据库，又能让所有旧的 ``--kg xxx.json`` 命令继续工作。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .sqlite_store import SQLiteKGStore

DB_SUFFIXES = (".db", ".sqlite", ".sqlite3")
JSON_SUFFIXES = (".json",)

ROOT_DIR = Path(__file__).resolve().parents[2]


def is_db_path(path: str | os.PathLike[str]) -> bool:
    return Path(path).suffix.lower() in DB_SUFFIXES


def is_json_path(path: str | os.PathLike[str]) -> bool:
    return Path(path).suffix.lower() in JSON_SUFFIXES


def sibling_db(path: str | os.PathLike[str]) -> Path:
    """``a.json`` ↔ ``a.db``。"""
    p = Path(path)
    return p.with_suffix(".db") if p.suffix.lower() in JSON_SUFFIXES else p


def sibling_json(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    return p.with_suffix(".json") if is_db_path(p) else p


def resolve_kg_path(
    name: str | os.PathLike[str],
    *,
    kg_dir: str | os.PathLike[str] | None = None,
    prefer: str = "sqlite",
) -> Path:
    """把用户给的图谱名解析成实际文件路径。

    * 绝对/相对路径且存在 → 原样返回；
    * 带后缀 → 在 ``kg_dir`` 与仓库根下查找；
    * 不带后缀 → 按 ``prefer`` 依次尝试 ``.db`` / ``.json``。
    """
    raw = str(name or "").strip()
    if not raw:
        raise FileNotFoundError("知识图谱名为空")
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p

    candidates: List[Path] = []
    bases = []
    if kg_dir is not None:
        bases.append(Path(kg_dir))
    bases.append(ROOT_DIR)
    suffixes = list(DB_SUFFIXES) + list(JSON_SUFFIXES) if not p.suffix else [""]
    if not p.suffix and prefer == "json":
        suffixes = list(JSON_SUFFIXES) + list(DB_SUFFIXES)

    for base in bases:
        if p.suffix:
            candidates.append(base / p)
        else:
            candidates.extend(base / f"{p.name}{suf}" for suf in suffixes)
        candidates.append(base / p)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"知识图谱不存在: {raw}（查找目录: {[str(b) for b in bases]}）")


def existing_kg_path(path: str | os.PathLike[str], *, prefer: str = "sqlite") -> Optional[Path]:
    """返回实际存在的同名图谱文件（``a.json`` ↔ ``a.db``）；都没有则 ``None``。

    迁移期间调用方常把 ``kg_global_Q8.json`` 写死，而生产目录里已经是 ``.db``。
    这个函数让这类脚本在不改参数的情况下继续工作。
    """
    p = Path(path)
    if p.exists():
        return p
    if p.suffix.lower() in DB_SUFFIXES:
        candidates = [p.with_suffix(s) for s in JSON_SUFFIXES]
    elif p.suffix.lower() in JSON_SUFFIXES:
        candidates = [p.with_suffix(s) for s in DB_SUFFIXES]
    else:
        suffixes = (
            list(DB_SUFFIXES) + list(JSON_SUFFIXES)
            if prefer != "json"
            else list(JSON_SUFFIXES) + list(DB_SUFFIXES)
        )
        candidates = [p.with_name(p.name + s) for s in suffixes]
    return next((c for c in candidates if c.exists()), None)


def load_kg(path: str | os.PathLike[str]) -> Dict[str, Any]:
    """按后缀读取图谱；数据库与 JSON 返回同构 dict。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"知识图谱不存在: {p}")
    if is_db_path(p):
        with SQLiteKGStore(p, create=False) as store:
            return store.load()
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_kg(data: Dict[str, Any], path: str | os.PathLike[str]) -> Path:
    """按后缀写入图谱；JSON 采用原子替换。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if is_db_path(p):
        store = SQLiteKGStore(p)
        try:
            store.replace_all(data)
        finally:
            store.close()
        return p

    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


def load_kg_any(path: str | os.PathLike[str]) -> Tuple[Dict[str, Any], Path]:
    """读取图谱并返回实际使用的路径（给日志/元数据用）。"""
    p = Path(path)
    if p.exists():
        return load_kg(p), p
    alt = sibling_db(p) if is_json_path(p) else sibling_json(p)
    if alt.exists():
        return load_kg(alt), alt
    raise FileNotFoundError(f"知识图谱不存在: {p}")


def import_json(
    json_path: str | os.PathLike[str],
    db_path: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
    verify: bool = True,
) -> SQLiteKGStore:
    """JSON → SQLite；``overwrite`` 控制是否覆盖已有数据库。

    默认做一次字段级往返校验，任何差异都会抛 ``ValueError``，
    避免把有损迁移静默写进生产目录。
    """
    src = Path(json_path)
    target = Path(db_path) if db_path else sibling_db(src)
    if target.exists():
        if not overwrite:
            raise FileExistsError(f"目标数据库已存在: {target}")
        target.unlink()
    store = SQLiteKGStore.from_json(src, target)
    if verify:
        ok, problems = store.verify_against(json.loads(src.read_text(encoding="utf-8")))
        if not ok:
            store.close()
            target.unlink(missing_ok=True)
            raise ValueError("JSON→SQLite 往返校验失败: " + "; ".join(problems[:5]))
    return store


def export_json(
    db_path: str | os.PathLike[str],
    json_path: str | os.PathLike[str] | None = None,
    *,
    indent: int = 2,
    verify: bool = True,
) -> Path:
    """SQLite → JSON；默认写到同名 ``.json``。"""
    src = Path(db_path)
    target = Path(json_path) if json_path else sibling_json(src)
    with SQLiteKGStore(src, create=False) as store:
        out = store.to_json(target, indent=indent)
        if verify:
            ok, problems = store.verify_against(json.loads(target.read_text(encoding="utf-8")))
            if not ok:
                raise ValueError("SQLite→JSON 校验失败: " + "; ".join(problems[:5]))
    return out


def mirror_json(
    data: Dict[str, Any],
    db_path: str | os.PathLike[str],
    json_path: str | os.PathLike[str] | None = None,
) -> Optional[Path]:
    """DB 落库后按需额外导出一份 JSON（配置开关控制，默认关闭）。"""
    target = Path(json_path) if json_path else sibling_json(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return target


def list_kg_files(directory: str | os.PathLike[str], pattern: str = "kg_global*") -> List[Path]:
    """列出目录下可用的图谱文件；同名 ``.db`` 优先、跳过对应 JSON。"""
    d = Path(directory)
    if not d.exists():
        return []
    files: Dict[str, Path] = {}
    for suffix in (*DB_SUFFIXES, *JSON_SUFFIXES):
        for p in d.glob(f"{pattern}{suffix}"):
            stem = p.stem
            if stem not in files or is_db_path(p):
                files[stem] = p
    return sorted(files.values(), key=lambda p: p.stem)


def compare_graphs(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> Tuple[bool, List[str]]:
    """跨格式比较两张图是否字段级等价。"""
    da, db = load_kg(a), load_kg(b)
    problems: List[str] = []
    if set(da) != set(db):
        problems.append(f"顶层键不同: {sorted(da)} vs {sorted(db)}")
    for key in sorted(set(da) | set(db)):
        if da.get(key) != db.get(key):
            if isinstance(da.get(key), list) and isinstance(db.get(key), list):
                problems.append(f"{key}: 长度 {len(da.get(key, []))} vs {len(db.get(key, []))}")
            else:
                problems.append(f"{key}: 内容不同")
    return not problems, problems


__all__ = [
    "load_kg",
    "load_kg_any",
    "save_kg",
    "import_json",
    "export_json",
    "mirror_json",
    "resolve_kg_path",
    "existing_kg_path",
    "list_kg_files",
    "compare_graphs",
    "is_db_path",
    "is_json_path",
    "sibling_db",
    "sibling_json",
    "DB_SUFFIXES",
    "JSON_SUFFIXES",
    "ROOT_DIR",
]
