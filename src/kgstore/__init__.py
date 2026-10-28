"""kgstore — 知识图谱的 SQLite 持久化与格式互转。

典型用法::

    from src.kgstore import load_kg, save_kg, SQLiteKGStore

    kg = load_kg("data/final/kg_global_Q8.db")   # 或 .json
    save_kg(kg, "data/final/kg_global_Q8.db")

命令行::

    python -m src.kgstore convert data/final/kg_global_Q8.json
    python -m src.kgstore export  data/final/kg_global_Q8.db
    python -m src.kgstore verify  data/final/kg_global_Q8.db data/final/kg_global_Q8.json
"""

from .io import (
    DB_SUFFIXES,
    JSON_SUFFIXES,
    compare_graphs,
    existing_kg_path,
    export_json,
    import_json,
    is_db_path,
    is_json_path,
    list_kg_files,
    load_kg,
    load_kg_any,
    mirror_json,
    resolve_kg_path,
    save_kg,
    sibling_db,
    sibling_json,
)
from .sqlite_store import SCHEMA_VERSION, EntityHit, SQLiteKGStore

__all__ = [
    "SQLiteKGStore",
    "EntityHit",
    "SCHEMA_VERSION",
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
]
