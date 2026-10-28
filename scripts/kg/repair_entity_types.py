#!/usr/bin/env python
"""repair_entity_types.py — 把 KG 里**体系外的实体类型**收敛回兜底类别 ``Other``。

背景：修正流程（``agent/core/evaluation.py`` 的 ``CorrectionOutput.entity_type``）此前
没有类型校验，LLM 在重写 MEDIUM 项时吐回的 ``TIME_POINT`` / ``MeasurementMethod`` /
``organic_substrate`` 这类词被原样写进了实体。代码侧已经修好（唯一出口在
``agent/data_types.py::_canonical_entity_type``），本脚本负责把**已经产出**的图上
残留的越界类型就地改回来。

改什么：只动 ``knowledge_nodes[].type`` 与 ``hyperedges[].entity_types[]``，
超出 12 类 + ``Other`` 的一律记成 ``Other``；大小写变体（``Phenotype`` → ``PHENOTYPE``）
也一并收敛。改过的对象在 ``properties.type_repair`` 里留原值，可回溯。

不碰：``binary_relations`` 的 ``head_type`` / ``tail_type``（那是关系端的快照，
由各自的修复流程处理）；``kg_global_KARMA.json``（KARMA 本体输出的格式不同，
且集群上可能正在写）。

用法::

    python scripts/kg/repair_entity_types.py                    # 干跑：只报会改什么
    python scripts/kg/repair_entity_types.py --apply            # 备份后写入
    python scripts/kg/repair_entity_types.py --dir data/final --pattern "kg_global_*.json" --apply
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent.config import get_config, normalize_entity_type  # noqa: E402
from src.kgstore import load_kg, save_kg  # noqa: E402

#: 不动的文件（KARMA 输出、备份快照）；按 stem 比较，.json/.db 都跳过
SKIP_STEMS = {"kg_global_KARMA"}


def repair_document(doc: Dict) -> Tuple[int, Counter]:
    """就地收敛类型；返回 (改动条数, 越界类型计数)。"""
    changed = 0
    seen: Counter = Counter()

    for ent in doc.get("knowledge_nodes", []) or []:
        if not isinstance(ent, dict):
            continue
        raw = ent.get("type")
        canonical = normalize_entity_type(raw)
        if canonical is None:
            canonical = get_config().fallback_entity_type
        if raw != canonical:
            seen[str(raw)] += 1
            ent.setdefault("properties", {})["type_repair"] = {
                "original_type": raw,
                "repaired_to": canonical,
            }
            ent["type"] = canonical
            changed += 1

    for he in doc.get("hyperedges", []) or []:
        if not isinstance(he, dict):
            continue
        types = he.get("entity_types")
        if not isinstance(types, list):
            continue
        new_types: List[str] = []
        dirty = False
        for t in types:
            canonical = normalize_entity_type(t) or get_config().fallback_entity_type
            if t != canonical:
                seen[str(t)] += 1
                dirty = True
            new_types.append(canonical)
        if dirty:
            he.setdefault("properties", {})["entity_types_repaired"] = True
            he["entity_types"] = new_types
            changed += 1

    return changed, seen


def _backup(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak_dir = path.parent / "_bak_type_repair"
    bak_dir.mkdir(exist_ok=True)
    target = bak_dir / f"{path.name}.{stamp}.bak"
    shutil.copy2(path, target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="把 KG 里体系外的实体类型改回兜底类别 Other")
    parser.add_argument("--dir", default="data/final", help="KG 所在目录（默认 data/final）")
    parser.add_argument(
        "--pattern",
        default="kg_global_*.db",
        help="文件名通配（默认 kg_global_*.db；找不到时自动试另一后缀）",
    )
    parser.add_argument("--apply", action="store_true", help="真正写入（默认干跑）")
    args = parser.parse_args()

    base = Path(args.dir)
    if not base.is_absolute():
        base = ROOT / base
    files = sorted(p for p in base.glob(args.pattern) if p.is_file() and p.stem not in SKIP_STEMS)
    if not files and args.pattern.endswith((".json", ".db")):
        alt = (
            args.pattern[:-5] + ".db"
            if args.pattern.endswith(".json")
            else args.pattern[:-3] + ".json"
        )
        files = sorted(p for p in base.glob(alt) if p.is_file() and p.stem not in SKIP_STEMS)
    if not files:
        print(f"[WARN] {base} 下没有匹配 {args.pattern} 的文件")
        return 1

    print(f"扫描 {len(files)} 个文件（{'写入' if args.apply else '干跑'}）\n")
    total_changed = 0
    for path in files:
        size_mb = path.stat().st_size / 1024 / 1024
        try:
            doc = load_kg(path)
        except Exception as exc:  # noqa: BLE001
            print(f"  [SKIP] {path.name}: 读取失败 {exc}")
            continue

        changed, seen = repair_document(doc)
        total_changed += changed
        if not changed:
            print(f"  [ OK ] {path.name:<34} ({size_mb:5.1f} MB) 无越界类型")
            continue

        detail = ", ".join(f"{k}×{v}" for k, v in seen.most_common())
        print(f"  [FIX ] {path.name:<34} ({size_mb:5.1f} MB) 改 {changed} 条 | {detail}")

        if args.apply:
            bak = _backup(path)
            save_kg(doc, path)
            print(f"         备份 → {bak.relative_to(base)}")

    print(f"\n合计改动 {total_changed} 条")
    if not args.apply and total_changed:
        print("这是干跑。确认无误后加 --apply 写入（会先备份到 _bak_type_repair/）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
