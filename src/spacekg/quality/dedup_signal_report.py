"""实体去重信号盘点：本体覆盖率、同名同类型候选对的 can/cannot-link 分布。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from spacekg.agents.entity_identity import sense_hash
from spacekg.evalkit.json_utils import iter_jsonl
from spacekg.kg.storage import RawStore

def load_decisions(path: Path) -> dict[tuple[str, str, str], dict]:
    table: dict[tuple[str, str, str], dict] = {}
    if not path.is_file():
        return table
    for line in iter_jsonl(path.read_text(encoding="utf-8")):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = str(row.get("k") or "").split("|")
        value = row.get("v") or {}
        if len(key) >= 3 and isinstance(value, dict) and value:
            table[(key[0], key[1], key[2])] = value
    return table

def main() -> int:
    ap = argparse.ArgumentParser(description="entity dedup signal inventory")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--decisions", default="cache/normalization/decisions.jsonl")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    decisions = load_decisions(Path(args.decisions))
    entities = []
    papers = 0
    for rec in RawStore(Path(args.raw)).iter_records():
        papers += 1
        stem = Path(rec.source_file).stem
        for e in rec.entities:
            name = str(e.get("name") or "").strip()
            etype = str(e.get("type") or "Other").upper().strip()
            desc = str(e.get("description") or "")
            evid = str(e.get("evidence_sentence") or "")
            sense = sense_hash(name, etype, f"{desc} {evid}")
            value = decisions.get((name.lower().strip(), etype, sense)) or {}
            entities.append(
                {
                    "paper": stem,
                    "name": name,
                    "type": etype,
                    "ontology_id": str(value.get("ontology_id") or ""),
                    "status": str(value.get("status") or "unmapped"),
                }
            )

    mapped = sum(1 for e in entities if e["ontology_id"])
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entities:
        groups[(e["name"].lower(), e["type"])].append(e)

    pair_counts = Counter()
    type_stats: dict[str, Counter] = defaultdict(Counter)
    for (name, etype), members in groups.items():
        if len(members) < 2:
            continue
        type_stats[etype]["groups"] += 1
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i]["ontology_id"], members[j]["ontology_id"]
                if a and b and a == b:
                    kind = "same_ontology"
                elif a and b and a != b:
                    kind = "ontology_conflict"
                elif not a and not b:
                    kind = "both_unmapped"
                else:
                    kind = "one_unmapped"
                pair_counts[kind] += 1
                type_stats[etype][kind] += 1

    report = {
        "raw_dir": args.raw,
        "decisions": args.decisions,
        "papers": papers,
        "entities": len(entities),
        "ontology_mapped": mapped,
        "ontology_ratio": round(mapped / len(entities), 4) if entities else 0.0,
        "same_name_type_groups": sum(1 for m in groups.values() if len(m) > 1),
        "max_group_size": max((len(m) for m in groups.values()), default=0),
        "pairs": dict(pair_counts),
        "pairs_total": sum(pair_counts.values()),
        "by_type": {
            t: dict(c) for t, c in sorted(type_stats.items(), key=lambda x: -sum(x[1].values()))
        },
    }
    print(json.dumps({k: v for k, v in report.items() if k != "by_type"}, ensure_ascii=False, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[report] -> {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

