"""从双方未映射的同名同类型难例中分层抽样，生成盲审清单。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import json
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from spacekg.agents.config import entity_compare_key, normalize_entity_type

RAW = ROOT / "data/graph/raw/P4_I1_clean"
DB = ROOT / "archive/20261113_smoke_and_old_resolve/old_resolve/P4_I1_resolved_cachecheck.db"
OUT = ROOT / "runs/dedup_audit_20261113"
SEED = 20261113
N_PER_BUCKET = 30

def main() -> int:
    con = sqlite3.connect(DB)
    cur = con.cursor()
    id_map = {str(a): str(b or "") for a, b in cur.execute("select raw_id,canonical_id from id_map where raw_kind='entity'")}
    c_oid = {
        str(a): ("" if str(b or "") in {"", "N/A"} else str(b))
        for a, b in cur.execute("select id,normalized_id from entities")
    }
    con.close()

    rows = []
    for p in sorted(RAW.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for k, e in enumerate(data.get("entities") or []):
            name = str(e.get("name") or "").strip()
            if not name:
                continue
            rid = str(e.get("id") or f"{p.stem}#{k}")
            etype = normalize_entity_type(str(e.get("type") or ""))
            canon = id_map.get(rid, "")
            rows.append(
                {
                    "raw_id": rid,
                    "name": name,
                    "type": etype,
                    "key": entity_compare_key(name),
                    "description": str(e.get("description") or ""),
                    "evidence": str(e.get("evidence_sentence") or ""),
                    "paper": p.stem,
                    "canonical_oid": c_oid.get(canon, "") if canon else "",
                }
            )

    freq = Counter((r["key"], r["type"]) for r in rows)
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["key"], r["type"])].append(i)

    buckets: dict[str, list[tuple[int, int]]] = {"rare": [], "medium": [], "frequent": []}
    for (_key, _type), members in groups.items():
        if len(members) < 2:
            continue
        hard = [i for i in members if not rows[i]["canonical_oid"]]
        if len(hard) < 2:
            continue
        n = freq[(_key, _type)]
        bucket = "rare" if n == 2 else ("medium" if n <= 5 else "frequent")
        for a in range(len(hard)):
            for b in range(a + 1, len(hard)):
                buckets[bucket].append((hard[a], hard[b]))

    rng = random.Random(SEED)
    picked: list[tuple[str, int, int]] = []
    for bucket, pairs in buckets.items():
        rng.shuffle(pairs)
        for pair in pairs[:N_PER_BUCKET]:
            picked.append((bucket, pair[0], pair[1]))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "audit_pairs.jsonl", "w", encoding="utf-8") as f:
        for pid, (_bucket, i, j) in enumerate(picked, 1):
            a, b = rows[i], rows[j]
            f.write(
                json.dumps(
                    {
                        "pair_id": pid,
                        "name": a["name"],
                        "type": a["type"],
                        "paper_a": a["paper"],
                        "paper_b": b["paper"],
                        "evidence_a": a["evidence"],
                        "evidence_b": b["evidence"],
                        "description_a": a["description"],
                        "description_b": b["description"],
                        "raw_id_a": a["raw_id"],
                        "raw_id_b": b["raw_id"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    with open(OUT / "audit_compact.txt", "w", encoding="utf-8") as f:
        for pid, (_bucket, i, j) in enumerate(picked, 1):
            a, b = rows[i], rows[j]
            f.write(f"#{pid:03d} [{a['type']}] {a['name']}  | A:{a['paper']} B:{b['paper']}\n")
            f.write(f"  A desc: {a['description'][:120].replace(chr(10), ' ')}\n")
            f.write(f"  A evid: {a['evidence'][:320].replace(chr(10), ' ')}\n")
            f.write(f"  B desc: {b['description'][:120].replace(chr(10), ' ')}\n")
            f.write(f"  B evid: {b['evidence'][:320].replace(chr(10), ' ')}\n")

    print(f"[audit] hard pairs {sum(len(v) for v in buckets.values())}")
    print(f"[audit] picked {len(picked)} -> {OUT / 'audit_pairs.jsonl'}")
    print(f"[audit] compact -> {OUT / 'audit_compact.txt'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

