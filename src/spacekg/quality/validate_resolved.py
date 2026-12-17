"""resolved-graph 契约校验：检查 bundle/DB 的覆盖、端点、日志与计数不变量。"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from spacekg.kg.storage import load_resolved_kg

def _raw_units(raw_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(raw_dir.glob("*.json")):
        if path.name.endswith(".error.json") or path.name in {"build_summary.json", "manifest.json"}:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for kind, key in (("entity", "entities"), ("relation", "binary_relations"), ("hyperedge", "hyperedges")):
            for item in data.get(key) or []:
                rows.append({"raw_kind": kind, "raw_id": str(item.get("id") or ""), "raw": item})
    return rows

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--raw", default="", help="可选：raw 目录，用于 evidence 保留检查")
    args = ap.parse_args()

    db_path = Path(args.db)
    data = load_resolved_kg(db_path, include_raw=True, include_rejected=True)
    failures: List[str] = []
    summary: Dict[str, Any] = {}

    if data.get("contract") != "resolved-graph":
        failures.append(f"contract={data.get('contract')!r}")

    units = data["entity_units"] + data["relation_units"] + data["hyperedge_units"]
    unit_ids = {u["id"] for u in units}
    raw_units = data.get("raw_units") or []
    id_map = data.get("id_map") or []
    raw_keys = {(r["raw_kind"], r["raw_id"]) for r in raw_units}
    map_keys = {(r["raw_kind"], r["raw_id"]) for r in id_map}
    summary["units"] = Counter(u["kind"] for u in units)
    summary["raw_units"] = len(raw_keys)
    summary["id_map"] = len(map_keys)

    missing_map = raw_keys - map_keys
    extra_map = map_keys - raw_keys
    if missing_map:
        failures.append(f"id_map missing {len(missing_map)}: {sorted(missing_map)[:5]}")
    if extra_map:
        failures.append(f"id_map extra {len(extra_map)}: {sorted(extra_map)[:5]}")

    bad_canonical = [r for r in id_map if r.get("canonical_id") and r["canonical_id"] not in unit_ids]
    if bad_canonical:
        failures.append(f"id_map canonical missing {len(bad_canonical)}: {bad_canonical[:3]}")

    names = {str(n["name"]).strip().lower() for n in data["knowledge_nodes"]}
    bad_rel = [
        r for r in data["binary_relations"]
        if str(r["head"]).strip().lower() not in names or str(r["tail"]).strip().lower() not in names
    ]
    bad_mem = [
        h for h in data["hyperedges"]
        if any(str(m).strip().lower() not in names for m in (h.get("entities") or []))
    ]
    if bad_rel:
        failures.append(f"dangling legacy relations {len(bad_rel)}")
    if bad_mem:
        failures.append(f"dangling legacy hyperedge members {len(bad_mem)}")

    active_entity_name = {
        str(u["id"]): str((u.get("canonical") or {}).get("name") or "")
        for u in data["entity_units"]
        if (u.get("status") or "active") == "active"
    }
    bad_refs: List[str] = []
    for u in data["relation_units"]:
        if (u.get("status") or "active") != "active":
            continue
        for side in ("head", "tail"):
            eid = str(u.get(f"{side}_id") or "")
            name = str(u.get(f"{side}_name") or "")
            canonical = active_entity_name.get(eid)
            if not eid or canonical is None or canonical.strip().lower() != name.strip().lower():
                bad_refs.append(
                    f"{u.get('id')}:{side} id={eid!r} name={name!r} canonical={canonical!r}"
                )
    for u in data["hyperedge_units"]:
        if (u.get("status") or "active") != "active":
            continue
        for member in u.get("members") or []:
            eid = str(member.get("entity_id") or "")
            name = str(member.get("entity_name") or "")
            canonical = active_entity_name.get(eid)
            if not eid or canonical is None or canonical.strip().lower() != name.strip().lower():
                bad_refs.append(
                    f"{u.get('id')}:member id={eid!r} name={name!r} canonical={canonical!r}"
                )
    if bad_refs:
        failures.append(f"endpoint id/name mismatch {len(bad_refs)}: {bad_refs[:3]}")

    paper_entities: Dict[str, set] = {}
    for r in raw_units:
        if r.get("raw_kind") == "entity":
            paper_entities.setdefault(str(r.get("paper_id") or ""), set()).add(
                str(r.get("raw_id") or "")
            )
    if paper_entities:
        bad_paper_refs: List[str] = []

        def _obs_list(unit: Dict[str, Any]):
            for sf in unit.get("source_files") or []:
                for chunk in sf.get("chunks") or []:
                    for obs in chunk.get("observations") or []:
                        if isinstance(obs, dict):
                            yield obs

        for u in data["relation_units"]:
            if (u.get("status") or "active") != "active":
                continue
            for obs in _obs_list(u):
                pid = str(obs.get("paper_id") or "")
                ex = obs.get("extraction") or {}
                for key in ("head_raw_id", "tail_raw_id"):
                    rid = str(ex.get(key) or "")
                    if rid and rid not in paper_entities.get(pid, set()):
                        bad_paper_refs.append(f"{u.get('id')}:{key}={rid} paper={pid}")
        for u in data["hyperedge_units"]:
            if (u.get("status") or "active") != "active":
                continue
            for obs in _obs_list(u):
                pid = str(obs.get("paper_id") or "")
                for rid in (obs.get("extraction") or {}).get("member_raw_ids") or []:
                    rid = str(rid or "")
                    if rid and rid not in paper_entities.get(pid, set()):
                        bad_paper_refs.append(f"{u.get('id')}:member={rid} paper={pid}")
        if bad_paper_refs:
            failures.append(
                f"endpoint raw id 不属于该论文 {len(bad_paper_refs)}: {bad_paper_refs[:3]}"
            )

    merge_ids = {m["merge_id"] for m in data.get("merge_log") or []}
    conflict_ids = {c["conflict_id"] for c in data.get("conflict_log") or []}
    bad_merge = [
        m for u in units for m in (u.get("merged_from") or [])
        if m.get("merge_id") not in merge_ids
    ]
    bad_conflict = [
        c for u in units for c in (u.get("conflicts") or [])
        if c.get("conflict_id") not in conflict_ids
    ]
    if bad_merge:
        failures.append(f"merged_from without merge_log {len(bad_merge)}")
    if bad_conflict:
        failures.append(f"conflicts without conflict_log {len(bad_conflict)}")

    observation_ids = [
        o for u in units for o in (u.get("observations") or [])
    ]
    if len(observation_ids) != len(set(observation_ids)):
        failures.append("duplicate observation ids across units")
    summary["observations"] = len(set(observation_ids))
    if len(set(observation_ids)) != len(raw_keys):
        failures.append(f"observation count {len(set(observation_ids))} != raw units {len(raw_keys)}")

    if args.raw:
        raw_units_rows = _raw_units(Path(args.raw))
        evidence = []
        descriptions = []
        for row in raw_units_rows:
            raw = row["raw"]
            text = str(raw.get("evidence_sentence") or raw.get("evidence") or "").strip()
            if text:
                evidence.append(text)
            desc = str(raw.get("description") or "").strip()
            if desc:
                descriptions.append(desc)
        observations = []
        obs_descriptions = []
        for unit in units:
            for sf in unit.get("source_files") or []:
                for chunk in sf.get("chunks") or []:
                    for obs in chunk.get("observations") or []:
                        if isinstance(obs, dict):
                            observations.append(str(obs.get("evidence") or ""))
                            obs_descriptions.append(str(obs.get("description") or ""))
        missing = [text for text in evidence if text not in observations]
        missing_desc = [text for text in descriptions if text not in obs_descriptions]
        summary["evidence_nonempty"] = len(evidence)
        summary["evidence_missing"] = len(missing)
        summary["description_nonempty"] = len(descriptions)
        summary["description_missing"] = len(missing_desc)
        if missing:
            failures.append(f"raw evidence missing {len(missing)}: {missing[:2]}")
        if missing_desc:
            failures.append(f"raw description missing {len(missing_desc)}: {missing_desc[:2]}")

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        legacy_counts = {
            table: con.execute(f"select count(*) from {table}").fetchone()[0]
            for table in ("entities", "relations", "hyperedges", "hyperedge_members", "resolution_map")
        }
        summary["legacy_counts"] = legacy_counts
        if legacy_counts["entities"] != len(data["knowledge_nodes"]):
            failures.append(
                f"legacy entities {legacy_counts['entities']} != knowledge_nodes {len(data['knowledge_nodes'])}"
            )
        if legacy_counts["relations"] != len(data["binary_relations"]):
            failures.append(
                f"legacy relations {legacy_counts['relations']} != binary_relations {len(data['binary_relations'])}"
            )
        if legacy_counts["hyperedges"] != len(data["hyperedges"]):
            failures.append(
                f"legacy hyperedges {legacy_counts['hyperedges']} != hyperedges {len(data['hyperedges'])}"
            )
    finally:
        con.close()

    sample = data["entity_units"][0] if data["entity_units"] else {}
    for key in ("properties", "quality", "observations", "merged_from", "canonical"):
        if key not in sample:
            failures.append(f"entity missing {key}")
    if sample:
        sf = (sample.get("source_files") or [{}])[0]
        chunk = (sf.get("chunks") or [{}])[0]
        obs = (chunk.get("observations") or [None])[0]
        if not isinstance(obs, dict) or "evidence" not in obs:
            failures.append("document form source_files does not embed observation object")

    result = {
        "db": str(db_path),
        "ok": not failures,
        "failures": failures,
        "summary": summary,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not failures else 1

if __name__ == "__main__":
    raise SystemExit(main())
