#!/usr/bin/env python
"""Export baseline indices to the units JSONL consumed by faithfulness audit."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

def _strip_ent(x: str) -> str:
    return str(x or "").strip().strip('"').strip("'").strip()

def _he_text(x: str) -> str:
    s = str(x or "")
    if s.startswith("<hyperedge>"):
        s = s[len("<hyperedge>"):]
    return _strip_ent(s)

def _keys(path: Path) -> Dict[str, str]:
    """GraphML <key id=... attr.name=...> -> attr.name。"""
    out: Dict[str, str] = {}
    for _, el in ET.iterparse(path, events=("start",)):
        if el.tag.split("}")[-1] == "key":
            out[el.attrib.get("id", "")] = el.attrib.get("attr.name", "")
    return out

def _edge_data(el: ET.Element, keys: Dict[str, str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ch in el:
        name = keys.get(ch.attrib.get("key", ""), "")
        if name:
            out[name] = ch.text or ""
    return out

def _split_sep(x: str) -> List[str]:
    return [p.strip() for p in str(x or "").split("<SEP>") if p.strip()]

def _tokens(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", str(s or "").lower()))

def _select_passages(chunks: Dict[str, Dict[str, Any]], ids: List[str],
                     query: str, max_chars: int, *, max_chunks: int = 4) -> str:
    """按与 unit 的词重叠选最相关的 chunk，避免实体把所有提及 chunk 拼成 100k+。

    实体节点常常挂着全文所有提及块；全拼既超 32B 上下文，也会把真正支持
    该描述的句子淹没。这里按 query 词重叠排序，取前 max_chunks 个，截到
    max_chars。
    """
    q = _tokens(query)
    scored: List[Tuple[int, str, str]] = []
    for c in ids:
        text = str((chunks.get(c) or {}).get("content") or "")
        if not text:
            continue
        score = len(q & _tokens(text)) if q else 0
        scored.append((score, c, text))
    if not scored:
        return ""
    scored.sort(key=lambda x: (-x[0], x[1]))
    out: List[str] = []
    total = 0
    for _, _, text in scored[:max_chunks]:
        if total >= max_chars:
            break
        room = max_chars - total
        piece = text[:room]
        out.append(piece)
        total += len(piece)
    return "\n\n".join(out).strip()

def _load_chunks(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}

def _sample(items: List[Dict[str, Any]], n: int, seed: int) -> List[Dict[str, Any]]:
    if not n or n >= len(items):
        return items
    return random.Random(seed).sample(items, n)

def export_hypergraphrag(index: Path, *, passage_chars: int,
                         sample_per_kind: int, seed: int) -> List[Dict[str, Any]]:
    graph = index / "graph_chunk_entity_relation.graphml"
    chunks_path = index / "kv_store_text_chunks.json"
    if not graph.exists():
        raise FileNotFoundError(graph)
    chunks = _load_chunks(chunks_path)
    keys = _keys(graph)
    limit = passage_chars if passage_chars and passage_chars > 0 else 12000
    groups: Dict[str, Dict[str, Any]] = {}
    entities: List[Dict[str, Any]] = []
    for _, el in ET.iterparse(graph, events=("end",)):
        tag = el.tag.split("}")[-1]
        if tag == "node":
            data = _edge_data(el, keys)
            if data.get("role") != "entity":
                continue
            name = _strip_ent(el.attrib.get("id", ""))
            if not name:
                continue
            desc = _strip_ent(data.get("description", ""))
            ids = _split_sep(data.get("source_id", ""))
            passage = _select_passages(chunks, ids, name + " " + desc, limit)
            if not passage:
                continue
            entities.append({
                "kind": "entity",
                "name": name,
                "type": _strip_ent(data.get("entity_type", "")),
                "description": desc,
                "source_files": [{"file": c, "chunk_ids": []} for c in ids],
                "passage": passage,
                "passage_source": "hypergraphrag_index",
            })
            continue
        if tag != "edge":
            continue
        s, t = el.attrib.get("source", ""), el.attrib.get("target", "")
        if s.startswith("<hyperedge>"):
            he, member = s, t
        elif t.startswith("<hyperedge>"):
            he, member = t, s
        else:
            continue
        text = _he_text(he)
        member = _strip_ent(member)
        if not text or not member:
            continue
        data = _edge_data(el, keys)
        g = groups.setdefault(text, {"members": set(), "chunks": set()})
        g["members"].add(member)
        g["chunks"].update(_split_sep(data.get("source_id", "")))
    items: List[Dict[str, Any]] = []
    for text, g in groups.items():
        members = sorted(g["members"])
        if len(members) < 2:
            continue
        ids = sorted(g["chunks"])
        passage = _select_passages(chunks, ids, text + " " + " ".join(members), limit)
        if not passage:
            continue
        items.append({
            "kind": "hyperedge",
            "entities": members,
            "description": text,
            "source_files": [{"file": c, "chunk_ids": []} for c in ids],
            "passage": passage,
            "passage_source": "hypergraphrag_index",
        })
    return (_sample(items, sample_per_kind, seed)
            + _sample(entities, sample_per_kind, seed))

def export_lightrag(index: Path, *, passage_chars: int,
                    sample_per_kind: int, seed: int) -> List[Dict[str, Any]]:
    graph = index / "graph_chunk_entity_relation.graphml"
    chunks_path = index / "kv_store_text_chunks.json"
    if not graph.exists():
        raise FileNotFoundError(graph)
    chunks = _load_chunks(chunks_path)
    keys = _keys(graph)
    limit = passage_chars if passage_chars and passage_chars > 0 else 12000
    seen: set = set()
    items: List[Dict[str, Any]] = []
    entities: List[Dict[str, Any]] = []
    seen_ent: set = set()
    chunk_re = re.compile(r"^(.*)-chunk-(\d+)$")
    for _, el in ET.iterparse(graph, events=("end",)):
        tag = el.tag.split("}")[-1]
        if tag == "node":
            name = _strip_ent(el.attrib.get("id", ""))
            if not name or name in seen_ent:
                continue
            data = _edge_data(el, keys)
            desc = _strip_ent(data.get("description", ""))
            ids = _split_sep(data.get("source_id", ""))
            passage = _select_passages(chunks, ids, name + " " + desc, limit)
            if not passage:
                continue
            seen_ent.add(name)
            entities.append({
                "kind": "entity",
                "name": name,
                "type": _strip_ent(data.get("entity_type", "")),
                "description": desc,
                "source_files": [],
                "passage": passage,
                "passage_source": "lightrag_index",
            })
            continue
        if tag != "edge":
            continue
        head = _strip_ent(el.attrib.get("source", ""))
        tail = _strip_ent(el.attrib.get("target", ""))
        if not (head and tail):
            continue
        data = _edge_data(el, keys)
        relation = (data.get("description") or data.get("keywords") or "related_to").strip()
        if not relation:
            relation = "related_to"
        relation = relation[:600]
        key = (head, relation, tail)
        if key in seen:
            continue
        seen.add(key)
        ids = _split_sep(data.get("source_id", ""))
        sources: List[Dict[str, Any]] = []
        for sid in ids:
            m = chunk_re.match(sid)
            if not m:
                continue
            sources.append({"file": m.group(1), "chunk_ids": [int(m.group(2))]})
        passage = _select_passages(chunks, ids, head + " " + relation + " " + tail, limit)
        if not passage:
            continue
        items.append({
            "kind": "binary",
            "head": head,
            "relation": relation,
            "tail": tail,
            "source_files": sources,
            "passage": passage,
            "passage_source": "lightrag_index",
        })
    return (_sample(items, sample_per_kind, seed)
            + _sample(entities, sample_per_kind, seed))

def main() -> int:
    ap = argparse.ArgumentParser(description="导出基线索引为 faithfulness_audit units JSONL")
    ap.add_argument("--format", required=True, choices=["hypergraphrag", "lightrag"])
    ap.add_argument("--index", required=True, help="索引目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-per-kind", type=int, default=500,
                    help="每种类型最多导出多少条；0 = 全量")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--passage-chars", type=int, default=0,
                    help="passage 上限；0 = 默认 12000。实体提及块可能很多，不要无上限")
    args = ap.parse_args()

    index = Path(args.index)
    try:
        if args.format == "hypergraphrag":
            items = export_hypergraphrag(index, passage_chars=args.passage_chars,
                                         sample_per_kind=args.sample_per_kind,
                                         seed=args.seed)
        else:
            items = export_lightrag(index, passage_chars=args.passage_chars,
                                    sample_per_kind=args.sample_per_kind,
                                    seed=args.seed)
    except FileNotFoundError as exc:
        print(f"[fail] 缺少索引文件: {exc}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    kinds: Dict[str, int] = {}
    with_passage = sum(1 for x in items if x.get("passage"))
    for x in items:
        kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    print(f"[out] {out}  units={len(items)}  by_kind={kinds}  with_passage={with_passage}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
