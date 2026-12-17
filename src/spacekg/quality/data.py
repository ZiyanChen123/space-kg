"""统一图谱结构与分块回溯。定义 Node/Edge/Hyperedge/Graph 与 ChunkStore。"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from spacekg.agents.data_types import get_source_entries, normalize_source_files

def _json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default

def _aliases(raw: Any) -> List[str]:
    vals = _json(raw, [])
    if not isinstance(vals, list):
        vals = [vals]
    out = []
    for x in vals:
        x = str(x or "").strip()
        if x and x not in out:
            out.append(x)
    return out

@dataclass
class Node:
    id: str
    name: str
    type: str = ""
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    source_files: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def keys(self) -> List[str]:
        out = [self.name] + list(self.aliases)
        seen, vals = set(), []
        for x in out:
            k = x.lower().strip()
            if k and k not in seen:
                seen.add(k)
                vals.append(k)
        return vals

@dataclass
class Edge:
    id: str
    head: str
    relation: str
    tail: str
    head_type: str = ""
    tail_type: str = ""
    evidence: str = ""
    confidence: Optional[float] = None
    source_files: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        return (self.head.lower().strip(), self.relation.lower().strip(), self.tail.lower().strip())

@dataclass
class Hyperedge:
    id: str
    members: List[str]
    description: str = ""
    evidence: str = ""
    source_files: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        return tuple(sorted(m.lower().strip() for m in self.members if m))

@dataclass
class Graph:
    name: str
    nodes: List[Node]
    edges: List[Edge]
    hyperedges: List[Hyperedge]
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.node_by_id = {n.id: n for n in self.nodes}
        self.alias: Dict[str, List[Node]] = {}
        for n in self.nodes:
            for k in n.keys:
                self.alias.setdefault(k, []).append(n)
        self.incident: Dict[str, List[Edge]] = {}
        for e in self.edges:
            self.incident.setdefault(e.head.lower(), []).append(e)
            self.incident.setdefault(e.tail.lower(), []).append(e)
        self.hyper_incident: Dict[str, List[Hyperedge]] = {}
        for h in self.hyperedges:
            for m in h.members:
                self.hyper_incident.setdefault(m.lower(), []).append(h)

def _source_files(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    return normalize_source_files(get_source_entries(row))

def _node(row: Dict[str, Any]) -> Node:
    return Node(
        id=str(row.get("id") or row.get("name") or ""),
        name=str(row.get("name") or ""),
        type=str(row.get("type") or ""),
        description=str(row.get("description") or row.get("evidence_sentence") or ""),
        aliases=_aliases(row.get("original_names")),
        source_files=_source_files(row),
        raw=row,
    )

def _edge(row: Dict[str, Any]) -> Edge:
    conf = row.get("confidence")
    try:
        conf = float(conf) if conf is not None and conf != "" else None
    except (TypeError, ValueError):
        conf = None
    return Edge(
        id=str(row.get("id") or ""),
        head=str(row.get("head") or ""),
        relation=str(row.get("relation") or ""),
        tail=str(row.get("tail") or ""),
        head_type=str(row.get("head_type") or ""),
        tail_type=str(row.get("tail_type") or ""),
        evidence=str(row.get("evidence_sentence") or row.get("evidence") or ""),
        confidence=conf,
        source_files=_source_files(row),
        raw=row,
    )

def _hyper(row: Dict[str, Any], members: Optional[Iterable[str]] = None) -> Hyperedge:
    if members is None:
        vals = (
            row.get("members")
            or row.get("entities")
            or row.get("entity_names")
            or (row.get("properties") or {}).get("entity_names")
            or []
        )
        if isinstance(vals, str):
            vals = _json(vals, [])
        members = [str(x) for x in vals if str(x or "").strip()]
    return Hyperedge(
        id=str(row.get("id") or ""),
        members=list(members),
        description=str(row.get("description") or row.get("statement") or ""),
        evidence=str(row.get("evidence") or ""),
        source_files=_source_files(row),
        raw=row,
    )

def load_unified_json(path: Path, name: str) -> Graph:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        data = {"knowledge_nodes": data}
    nodes = [_node(x) for x in data.get("knowledge_nodes") or data.get("entities") or []]
    edges = [_edge(x) for x in data.get("binary_relations") or data.get("relations") or []]
    hypers = [_hyper(x) for x in data.get("hyperedges") or []]
    return Graph(name=name, nodes=nodes, edges=edges, hyperedges=hypers,
                 meta={"path": str(path), "loader": "unified_json"})

def load_sqlite(path: Path, name: str) -> Graph:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    nodes = []
    for r in con.execute("select * from entities"):
        row = dict(r)
        row["source_files"] = _json(row.get("source_files"), [])
        row["original_names"] = _json(row.get("original_names"), [])
        nodes.append(_node(row))
    edges = []
    for r in con.execute("select * from relations"):
        row = dict(r)
        row["source_files"] = _json(row.get("source_files"), [])
        row["evidence_sentence"] = row.get("evidence") or ""
        edges.append(_edge(row))
    members: Dict[str, List[str]] = {}
    for r in con.execute("select hyperedge_id, entity_name from hyperedge_members order by position"):
        members.setdefault(r["hyperedge_id"], []).append(r["entity_name"])
    hypers = []
    for r in con.execute("select * from hyperedges"):
        row = dict(r)
        row["source_files"] = _json(row.get("source_files"), [])
        hypers.append(_hyper(row, members.get(row["id"], [])))
    meta = {}
    try:
        for r in con.execute("select key, value from meta"):
            meta[r["key"]] = r["value"]
    except sqlite3.Error:
        pass
    con.close()
    return Graph(name=name, nodes=nodes, edges=edges, hyperedges=hypers,
                 meta={"path": str(path), "loader": "sqlite", **meta})

def _clean_label(x: Any) -> str:
    return str(x or "").strip().strip('"')

def load_graphml(path: Path, name: str) -> Graph:
    """Load LightRAG / HyperGraphRAG GraphML.

    HyperGraphRAG marks hyperedge nodes with ``role=hyperedge``; membership is an
    edge between the hyperedge node and an entity node. LightRAG has only
    entity-entity edges. Provenance is a chunk hash (``source_id``), not a file
    path; stats report it separately as multi-chunk provenance.
    """
    import networkx as nx

    G = nx.read_graphml(path)
    roles = {n: str(d.get("role") or "") for n, d in G.nodes(data=True)}
    hyper_ids = {n for n, r in roles.items() if r == "hyperedge"}
    nodes = []
    for n, d in G.nodes(data=True):
        if n in hyper_ids:
            continue
        nodes.append(Node(
            id=str(n), name=_clean_label(n),
            type=str(d.get("entity_type") or d.get("type") or ""),
            description=str(d.get("description") or ""),
            aliases=[],
            source_files=[],
            raw=dict(d),
        ))
    members: Dict[str, List[str]] = {}
    edges = []
    for u, v, d in G.edges(data=True):
        if u in hyper_ids and v not in hyper_ids:
            members.setdefault(u, []).append(_clean_label(v))
        elif v in hyper_ids and u not in hyper_ids:
            members.setdefault(v, []).append(_clean_label(u))
        elif u not in hyper_ids and v not in hyper_ids:
            rel = str(d.get("relation") or d.get("description") or d.get("keywords") or "related")
            edges.append(Edge(
                id=str(d.get("id") or f"{u}|{v}"), head=_clean_label(u),
                relation=rel, tail=_clean_label(v),
                evidence=str(d.get("description") or ""),
                source_files=[], raw=dict(d),
            ))
    hypers = []
    for h in hyper_ids:
        d = G.nodes[h]
        hypers.append(Hyperedge(
            id=str(h), members=members.get(h, []),
            description=_clean_label(h), evidence="",
            source_files=[], raw=dict(d),
        ))
    return Graph(name=name, nodes=nodes, edges=edges, hyperedges=hypers,
                 meta={"path": str(path), "loader": "graphml",
                       "provenance_kind": "chunk_hash"})

def load_graph(spec: str) -> Graph:
    """``name=path`` or just ``path`` (name = stem)."""
    if "=" in spec and not spec.startswith("="):
        name, path = spec.split("=", 1)
    else:
        name, path = Path(spec).stem, spec
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        return load_sqlite(p, name)
    if p.suffix.lower() in (".graphml", ".xml"):
        return load_graphml(p, name)
    return load_unified_json(p, name)

def stats(graph: Graph) -> Dict[str, Any]:
    from collections import Counter

    def files(entries: List[Dict[str, Any]]) -> Set[str]:
        return {e.get("file") for e in entries if e.get("file")}

    def has_prov(entries: List[Dict[str, Any]], raw: Optional[Dict[str, Any]] = None) -> bool:
        if any(e.get("file") and e.get("chunk_ids") for e in entries):
            return True
        return bool(raw and raw.get("source_id"))

    edge_keys = Counter(e.key for e in graph.edges)
    hyper_keys = Counter(h.key for h in graph.hyperedges)
    node_degrees = Counter()
    for e in graph.edges:
        node_degrees[e.head.lower()] += 1
        node_degrees[e.tail.lower()] += 1
    top_degree = node_degrees.most_common(10)
    arities = [len(h.members) for h in graph.hyperedges]
    return {
        "method": graph.name,
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "hyperedges": len(graph.hyperedges),
        "hyperedge_rate": round(len(graph.hyperedges) / max(1, len(graph.edges) + len(graph.hyperedges)), 4),
        "hyperedge_mean_arity": round(sum(arities) / len(arities), 2) if arities else 0,
        "hyperedge_max_arity": max(arities) if arities else 0,
        "nary_hyperedges": sum(1 for a in arities if a >= 3),
        "nary_hyperedge_rate": round(sum(1 for a in arities if a >= 3) / len(arities), 4) if arities else None,
        "unary_hyperedges": sum(1 for a in arities if a == 1),
        "binary_hyperedges": sum(1 for a in arities if a == 2),
        "typed_node_rate": round(sum(1 for n in graph.nodes if n.type and n.type.lower() not in ("other", "unknown")) / max(1, len(graph.nodes)), 4),
        "edge_provenance_rate": round(sum(has_prov(e.source_files, e.raw) for e in graph.edges) / len(graph.edges), 4) if graph.edges else None,
        "hyper_provenance_rate": round(sum(has_prov(h.source_files, h.raw) for h in graph.hyperedges) / max(1, len(graph.hyperedges)), 4) if graph.hyperedges else None,
        "node_provenance_rate": round(sum(has_prov(n.source_files, n.raw) for n in graph.nodes) / max(1, len(graph.nodes)), 4),
        "cross_doc_edges": sum(1 for e in graph.edges if len(files(e.source_files)) > 1),
        "cross_doc_hyperedges": sum(1 for h in graph.hyperedges if len(files(h.source_files)) > 1),
        "duplicate_edge_rate": round(1 - len(edge_keys) / len(graph.edges), 4) if graph.edges else None,
        "duplicate_hyper_rate": round(1 - len(hyper_keys) / max(1, len(graph.hyperedges)), 4) if graph.hyperedges else None,
        "relation_vocab": len({e.relation.lower() for e in graph.edges if e.relation}),
        "mean_degree": round(sum(node_degrees.values()) / max(1, len(node_degrees)), 3),
        "top_degree": top_degree[:5],
        "meta": graph.meta,
    }

@dataclass
class Passage:
    doc: str
    chunk_id: str
    index: int
    text: str
    section: str = ""
    source: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"doc": self.doc, "chunk_id": self.chunk_id, "index": self.index,
                "text": self.text, "section": self.section, "source": self.source}

def _stem(path: str) -> str:
    name = Path(str(path or "")).name
    return name[:-3] if name.lower().endswith(".md") else Path(name).stem

class ChunkStore:
    def __init__(self, processed_dir: Optional[Path] = None, eval_chunks: Optional[Path] = None):
        self.processed: Dict[str, List[str]] = {}
        self.eval: Dict[str, List[Dict[str, Any]]] = {}
        self.processed_dir = Path(processed_dir) if processed_dir else None
        self.eval_path = Path(eval_chunks) if eval_chunks else None
        if self.processed_dir and self.processed_dir.is_dir():
            self._load_processed()
        if self.eval_path and self.eval_path.is_file():
            self._load_eval()

    @staticmethod
    def _chunks_from_payload(payload: Any) -> Optional[List[str]]:
        rows = payload.get("chunks") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            return None
        out = []
        for i, x in enumerate(rows):
            if isinstance(x, dict):
                idx = x.get("chunk_index", x.get("index", i))
                text = x.get("text") or ""
                try:
                    idx = int(idx)
                except (TypeError, ValueError):
                    idx = i
                while len(out) <= idx:
                    out.append("")
                out[idx] = str(text)
            else:
                out.append(str(x or ""))
        return out

    def _load_processed(self) -> None:
        for f in sorted(self.processed_dir.glob("*.json")):
            try:
                payload = json.loads(f.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            chunks = self._chunks_from_payload(payload)
            if chunks is None:
                continue
            name = f.stem
            for suffix in ("_chunks",):
                if name.endswith(suffix):
                    name = name[:-len(suffix)]
            self.processed.setdefault(name, chunks)

    def _load_eval(self) -> None:
        for line in self.eval_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            doc = str(r.get("doc") or "")
            cid = str(r.get("chunk_id") or "")
            try:
                idx = int(cid.rsplit("#", 1)[-1])
            except (TypeError, ValueError):
                idx = len(self.eval.get(doc, []))
            self.eval.setdefault(doc, []).append({
                "index": idx, "chunk_id": cid, "text": str(r.get("text") or ""),
                "section": str(r.get("section") or ""),
            })

    def _bucket(self, doc: str, method: str) -> Optional[Tuple[List[str], str, bool]]:
        candidates = []
        aliases = {"ours": ["graph", "ours"], "karma": ["karma"], "kggen": ["kggen", "kg-gen"]}
        for name in aliases.get(method, [method] if method else []):
            candidates.append(f"{doc}_{name}")
        candidates.append(doc)
        for key in candidates:
            if key in self.processed:
                return self.processed[key], f"processed:{key}", True
        for key, chunks in self.processed.items():
            if key.startswith(doc + "_"):
                return chunks, f"processed:{key}", True
        if doc in self.eval:
            rows = sorted(self.eval[doc], key=lambda x: x["index"])
            return [r["text"] for r in rows], f"eval:{doc}", False
        return None

    def resolve(self, entries: Iterable[Dict[str, Any]], method: str = "",
                limit: int = 20) -> Tuple[List[Passage], Dict[str, int]]:
        out: List[Passage] = []
        seen = set()
        stats = {"entries": 0, "resolved": 0, "unresolved": 0, "unaligned": 0}
        for ent in entries or []:
            stats["entries"] += 1
            doc = _stem(ent.get("file") or "")
            if not doc:
                stats["unresolved"] += 1
                continue
            bucket = self._bucket(doc, method)
            if bucket is None:
                stats["unresolved"] += 1
                continue
            texts, source, aligned = bucket
            if not aligned:
                stats["unaligned"] += 1
            ids = ent.get("chunk_ids") or []
            if not ids:
                ids = [next((i for i, t in enumerate(texts) if t.strip()), 0)]
            for idx in ids:
                try:
                    idx = int(idx)
                except (TypeError, ValueError):
                    continue
                if idx < 0 or idx >= len(texts) or not texts[idx].strip():
                    continue
                cid = f"{doc}#{idx:04d}"
                if cid in seen:
                    continue
                seen.add(cid)
                sec = ""
                if source.startswith("eval:") and doc in self.eval:
                    sec = next((r["section"] for r in self.eval[doc] if r["index"] == idx), "")
                out.append(Passage(doc=doc, chunk_id=cid, index=idx, text=texts[idx],
                                   section=sec, source=source))
                stats["resolved"] += 1
                if len(out) >= limit:
                    return out, stats
        return out, stats
