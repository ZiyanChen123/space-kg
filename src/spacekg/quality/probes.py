#!/usr/bin/env python
"""统一 KG 上的 binary/hyper 公共检索探针与指标聚合。"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .data import ChunkStore, Edge, Graph, Hyperedge, Node, Passage

GENERIC = {
    "micro-gravity", "microgravity", "spaceflight", "space flight", "radiation",
    "cosmic radiation exposure", "astronauts", "astronaut", "space", "flight",
    "humans", "human", "mice", "rats", "cells", "cell", "bone", "muscle",
    "immune system", "oxidative stress", "inflammation", "gene expression",
}
TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]{1,}")

def clean_markup(s: str) -> str:
    s = re.sub(r"@+\[[^\]]+\]\$([^$]*)\$", lambda m: m.group(1), s or "")
    return re.sub(r"\s+", " ", s).strip()

def norm(s: str) -> str:
    s = (s or "").lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def tok(s: str) -> List[str]:
    return [t for t in TOKEN.findall((s or "").lower()) if len(t) > 2 and t not in GENERIC]

def overlap(query: Set[str], text: str) -> float:
    if not query:
        return 0.0
    return len(query & set(tok(text))) / len(query)

def covered(text: str, quote: str) -> bool:
    a, b = norm(text), norm(quote)
    if not b:
        return False
    if b[:100] in a:
        return True
    q = set(tok(b))
    return bool(q) and len(q & set(tok(a))) / len(q) >= 0.8

@dataclass
class UnitCard:
    id: str
    kind: str
    text: str
    evidence: str
    source_files: List[Dict[str, Any]]
    members: List[str]
    score: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "text": self.text,
                "evidence": self.evidence[:400], "score": round(self.score, 4),
                "members": self.members, "source_files": self.source_files}

@dataclass
class ProbeResult:
    method: str
    graph: str
    question: str
    seeds: List[str]
    units: List[UnitCard]
    passages: List[Passage]
    material: str
    trace: Dict[str, Any] = field(default_factory=dict)
    chars: int = 0
    tokens_est: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "graph": self.graph, "question": self.question,
                "seeds": self.seeds, "units": [u.as_dict() for u in self.units],
                "passages": [p.as_dict() for p in self.passages],
                "material": self.material, "trace": self.trace,
                "chars": self.chars, "tokens_est": self.tokens_est}

class EntityLinker:
    def __init__(self, graph: Graph):
        self.graph = graph
        self.degree: Dict[str, int] = {}
        for e in graph.edges:
            self.degree[e.head.lower()] = self.degree.get(e.head.lower(), 0) + 1
            self.degree[e.tail.lower()] = self.degree.get(e.tail.lower(), 0) + 1
        for h in graph.hyperedges:
            for m in h.members:
                self.degree[m.lower()] = self.degree.get(m.lower(), 0) + 1
        self.keys = sorted(graph.alias, key=lambda x: -len(x))

    def link(self, question: str, max_seeds: int = 8) -> List[Node]:
        q = " " + norm(question) + " "
        qterms = set(tok(question))
        found: Dict[str, Tuple[float, Node]] = {}
        for key in self.keys:
            if len(key) < 4 or key in GENERIC:
                continue
            k = " " + norm(key) + " "
            if k not in q:
                continue
            for node in self.graph.alias[key]:
                if not node.name:
                    continue
                score = len(key) - 0.02 * self.degree.get(node.name.lower(), 0)
                prev = found.get(node.id)
                if prev is None or score > prev[0]:
                    found[node.id] = (score, node)
        if len(found) < 3:
            for node in self.graph.nodes:
                names = [node.name] + node.aliases
                for name in names:
                    terms = set(tok(name))
                    if len(terms) >= 2 and terms <= qterms:
                        found.setdefault(node.id, (len(name), node))
                        break
        ranked = sorted(found.values(), key=lambda x: -x[0])
        return [n for _, n in ranked[:max_seeds]]

class Probe:
    def __init__(self, graph: Graph, chunks: ChunkStore, max_units: int = 8,
                 max_passages: int = 10, max_chars: int = 16000,
                 calibration: Optional[Any] = None):
        self.graph = graph
        self.chunks = chunks
        self.calibration = calibration
        self.linker = EntityLinker(graph)
        self.max_units = max_units
        self.max_passages = max_passages
        self.max_chars = max_chars
        self.method = graph.name

    def _specificity(self, names: Iterable[str]) -> float:
        vals = [1.0 / (1.0 + self.linker.degree.get(str(n).lower(), 0)) for n in names if n]
        return sum(vals) / len(vals) if vals else 0.0

    def _rank(self, units: List[UnitCard], seeds: List[Node], question: str) -> List[UnitCard]:
        seed_names = {n.name.lower() for n in seeds}
        seed_aliases = {a.lower() for n in seeds for a in n.aliases}
        qterms = set(tok(question))
        for u in units:
            members = {m.lower() for m in u.members}
            seed_hit = len((members | {u.text.lower()}) & (seed_names | seed_aliases))
            text = u.text + " " + u.evidence
            u.score = (
                2.0 * seed_hit
                + 1.5 * overlap(qterms, text)
                + 0.5 * self._specificity(u.members)
                + 0.2 * (1.0 if u.kind == "hyper" else 0.5)
            )
        return sorted(units, key=lambda x: -x.score)

    def _passages(self, units: List[UnitCard]) -> Tuple[List[Passage], Dict[str, int]]:
        out: List[Passage] = []
        seen = set()
        stats = {"entries": 0, "resolved": 0, "unresolved": 0, "unaligned": 0}
        for u in units:
            ps, st = self.chunks.resolve(u.source_files, method=self.method,
                                         limit=self.max_passages - len(out))
            for k in stats:
                stats[k] += st.get(k, 0)
            for p in ps:
                if p.chunk_id not in seen:
                    seen.add(p.chunk_id)
                    out.append(p)
            if len(out) >= self.max_passages:
                break
        return out, stats

    def _render(self, units: List[UnitCard], passages: List[Passage],
                header: str) -> str:
        lines = [header]
        for u in units:
            src = ", ".join(sorted({e.get("file", "").split("/")[-1]
                                    for e in u.source_files if e.get("file")}))
            line = f"- {clean_markup(u.text)}"
            if u.evidence:
                line += f" | evidence: {clean_markup(u.evidence)[:300]}"
            if src:
                line += f" | source: {src}"
            lines.append(line)
        lines.append("")
        lines.append("[SOURCE PASSAGES]")
        for p in passages:
            lines.append(f"[{p.doc}#{p.index:04d}] {p.section or '(no section)'}\n{p.text}")
        material = "\n".join(lines)
        if len(material) > self.max_chars:
            material = material[: self.max_chars]
        return material

    def _finish(self, seeds: List[Node], units: List[UnitCard],
                passages: List[Passage], stats: Dict[str, int],
                header: str, extra: Dict[str, Any]) -> ProbeResult:
        material = self._render(units, passages, header)
        tokens = (self.calibration.count(material) if self.calibration
                  else math.ceil(len(material) / 4))
        return ProbeResult(
            method=self.method, graph=self.graph.name, question="",
            seeds=[n.name for n in seeds], units=units, passages=passages,
            material=material, chars=len(material), tokens_est=tokens,
            trace={"seeds": [{"name": n.name, "type": n.type} for n in seeds],
                   "n_units": len(units), "n_passages": len(passages),
                   "provenance": stats,
                   "tokens_source": "tiktoken_calibrated" if self.calibration else "char4",
                   **extra},
        )

class BinaryProbe(Probe):
    def probe(self, question: str) -> ProbeResult:
        seeds = self.linker.link(question)
        seed_keys = set()
        for n in seeds:
            seed_keys |= {k for k in n.keys}
        edges: Dict[str, Edge] = {}
        frontier: Set[str] = set(seed_keys)
        for hop in range(2):
            new_frontier: Set[str] = set()
            for key in frontier:
                for e in self.graph.incident.get(key, []):
                    edges.setdefault(e.id or repr(e.key), e)
                    new_frontier.add(e.head.lower())
                    new_frontier.add(e.tail.lower())
            if len(edges) >= self.max_units * 2:
                break
            frontier = new_frontier - seed_keys
        cards = []
        for e in edges.values():
            members = [e.head, e.tail]
            text = f"{e.head} --[{e.relation}]--> {e.tail}"
            cards.append(UnitCard(id=e.id, kind="binary", text=text, evidence=e.evidence,
                                  source_files=e.source_files, members=members))
        cards = self._rank(cards, seeds, question)[: self.max_units]
        passages, pstats = self._passages(cards)
        res = self._finish(seeds, cards, passages, pstats,
                           "[GRAPH FACTS: binary edges]", {"probe": "binary"})
        res.question = question
        return res

class HyperProbe(Probe):
    def probe(self, question: str) -> ProbeResult:
        seeds = self.linker.link(question)
        seed_keys = set()
        for n in seeds:
            seed_keys |= {k for k in n.keys}
        hypers: Dict[str, Hyperedge] = {}
        edges: Dict[str, Edge] = {}
        frontier: Set[str] = set(seed_keys)
        for hop in range(2):
            new_frontier: Set[str] = set()
            for key in frontier:
                for h in self.graph.hyper_incident.get(key, []):
                    hypers.setdefault(h.id or repr(h.key), h)
                    for m in h.members:
                        new_frontier.add(m.lower())
                for e in self.graph.incident.get(key, []):
                    edges.setdefault(e.id or repr(e.key), e)
                    new_frontier.add(e.head.lower())
                    new_frontier.add(e.tail.lower())
            if len(hypers) + len(edges) >= self.max_units * 2:
                break
            frontier = new_frontier - seed_keys
        cards = []
        for h in hypers.values():
            mem = ", ".join(h.members)
            text = f"({mem}) {h.description}".strip()
            cards.append(UnitCard(id=h.id, kind="hyper", text=text, evidence=h.evidence,
                                  source_files=h.source_files, members=h.members))
        for e in edges.values():
            text = f"{e.head} --[{e.relation}]--> {e.tail}"
            cards.append(UnitCard(id=e.id, kind="binary", text=text, evidence=e.evidence,
                                  source_files=e.source_files, members=[e.head, e.tail]))
        cards = self._rank(cards, seeds, question)[: self.max_units]
        passages, pstats = self._passages(cards)
        res = self._finish(seeds, cards, passages, pstats,
                           "[GRAPH FACTS: hyperedges + binary edges]",
                           {"probe": "hyper", "n_hyperedges": sum(1 for c in cards if c.kind == "hyper")})
        res.question = question
        return res

def probe_metrics(result: ProbeResult, obligations: List[Dict[str, Any]],
                  docs: Optional[List[str]] = None) -> Dict[str, Any]:
    source_text = "\n".join(p.text for p in result.passages)
    source_ids = {p.chunk_id for p in result.passages}
    any_text = result.material
    matched_any, matched_source = [], []
    for o in obligations:
        q = str(o.get("quote") or "")
        cid = str(o.get("chunk_id") or "")
        if cid and cid in source_ids:
            matched_source.append(o.get("id"))
        elif q and covered(source_text, q):
            matched_source.append(o.get("id"))
        if (cid and cid in source_ids) or (q and covered(any_text, q)):
            matched_any.append(o.get("id"))
    prov_units = sum(1 for u in result.units
                     if any(e.get("file") and e.get("chunk_ids") for e in u.source_files))
    got_docs = {p.doc for p in result.passages}
    return {
        "method": result.method,
        "probe": result.trace.get("probe", ""),
        "qid": result.trace.get("qid", ""),
        "n_units": len(result.units),
        "n_hyperedges": sum(1 for u in result.units if u.kind == "hyper"),
        "n_passages": len(result.passages),
        "chars": result.chars,
        "tokens_est": result.tokens_est,
        "fact_recall_any": round(len(matched_any) / len(obligations), 4) if obligations else None,
        "fact_recall_source": round(len(matched_source) / len(obligations), 4) if obligations else None,
        "obligations": len(obligations),
        "doc_recall": round(len(got_docs & set(docs)) / len(set(docs)), 4) if docs else None,
        "unit_provenance_rate": round(prov_units / len(result.units), 4) if result.units else None,
        "provenance": result.trace.get("provenance", {}),
    }

def aggregate(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(rows)
    out: Dict[str, Any] = {}
    keys = sorted({(r["method"], r["probe"]) for r in rows})
    for method, probe in keys:
        rs = [r for r in rows if r["method"] == method and r["probe"] == probe]
        def mean(k):
            vals = [r[k] for r in rs if r[k] is not None]
            return round(sum(vals) / len(vals), 4) if vals else None
        out[f"{method}/{probe}"] = {
            "n": len(rs),
            "fact_recall_any": mean("fact_recall_any"),
            "fact_recall_source": mean("fact_recall_source"),
            "doc_recall": mean("doc_recall"),
            "unit_provenance_rate": mean("unit_provenance_rate"),
            "chars": round(sum(r["chars"] for r in rs) / len(rs)),
            "tokens_est": round(sum(r["tokens_est"] for r in rs) / len(rs)),
            "n_units": round(sum(r["n_units"] for r in rs) / len(rs), 2),
            "n_hyperedges": round(sum(r["n_hyperedges"] for r in rs) / len(rs), 2),
        }
    return out
