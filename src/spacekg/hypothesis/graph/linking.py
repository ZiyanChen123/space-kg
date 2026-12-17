"""Link free-text entity names to nodes of the frozen t0 graph."""
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from spacekg.paths import ROOT

ENV_PATH = ROOT / "config" / ".env"
DB = ROOT / "data" / "graph" / "frozen" / "t0_2024.db"
EMB_CACHE = ROOT / "data" / "graph" / "frozen" / "t0_2024_entity_emb.npz"

TOKEN_RE = re.compile(r"[a-z0-9]+")
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60

def _env() -> dict[str, str]:
    out: dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out

def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())

@dataclass
class Node:
    entity_id: str
    name: str
    type: str
    score: float
    from_inputs: list[str]

    def as_dict(self) -> dict:
        return {"entity_id": self.entity_id, "name": self.name, "type": self.type,
                "score": round(self.score, 6), "from_inputs": self.from_inputs}

class EntityIndex:
    def __init__(self, db: Path = DB, emb_cache: Path | None = None):
        # 缓存跟着库走：不同截止年的冻结库实体集不同，共用一个 npz 会错位
        emb_cache = emb_cache or Path(db).with_name(f"{Path(db).stem}_entity_emb.npz")
        self.con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        self.ids, self.names, self.types, self.texts = [], [], [], []
        for eid, name, typ, norm_name, desc in self.con.execute(
            "SELECT id, name, type, normalized_name, description FROM entities ORDER BY id"
        ):
            self.ids.append(eid)
            self.names.append(name)
            self.types.append(typ or "Unknown")
            self.texts.append(" | ".join(x for x in (name, norm_name, desc) if x))
        self._bm25 = False
        self._vecs = None
        self.emb_cache = emb_cache

    # ---- BM25 ----------------------------------------------------------
    def _build_bm25(self) -> None:
        docs = [tokenize(t) for t in self.texts]
        self._doc_len = [len(d) for d in docs]
        self._avg_len = sum(self._doc_len) / max(1, len(docs))
        postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for term, freq in Counter(d).items():
                postings.setdefault(term, []).append((i, freq))
        self._postings = postings
        n = len(docs)
        self._idf = {term: math.log(1 + (n - len(pl) + 0.5) / (len(pl) + 0.5))
                     for term, pl in postings.items()}
        self._bm25 = True

    def bm25_scores(self, query: str) -> np.ndarray:
        if not self._bm25:
            self._build_bm25()
        scores = np.zeros(len(self.ids), dtype=np.float32)
        for term in tokenize(query):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, freq in self._postings[term]:
                denom = freq + BM25_K1 * (1 - BM25_B + BM25_B * self._doc_len[i] / self._avg_len)
                scores[i] += idf * freq * (BM25_K1 + 1) / denom
        return scores

    # ---- 向量 ----------------------------------------------------------
    def _embed(self, texts: list[str]) -> np.ndarray:
        env = _env()
        base = env.get("EMBEDDING_BASE_URL", "").rstrip("/")
        key = env.get("EMBEDDING_API_KEY", "")
        model = env.get("EMBEDDING_MODEL", "BAAI/bge-m3")
        if not base:
            raise RuntimeError("config/.env 缺少 EMBEDDING_BASE_URL，无法建实体向量")
        vecs = []
        for start in range(0, len(texts), 128):
            batch = texts[start:start + 128]
            resp = httpx.post(base + "/embeddings",
                              json={"model": model, "input": batch},
                              headers={"Authorization": f"Bearer {key}"}, timeout=300)
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            vecs.append(np.asarray([d["embedding"] for d in data], dtype=np.float32))
        mat = np.vstack(vecs)
        return mat / np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8, None)

    def ensure_vectors(self) -> np.ndarray:
        if self._vecs is not None:
            return self._vecs
        if self.emb_cache.exists():
            data = np.load(self.emb_cache)
            if list(data["ids"]) != self.ids:
                raise RuntimeError(f"向量缓存与库不一致：{self.emb_cache}")
            self._vecs = data["vecs"]
            return self._vecs
        print(f"构建实体向量：{len(self.texts)} 条 → {self.emb_cache}", flush=True)
        self._vecs = self._embed(self.texts)
        self.emb_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.emb_cache, ids=np.array(self.ids), vecs=self._vecs)
        return self._vecs

    def vector_scores(self, query: str) -> np.ndarray:
        vecs = self.ensure_vectors()
        q = self._embed([query])[0]
        return vecs @ q

    # ---- 链接 ----------------------------------------------------------
    def link(self, entities: list[str], top_k: int | None = None, recall: int = 20) -> dict:
        if top_k is None:
            top_k = len(entities)
        per_input: dict[str, list[tuple[int, float]]] = {}
        for ent in entities:
            bm = self.bm25_scores(ent)
            vs = self.vector_scores(ent)
            fused: dict[int, float] = {}
            for scores in (bm, vs):
                order = np.argsort(-scores)[:recall]
                for rank, idx in enumerate(order, 1):
                    fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (RRF_K + rank)
            per_input[ent] = sorted(fused.items(), key=lambda kv: -kv[1])

        merged: dict[int, dict] = {}
        for ent, cands in per_input.items():
            for idx, score in cands:
                rec = merged.setdefault(idx, {"score": 0.0, "from_inputs": []})
                rec["score"] += score
                rec["from_inputs"].append(ent)

        ranked = sorted(merged.items(), key=lambda kv: -kv[1]["score"])
        nodes = [Node(self.ids[i], self.names[i], self.types[i], rec["score"], rec["from_inputs"])
                 for i, rec in ranked[:top_k]]

        kept_inputs = {x for n in nodes for x in n.from_inputs}
        return {
            "top_k": top_k,
            "recall_per_side": recall,
            "rrf_k": RRF_K,
            "nodes": [n.as_dict() for n in nodes],
            "inputs_matched": [e for e in entities if e in kept_inputs],
            "inputs_dropped": [e for e in entities if e not in kept_inputs],
            "n_candidates": len(merged),
        }