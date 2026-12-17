"""Retrieve numbered text chunks from the <=2023 frozen corpus."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import tiktoken

from spacekg.paths import ROOT

CHUNK_JSONL = ROOT / "data/graph/frozen/t0_2024_chunks.jsonl"
VDB = ROOT / "data/processed/vdb_chunks_full_sf.json"
ENV_PATH = ROOT / "config/.env"
T0_YEAR = 2023
DEFAULT_BUDGET = 2500
_ENCODING = tiktoken.get_encoding("cl100k_base")

def _env() -> dict[str, str]:
    out: dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out

def chunk_id(doc: str, idx: int | str) -> str:
    return "chunk-" + hashlib.sha1(f"{doc}|{idx}".encode()).hexdigest()[:16]

def _count(text: str) -> int:
    return len(_ENCODING.encode(text, disallowed_special=()))

class RagIndex:
    """冻结语料的分块检索索引。"""

    def __init__(self, max_year: int = T0_YEAR, vdb: Path = VDB, chunks: Path = CHUNK_JSONL):
        self.max_year = int(max_year)
        self.texts: dict[str, str] = {}
        self.docs: dict[str, str] = {}
        self.years: dict[str, str] = {}
        self.tokens: dict[str, int] = {}
        for line in chunks.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            year = str(d.get("year") or "")
            if not (year.isdigit() and int(year) <= self.max_year):
                continue
            cid = chunk_id(d["doc"], d["idx"])
            text = str(d.get("text") or "").strip()
            if not text:
                continue
            self.texts[cid] = text
            self.docs[cid] = str(d.get("doc") or "")
            self.years[cid] = year
            self.tokens[cid] = _count(text)

        obj = json.loads(vdb.read_text(encoding="utf-8"))
        all_ids = [r["__id__"] for r in obj["data"]]
        mat = np.frombuffer(base64.b64decode(obj["matrix"]), dtype=np.float32)
        mat = mat.reshape(-1, obj["embedding_dim"])
        keep = [i for i, cid in enumerate(all_ids) if cid in self.texts]
        self.ids = [all_ids[i] for i in keep]
        self.mat = mat[keep]
        self._env = _env()
        self._norm = np.clip(np.linalg.norm(self.mat, axis=1, keepdims=True), 1e-8, None)

    def embed(self, text: str) -> np.ndarray:
        base = self._env.get("EMBEDDING_BASE_URL", "").rstrip("/")
        key = self._env.get("EMBEDDING_API_KEY", "")
        model = self._env.get("EMBEDDING_MODEL", "BAAI/bge-m3")
        last: Exception | None = None
        for attempt in range(4):
            try:
                resp = httpx.post(
                    base + "/embeddings",
                    json={"model": model, "input": [text[:6000]]},
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=120,
                )
                resp.raise_for_status()
                return np.asarray(resp.json()["data"][0]["embedding"], dtype=np.float32)
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < 3:
                    import time as _time
                    _time.sleep(2 * (attempt + 1))
        raise last  # type: ignore[misc]

    def retrieve(self, query: str, *, budget_tokens: int = DEFAULT_BUDGET,
                 exclude: set[str] | None = None) -> dict:
        exclude = set(exclude or ())
        qvec = self.embed(query)
        qvec = qvec / max(float(np.linalg.norm(qvec)), 1e-8)
        sims = (self.mat / self._norm) @ qvec
        order = np.argsort(-sims)

        units: list[dict] = []
        used = 0
        for j in order:
            cid = self.ids[j]
            if cid in exclude:
                continue
            if used >= budget_tokens:
                break
            text = self.texts[cid]
            used += self.tokens[cid]
            units.append({
                "rank": len(units) + 1,
                "unit_id": cid,
                "kind": "chunk",
                "doc": self.docs[cid],
                "year": self.years[cid],
                "statement": text,
                "description": "",
                "ppr": round(float(sims[j]), 8),
            })

        lines = []
        for u in units:
            lines.append(f"#{u['rank']} [paper {u['doc']}, {u['year']}]\n  {u['statement']}")
        return {
            "seeds": [],
            "alpha": 0.0,
            "n_units_total": len(self.ids),
            "n_units_kept": len(units),
            "total_unit_mass": 0.0,
            "units": units,
            "material": "\n\n".join(lines),
        }

    def retrieve_more(self, query: str, shown: set[str], *,
                      budget_tokens: int = 1200) -> dict:
        return self.retrieve(query, budget_tokens=budget_tokens, exclude=shown)
