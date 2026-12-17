"""Rank blocked entity candidates by embedding similarity before adjudication."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .records import EmbeddingCache

logger = logging.getLogger("spacekg.dedup.ranking")

#: 默认嵌入模型（集群上是 bge-m3；env ``EMBEDDING_MODEL`` 优先）。
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"

#: 嵌入文本里最多带多少个别名；别名再长会稀释名称本身的权重。
#: 20 是历史默认值（保持既有嵌入缓存/排序行为不变），可用
#: env ``SPACEKG_DEDUP_ALIAS_LIMIT`` 或 ``embedding_text(alias_limit=...)`` 调大。
ALIAS_LIMIT = 20
#: 别名上限的 env 覆盖名（集群上组很大时可调到 64 等）。
ALIAS_LIMIT_ENV = "SPACEKG_DEDUP_ALIAS_LIMIT"

#: 一次嵌入请求的最大条数。原来固定 64，全量图启动时要给十万条缺缓存的实体

#: 本地 bge-m3 服务自己还会按 EMB_BATCH 再切，所以调大只是减少往返次数。
EMBED_BATCH = int(os.getenv("SPACEKG_EMBED_BATCH", "512") or 512)

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "ALIAS_LIMIT",
    "ALIAS_LIMIT_ENV",
    "resolve_alias_limit",
    "resolve_embedding_model",
    "embedding_text",
    "cosine",
    "rank_pairs",
    "Embedder",
]

def resolve_alias_limit(alias_limit: Optional[int] = None) -> int:
    """别名上限：显式参数 > ``SPACEKG_DEDUP_ALIAS_LIMIT`` env > 默认 20。

    非法/非正的 env 值回退默认值，避免坏配置把嵌入文本里的别名全部丢掉。
    """
    if alias_limit is not None:
        try:
            value = int(alias_limit)
        except (TypeError, ValueError):
            return ALIAS_LIMIT
        return value if value > 0 else ALIAS_LIMIT
    raw = os.getenv(ALIAS_LIMIT_ENV, "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            return ALIAS_LIMIT
        if value > 0:
            return value
    return ALIAS_LIMIT

def resolve_embedding_model(model: str = "") -> str:
    """参数 > ``EMBEDDING_MODEL`` env > ``BAAI/bge-m3``。"""
    return str(model or os.getenv("EMBEDDING_MODEL", "") or DEFAULT_EMBEDDING_MODEL)

def embedding_text(record: Dict[str, Any], *, alias_limit: Optional[int] = None) -> str:
    """实体记录的嵌入文本：``Name / Type / Aliases`` 三行。"""
    name = str(record.get("name") or "").strip()
    etype = str(record.get("type") or "Other").strip() or "Other"
    aliases: List[str] = []
    for value in record.get("aliases") or []:
        text = str(value or "").strip()
        if not text or text == name or text in aliases:
            continue
        aliases.append(text)
    alias_line = ", ".join(aliases[: resolve_alias_limit(alias_limit)]) or "none"
    return f"Name: {name}\nType: {etype}\nAliases: {alias_line}"

def cosine(left: np.ndarray, right: np.ndarray) -> float:
    """余弦相似度；向量在 ``Embedder`` 里已归一化，这里仍做一次保护性归一。"""
    if left is None or right is None:
        return 0.0
    a = np.asarray(left, dtype=np.float32).reshape(-1)
    b = np.asarray(right, dtype=np.float32).reshape(-1)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def rank_pairs(
    query_vector: np.ndarray,
    pairs: Sequence[Tuple[Dict[str, Any], np.ndarray]],
) -> List[Tuple[Dict[str, Any], np.ndarray, float]]:
    """按与 ``query_vector`` 的余弦降序排序；同分用 ``candidate_id`` 保证确定性。"""
    scored: List[Tuple[Dict[str, Any], np.ndarray, float]] = [
        (row, vector, cosine(query_vector, vector)) for row, vector in pairs
    ]
    scored.sort(key=lambda item: (-item[2], str(item[0].get("candidate_id") or "")))
    return scored

class Embedder:
    """bge-m3 嵌入客户端 + 内存/JSONL 缓存；任何失败都显式 raise。"""

    def __init__(
        self,
        llm_factory: Any,
        *,
        model: str = "",
        cache_path: str | Path | None = None,
        refresh_cache: bool = False,
    ):
        if llm_factory is None:
            raise RuntimeError(
                "entity dedup requires an LLM/embedding factory (llm_factory=None)"
            )
        self.model = resolve_embedding_model(model)
        try:
            self._client = llm_factory.create_embedding(model=self.model)
        except Exception as exc:  # noqa: BLE001 - 明确转换成带模型名的 RuntimeError
            raise RuntimeError(
                f"embedding client unavailable ({self.model}): {exc}"
            ) from exc
        if self._client is None:
            raise RuntimeError(f"embedding client unavailable ({self.model}): factory returned None")
        self.cache = (
            EmbeddingCache(cache_path, model=self.model, refresh=refresh_cache)
            if cache_path
            else None
        )
        self._memory: Dict[str, np.ndarray] = {}
        self._lock = asyncio.Lock()

    # -- 同步实现（在线程池里跑，避免阻塞 event loop） ---------------------- #
    def _vectors_sync(self, texts: Sequence[str]) -> List[np.ndarray]:
        out: List[Optional[np.ndarray]] = [None] * len(texts)
        pending: Dict[str, List[int]] = {}
        for index, text in enumerate(texts):
            key = self.cache.key_of(text) if self.cache is not None else f"mem|{text}"
            vector = self._memory.get(key)
            if vector is None and self.cache is not None:
                vector = self.cache.get(text)
            if vector is not None:
                out[index] = vector
                continue
            pending.setdefault(key, []).append(index)

        if pending:
            keys = list(pending)
            text_by_key = {key: texts[indices[0]] for key, indices in pending.items()}
            total_batches = (len(keys) + EMBED_BATCH - 1) // EMBED_BATCH
            started = time.time()
            for batch_no, start in enumerate(range(0, len(keys), EMBED_BATCH), 1):
                chunk = keys[start : start + EMBED_BATCH]
                payload = [text_by_key[key] for key in chunk]
                try:
                    vectors = self._client.embed_documents(payload)
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(
                        f"embedding call failed for {len(payload)} texts ({self.model}): {exc}"
                    ) from exc
                if vectors is None or len(vectors) != len(payload):
                    got = len(vectors) if vectors is not None else 0
                    raise RuntimeError(
                        f"embedding count mismatch ({self.model}): requested {len(payload)}, got {got}"
                    )
                for key, vector in zip(chunk, vectors):
                    if vector is None:
                        raise RuntimeError(
                            f"embedding returned an empty vector ({self.model}) for text: "
                            f"{text_by_key[key][:80]!r}"
                        )
                    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
                    if arr.size == 0:
                        raise RuntimeError(f"embedding returned a zero-length vector ({self.model})")
                    norm = float(np.linalg.norm(arr))
                    if norm <= 0.0:
                        raise RuntimeError(f"embedding returned a zero vector ({self.model})")
                    arr = arr / norm
                    self._memory[key] = arr
                    if self.cache is not None:
                        self.cache.put(text_by_key[key], arr)
                    for index in pending[key]:
                        out[index] = arr
                # 每 20 批或最后一批打一行：全量图启动阶段要算十万条向量，

                if batch_no % 20 == 0 or batch_no == total_batches:
                    done = min(batch_no * EMBED_BATCH, len(keys))
                    elapsed = time.time() - started
                    rate = done / elapsed if elapsed > 0 else 0.0
                    eta = (len(keys) - done) / rate if rate > 0 else 0.0
                    logger.info(
                        "[dedup] embedding %d/%d texts (%.1f%%) batch %d/%d "
                        "%.1f texts/s ETA %.0fs",
                        done, len(keys), 100.0 * done / max(len(keys), 1),
                        batch_no, total_batches, rate, eta,
                    )
        missing = [i for i, vector in enumerate(out) if vector is None]
        if missing:
            raise RuntimeError(
                f"embedding failed for {len(missing)}/{len(texts)} texts ({self.model})"
            )
        return [vector for vector in out if vector is not None]

    async def vectors(self, texts: Sequence[str]) -> List[np.ndarray]:
        async with self._lock:
            return await asyncio.get_running_loop().run_in_executor(
                None, self._vectors_sync, list(texts)
            )

    async def vector(self, text: str) -> np.ndarray:
        return (await self.vectors([text]))[0]

    def close(self) -> None:
        if self.cache is not None:
            self.cache.close()