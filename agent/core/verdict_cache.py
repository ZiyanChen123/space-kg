"""LLM 分组建模判定的磁盘缓存 —— 让"从逐篇缓存重建全局图"可复现且只付一次 LLM 成本。

全局拼装阶段（``_run_global_dedup``）真正会问模型的地方有三处，都在"一组候选条目该不该
合并 / 该保留谁"上：

1. ``DedupAgent`` 的实体合并判定（``agent/core/dedup.py``）
2. ``DedupAgent`` 的二元关系 / 超边合并判定
3. ``ConflictResolutionAgent`` 的全局冲突消解判定（``agent/core/resolution.py``）

不缓存的话，每重建一次全局图都要把这些判定全部重问一遍：既贵，又因为采样不确定性让
"新旧对比"不可复现。

本模块按**判定的实质内容**（喂给模型的那份成员文本）缓存模型的回答。键是内容的 sha1，
值里同时存一份可读摘要，便于人工核查。

缓存目录默认 ``data/processed/llm_verdict_cache``，可用环境变量 ``LLM_VERDICT_CACHE_DIR``
覆盖（测试用）。写盘是原子的（tmp + os.replace），与 ``EmbeddingCache`` 同一套路。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

#: 判定结果的落盘文件名。与 ``cache/embeddings/embeddings.json`` 的风格保持一致。
CACHE_FILE_NAME = "verdicts.json"


def content_key(kind: str, parts: List[str]) -> str:
    """判定缓存键：``<kind>:<sha1>``。

    ``kind`` 标明判定类型（``dedup-entity`` / ``dedup-binary`` / ``dedup-hyperedge`` /
    ``conflict-binary`` / ``conflict-hyperedge``）；``parts`` 是**按顺序**喂给模型的成员
    文本 —— 模型看到什么，键就覆盖什么，顺序也保留（回放的下标是组内坐标）。
    """
    payload = "\n".join(parts)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return f"{kind}:{digest}"


class VerdictCache:
    """LLM 判定的命中/回填缓存，按类型统计命中的判定次数与真正发出去的调用次数。"""

    #: 每积累这么多次回填就落一次盘；进程结束前由 :meth:`save` 兜底。
    FLUSH_EVERY = 200

    def __init__(self, cache_dir: Optional[Path] = None):
        if cache_dir is None:
            override = os.environ.get("LLM_VERDICT_CACHE_DIR", "").strip()
            cache_dir = Path(override) if override else Path("data/processed/llm_verdict_cache")
        self.cache_dir = Path(cache_dir)
        self.hits = 0
        self.misses = 0
        self.calls_by_kind: Dict[str, int] = {}
        self._pending = 0
        self._verdicts: Dict[str, Dict[str, Any]] = {}
        self._loaded = False

    @property
    def path(self) -> Path:
        return self.cache_dir / CACHE_FILE_NAME

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0
        self.calls_by_kind = {}

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.exists():
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._verdicts = data.get("verdicts", {}) if isinstance(data, dict) else {}
        except Exception as e:
            logger.warning(f"[VerdictCache] 读取缓存失败 {self.path}: {e}")
            self._verdicts = {}

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        self._load()
        verdict = self._verdicts.get(key)
        if verdict is None:
            return None
        self.hits += 1
        return verdict

    def note_llm_call(self, kind: str) -> None:
        """记录一次真正发出去的 LLM 判定调用（缓存未命中）。"""
        self.misses += 1
        self.calls_by_kind[kind] = self.calls_by_kind.get(kind, 0) + 1

    def set(self, key: str, verdict: Dict[str, Any]) -> None:
        self._load()
        self._verdicts[key] = verdict
        self._pending += 1
        if self._pending >= self.FLUSH_EVERY:
            self.save()

    def save(self) -> None:
        if not self._pending:
            return
        self._pending = 0
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(
                    {"verdicts": self._verdicts}, f, ensure_ascii=False, separators=(",", ":")
                )
            os.replace(tmp, self.path)
        except Exception as e:
            logger.warning(f"[VerdictCache] 写缓存失败 {self.path}: {e}")
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    @property
    def size(self) -> int:
        self._load()
        return len(self._verdicts)

    def stats(self) -> Dict[str, Any]:
        """给全局图 metadata / 对比报告用的阶段统计。"""
        return {
            "hits": self.hits,
            "llm_calls": self.misses,
            "llm_calls_by_kind": dict(self.calls_by_kind),
            "cache_file": str(self.path),
        }


_CACHE: Optional[VerdictCache] = None


def get_verdict_cache() -> VerdictCache:
    """进程级单例：同一次拼装里所有判定共用一个缓存实例（计数才有意义）。"""
    global _CACHE
    if _CACHE is None:
        _CACHE = VerdictCache()
    return _CACHE


def reset_verdict_cache(cache: Optional[VerdictCache] = None) -> None:
    """替换/清空单例（测试用）。"""
    global _CACHE
    _CACHE = cache
