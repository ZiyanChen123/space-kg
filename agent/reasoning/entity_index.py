"""
entity_index.py — 实体向量索引（批量构建 + 独立持久化）

背景
----
假说生成的"意图识别"需要把用户问题与**全部实体名**做语义匹配。
在 7000+ 实体的图谱上，原实现会对每个实体名单独发起一次嵌入请求，
并且每次写入都复用 :class:`agent.core.dedup.EmbeddingCache`——
而该缓存每 50 次插入就会把整个 118MB 的 ``embeddings.json`` 重写一遍，
导致构建索引耗时数百秒。

本模块用三个手段解决：

1. **批量嵌入**：走 ``embed_documents`` 批量接口（64 条/批）。
2. **并发请求**：多线程并行发送批次，掩盖网络往返延迟。
3. **独立持久化**：索引单独存成 ``cache/entity_index/<key>.json``，
   构建完成后**一次性原子写入**，不再污染去重模块的共享缓存。

索引文件格式::

    {
      "version": 1,
      "model": "BAAI/bge-m3",
      "names": ["...", ...],
      "types": ["DISEASE", ...],
      "vectors": [[...1024 floats...], ...]      # 已 L2 归一化
    }
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_INDEX_DIR = ROOT_DIR / "cache" / "entity_index"

INDEX_VERSION = 2

#: 进程内索引缓存：``"<索引目录>|<key>|<模型>" -> (names, types, matrix)``。
#: Web 服务是长驻进程，每个推理任务都会新建一次 IntentAgent；没有这层缓存，
#: 242 MB 的索引文件会被反复读盘解析。矩阵只读共享，检索只做点积，无写冲突。
_LOADED_INDEX_CACHE: Dict[str, Tuple[List[str], List[str], Any]] = {}

#: 索引文本与查询文本的统一规范化。
#:
#: 实测（SiliconFlow ``BAAI/bge-m3``）：``cos('dna methylation', 'DNA methylation')
#: = 0.39`` —— 这个服务对**大小写**异常敏感。而索引里的名字来自 KG 键（全小写
#: ``dna methylation``），意图识别拿到的概念却是 LLM 写的 ``DNA methylation``，
#: 于是查询向量与索引行差 0.61，**实体连自己都召不回来**（实测排名 9206/10659）。
#: 因此索引侧与查询侧必须走同一个 ``normalize_text``。
def normalize_text(text: str) -> str:
    """索引/查询共用的文本规范化：小写 + 压缩空白。"""
    return " ".join(str(text or "").split()).lower()


class EntityVectorIndex:
    """实体名 → 归一化稠密向量的检索索引。"""

    def __init__(
        self,
        index_dir: Optional[Path] = None,
        batch_size: int = 64,
        max_workers: int = 8,
        timeout_per_batch: float = 60.0,
    ):
        self.index_dir = Path(index_dir) if index_dir else DEFAULT_INDEX_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = max(8, int(batch_size))
        self.max_workers = max(1, int(max_workers))
        self.timeout_per_batch = timeout_per_batch

        self.names: List[str] = []
        self.types: List[str] = []
        self.matrix: Optional[np.ndarray] = None
        self._loaded = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 文件名
    # ------------------------------------------------------------------
    @staticmethod
    def cache_key(names: Sequence[str], model: str) -> str:
        h = hashlib.md5()
        h.update(model.encode("utf-8"))
        h.update(str(len(names)).encode())
        # 用首尾各 40 个名字 + 总数作为指纹，避免遍历全部名称
        sample = list(names[:40]) + list(names[-40:])
        for n in sample:
            h.update(n.encode("utf-8", "ignore"))
        return f"entidx_{h.hexdigest()[:16]}"

    def _path(self, key: str) -> Path:
        return self.index_dir / f"{key}.json"

    def _npy_path(self, key: str) -> Path:
        return self.index_dir / f"{key}.npy"

    def _meta_path(self, key: str) -> Path:
        return self.index_dir / f"{key}.meta.json"

    # ------------------------------------------------------------------
    # 加载 / 保存
    # ------------------------------------------------------------------
    def load(self, key: str, model: str = "") -> bool:
        """从磁盘加载索引。

        向量存成 ``.npy``（二进制），元信息（名字/类型/版本/模型）另存 JSON。
        实测：10659×1024 的向量存 JSON 是 242 MB，``json.load`` 要 **10.5 s**；
        同一个矩阵存 ``.npy`` 只有 43.7 MB，``np.load`` **0.07 s**。
        每次推理都要加载一次索引，这 10 秒纯属白等（Web 端每个任务新建一次编排器）。

        再加一层**进程内缓存**：Web 服务是长驻进程，同一个 KG 的索引只该读一次盘。
        缓存里的矩阵是只读共享（检索只做点积），不会有写冲突。
        """
        ck = f"{self.index_dir}|{key}|{model}"
        cached = _LOADED_INDEX_CACHE.get(ck)
        if cached is not None:
            self.names, self.types, self.matrix = cached
            self._loaded = True
            return True
        ok = self._load_from_disk(key, model)
        if ok:
            _LOADED_INDEX_CACHE[ck] = (self.names, self.types, self.matrix)
        return ok

    def _load_from_disk(self, key: str, model: str) -> bool:
        # 兼容并优先旧的单文件 JSON：能读就升级成 npy，读不到再走新格式
        if self._load_legacy_json(key, model):
            try:
                self.save(key, model)      # 顺手升级成 npy + meta
            except Exception as exc:       # noqa: BLE001 - 升级失败不影响本次使用
                logger.debug("[EntityIndex] 索引升级为 npy 失败: %s", exc)
            return True
        return self._load_npy(key, model)

    def _load_legacy_json(self, key: str, model: str) -> bool:
        path = self._path(key)
        if not path.exists():
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("version") != INDEX_VERSION:
                return False
            stored_model = str(data.get("model") or "").strip()
            if not stored_model or (model and stored_model != model):
                logger.info("[EntityIndex] 磁盘索引模型不匹配（存=%r 期望=%r），重建",
                            stored_model, model)
                return False
            names = data.get("names") or []
            vectors = data.get("vectors") or []
            if not names or len(names) != len(vectors):
                return False
            self.names = names
            self.types = data.get("types") or [""] * len(names)
            self.matrix = np.asarray(vectors, dtype=np.float32)
            self._loaded = True
            logger.info("[EntityIndex] 命中磁盘索引（旧 JSON 格式）：%d 个实体（%s）",
                        len(self.names), path.name)
            return True
        except Exception as exc:
            logger.warning("[EntityIndex] 读取索引失败（将重建）: %s", exc)
            return False

    def _load_npy(self, key: str, model: str) -> bool:
        meta_path, npy_path = self._meta_path(key), self._npy_path(key)
        if not (meta_path.exists() and npy_path.exists()):
            return False
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("version") != INDEX_VERSION:
                return False
            # 模型必须**明确一致**：存盘模型字段为空的历史索引以前会被无条件接受
            # （旧判断写成 `if model and data.get("model") and ...`，空模型整条跳过），
            # 结果是被换过嵌入模型/规范化方式的旧向量继续用于检索 —— 实测那种索引里
            # 会出现多行完全相同的向量（8 个不同实体名相似度全是 1.0）。
            stored_model = str(meta.get("model") or "").strip()
            if not stored_model or (model and stored_model != model):
                logger.info("[EntityIndex] 磁盘索引模型不匹配（存=%r 期望=%r），重建",
                            stored_model, model)
                return False
            matrix = np.load(npy_path)
            names = meta.get("names") or []
            if not names or matrix.shape[0] != len(names):
                return False
            self.names = names
            self.types = meta.get("types") or [""] * len(names)
            self.matrix = np.asarray(matrix, dtype=np.float32)
            self._loaded = True
            logger.info("[EntityIndex] 命中磁盘索引：%d 个实体（%s）",
                        len(self.names), npy_path.name)
            return True
        except Exception as exc:
            logger.warning("[EntityIndex] 读取 npy 索引失败（将重建）: %s", exc)
            return False

    def save(self, key: str, model: str = "") -> Path:
        """原子写入：``.npy``（向量）+ ``.meta.json``（名字/类型/版本/模型）。"""
        meta = {
            "version": INDEX_VERSION,
            "model": model,
            "names": self.names,
            "types": self.types,
        }
        npy_path = self._npy_path(key)
        meta_path = self._meta_path(key)
        tmp_fd, tmp_npy = tempfile.mkstemp(dir=str(self.index_dir), suffix=".tmp")
        os.close(tmp_fd)
        try:
            with open(tmp_npy, "wb") as f:
                np.save(f, self.matrix if self.matrix is not None
                        else np.zeros((0, 0), dtype=np.float32))
            os.replace(tmp_npy, npy_path)     # 原子替换，避免写入中断损坏索引
            tmp_fd2, tmp_meta = tempfile.mkstemp(dir=str(self.index_dir), suffix=".tmp")
            with os.fdopen(tmp_fd2, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False)
            os.replace(tmp_meta, meta_path)
        except Exception:
            for p in (tmp_npy,):
                try:
                    os.unlink(p)
                except OSError:
                    pass
            raise
        # 旧 JSON 索引留着只会让下次又走 10 秒的解析路径，直接清掉
        legacy = self._path(key)
        if legacy.exists():
            try:
                legacy.unlink()
            except OSError:
                pass
        # 刚写的内容要同步进进程内缓存，否则同一进程里重建后仍会读到旧矩阵
        _LOADED_INDEX_CACHE[f"{self.index_dir}|{key}|{model}"] = (
            self.names, self.types, self.matrix)
        return meta_path

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def _embed_batch(self, client, texts: List[str]) -> Optional[List[List[float]]]:
        try:
            embs = client.embed_documents(texts)
            return [list(e) for e in embs]
        except AttributeError:
            try:
                return [list(client.embed_query(t)) for t in texts]
            except Exception as exc:
                logger.debug("[EntityIndex] 单条嵌入失败: %s", exc)
                return None
        except Exception as exc:
            logger.debug("[EntityIndex] 批量嵌入失败: %s", exc)
            return None

    def build(
        self,
        names: Sequence[str],
        types: Optional[Sequence[str]] = None,
        llm_factory: Any = None,
        use_disk_cache: bool = True,
        progress_cb: Optional[Any] = None,
    ) -> bool:
        """
        构建（或从磁盘加载）实体向量索引。

        Returns:
            True 表示索引可用；False 表示嵌入服务不可用，调用方应回退到字符串匹配。
        """
        # 索引文本一律走 normalize_text：与查询侧同一套规范化，
        # 否则大小写差异会让实体召不回自己（见 normalize_text 的说明）。
        names = [n for n in (normalize_text(x) for x in names) if n]
        if not names:
            return False
        if llm_factory is None:
            return False

        try:
            model = getattr(llm_factory, "embedding_model", "") or ""
        except Exception:
            model = ""
        key = self.cache_key(names, model)

        if use_disk_cache and self.load(key, model):
            # 校验实体集合一致（指纹可能因样本相同而误判，这里做长度校验）
            if len(self.names) == len(names):
                return True
            logger.info("[EntityIndex] 实体数量变化（%d → %d），重建索引",
                        len(self.names), len(names))

        try:
            client = llm_factory.create_embedding()
        except Exception as exc:
            logger.warning("[EntityIndex] 嵌入客户端创建失败: %s", exc)
            return False

        batches: List[Tuple[int, List[str]]] = [
            (i, list(names[i:i + self.batch_size]))
            for i in range(0, len(names), self.batch_size)
        ]
        batch_len = {start: len(texts) for start, texts in batches}
        total = len(batches)
        results: Dict[int, List[List[float]]] = {}
        failed = 0
        logger.info("[EntityIndex] 开始构建向量索引：%d 个实体，%d 批，%d 并发",
                    len(names), total, self.max_workers)

        done = 0
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._embed_batch, client, texts): start
                for start, texts in batches
            }
            for fut in as_completed(futures):
                start = futures[fut]
                try:
                    embs = fut.result(timeout=self.timeout_per_batch)
                except Exception as exc:
                    logger.debug("[EntityIndex] 批次超时/失败: %s", exc)
                    embs = None
                if embs is None or len(embs) != batch_len.get(start, 0):
                    failed += 1
                else:
                    results[start] = embs
                done += 1
                if progress_cb is not None and (done % 5 == 0 or done == total):
                    try:
                        progress_cb(done / total, f"构建实体向量索引 {done}/{total}")
                    except Exception:
                        pass

        if failed:
            logger.warning("[EntityIndex] %d/%d 批次失败", failed, total)

        kept_names: List[str] = []
        kept_types: List[str] = []
        kept_vecs: List[List[float]] = []
        types = list(types) if types else [""] * len(names)
        for start, texts in batches:
            embs = results.get(start)
            if not embs:
                continue
            for offset, text in enumerate(texts):
                if offset >= len(embs):
                    break
                kept_names.append(text)
                kept_types.append(types[start + offset] if start + offset < len(types) else "")
                kept_vecs.append(embs[offset])

        if not kept_vecs:
            logger.warning("[EntityIndex] 未获得任何向量，嵌入服务不可用")
            return False

        matrix = np.asarray(kept_vecs, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        self.matrix = (matrix / norms).astype(np.float32)
        self.names = kept_names
        self.types = kept_types
        self._loaded = True

        coverage = len(kept_names) / max(1, len(names))
        logger.info("[EntityIndex] 索引构建完成：%d/%d 个实体（覆盖 %.1f%%）",
                    len(kept_names), len(names), coverage * 100)

        if use_disk_cache and coverage > 0.95:
            try:
                self.save(key, model)
            except Exception as exc:
                logger.warning("[EntityIndex] 索引保存失败（不影响本次使用）: %s", exc)
        return True

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(self, query_vec: np.ndarray, top_k: int = 50, min_similarity: float = 0.1) -> List[Tuple[str, float, str]]:
        if self.matrix is None or not self.names:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        n = float(np.linalg.norm(q))
        if n <= 0:
            return []
        q = q / n
        sims = self.matrix.dot(q)
        order = np.argsort(sims)[::-1]
        out: List[Tuple[str, float, str]] = []
        for idx in order:
            sim = float(sims[idx])
            if sim <= min_similarity:
                break
            out.append((self.names[idx], sim, self.types[idx] if idx < len(self.types) else ""))
            if len(out) >= top_k:
                break
        return out

    @property
    def ready(self) -> bool:
        return self._loaded and self.matrix is not None and len(self.names) > 0


__all__ = ["EntityVectorIndex", "DEFAULT_INDEX_DIR"]
