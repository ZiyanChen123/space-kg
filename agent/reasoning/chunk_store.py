"""
chunk_store.py — 从 KG 知识单元回溯原始文本分块

为什么需要这个模块
------------------
KG 里的每个知识单元（实体 / 二元关系 / 超边）都带 ``source_files``
（``[{"file": ..., "chunk_ids": [...]}]``），但此前**没有任何代码把它还原成原文**：

- ``reasoning_cli.SimpleRAG`` 虽然读 ``*_chunks.json``，但它把文件名当语料来源，
  与 KG 的 ``source_file`` 完全对不上，两者之间没有任何 join；
- ``KGInterface`` 不提供任何分块访问接口；
- 曾经的 ``source_chunks`` 字段只存了一句 ``evidence_sentence``，不是原文。

于是假说生成与核验只能看到 LLM 摘要出的一句证据，无法回看上下文。

已知的数据侧缺陷（本模块据此做了容错）
--------------------------------------
1. **缓存后缀不可知**：分块缓存文件名为 ``{stem}{_CACHE_SUFFIX}_chunks.json``，
   同一篇文档在 12 个消融配置下会产出约 12 份。
   → 本模块按 stem glob 出全部候选，优先用 KG metadata 里的 suffix
     （新构建的 KG 会写入），否则**用索引覆盖率挑选**（见 ``_pick_candidate``）。
2. **历史版本会破坏 (file, chunk_id) 配对**：旧 ``dedup`` 只并 chunk_ids 不并
   source_files，旧 ``merge_paper_to_global`` 只并 source_files 不并 chunk_ids。
   → 现在来源只有一个嵌套字段（见 ``agent/data_types``）；读到旧的、
   已丢失归属的文件时按"单文件 → 直接配对"，多文件且无法配对时**标记为
   ambiguous** 并把各候选都带出来，而不是静默给一个可能是错的块。
3. **summarizer 会重编号**：开启摘要时抽取走 ``summaries``，其 ``chunk_index``
   被重设为列表位置，真实父块号在 ``parent_chunk_index``。
   → 分块缓存里查不到该索引时，自动尝试用 ``parent_chunk_index`` 回映射。

缓存截断：chunker 只保留前 100 块，超出部分原文只在 ``*_ingested.json`` 的
``raw_text`` 里。本模块不做分块重建（那需要复现切分逻辑），超出部分会如实
报告为 missing。
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

DEFAULT_CHUNK_DIR = ROOT_DIR / "data" / "processed" / "chunks"
DEFAULT_SUMMARY_DIR = ROOT_DIR / "data" / "processed" / "summaries"

#: 缓存文件名后缀的**已知语法**（pipeline.generate_cache_suffix）：
#:     {输出目录名}_{direct|agent}[_nosum][_noann][_nocr][_noconf][_nodedup]
#: 输出目录名是任意的（如 ``abl_Q8``），且文档 stem 本身也含下划线/点
#: （如 ``10.1002_sctm.18-0218``），因此**无法从文件名可靠反推文档 stem** ——
#: 唯一可靠的锚点是 KG 里的 ``source_file``，见 :func:`file_stem`。
#: 本模块因此不提供任何"猜测式"的后缀剥离，只提供 :func:`cache_key_from_filename`。


def cache_key_from_filename(name: str) -> str:
    """``{stem}{_suffix}_chunks.json`` → ``{stem}{_suffix}``（不做后缀解析）。"""
    base = str(name or "").replace("\\", "/").split("/")[-1]
    for tail in ("_chunks.json", "_summaries.json"):
        if base.endswith(tail):
            return base[: -len(tail)]
    return base


_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_]{1,}")
_STOP = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "has",
    "have",
    "been",
    "not",
    "but",
    "its",
    "their",
    "which",
    "than",
    "into",
    "such",
    "can",
    "may",
    "was",
    "also",
    "these",
    "those",
    "using",
}


# ----------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------


@dataclass
class Chunk:
    """一个原始文本分块。"""

    text: str
    chunk_index: int
    source_file: str = ""
    relevance_score: Optional[float] = None
    char_count: Optional[int] = None
    origin: str = "chunk"  # chunk | summary
    resolved_from: str = ""  # 实际读取的缓存文件名（诊断用）
    #: summarizer 重编号后的"真实父块号"。启用摘要时下游记录的索引是**摘要位置**，
    #: 必须靠这个字段映射回原始块号，否则会取到内容无关的另一块。
    parent_chunk_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "chunk_index": self.chunk_index,
            "source_file": self.source_file,
            "relevance_score": self.relevance_score,
            "char_count": self.char_count or len(self.text),
            "origin": self.origin,
            "resolved_from": self.resolved_from,
            "parent_chunk_index": self.parent_chunk_index,
        }


@dataclass
class ChunkLookupResult:
    """一次回溯的完整结果（含诊断，便于弄清"为什么取不到"）。"""

    source_file: str = ""
    requested: List[int] = field(default_factory=list)
    found: List[Chunk] = field(default_factory=list)
    missing: List[int] = field(default_factory=list)
    resolved_file: str = ""
    ambiguous: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.found)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_file": self.source_file,
            "requested": self.requested,
            "n_found": len(self.found),
            "missing": self.missing,
            "resolved_file": self.resolved_file,
            "ambiguous": self.ambiguous,
            "notes": self.notes,
            "chunks": [c.to_dict() for c in self.found],
        }


# ----------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------


def file_stem(source_file: str) -> str:
    """把 KG 里的 ``source_file`` 归一到缓存使用的 stem。

    入口 ``source_file`` 是调用方给的路径字符串（可能含目录、可能是
    Windows 反斜杠），所以先取 basename 再取 stem。
    """
    if not source_file:
        return ""
    raw = str(source_file).replace("\\", "/").split("/")[-1]
    return Path(raw).stem


def item_source_files(item: Dict[str, Any]) -> List[str]:
    """取出知识单元的来源**文件**列表。

    统一走 ``agent.data_types`` 的规范化读取，兼容新旧所有形态
    （新嵌套 ``source_files`` / 旧扁平列表 / 旧 ``source_file``）。
    """
    from ..data_types import source_file_names

    return source_file_names(item or {})


def item_source_pairs(item: Dict[str, Any]) -> List[Tuple[str, List[int]]]:
    """还原 (来源文件, [分块索引]) **配对**。

    返回空列表表示无法配对（该单元由多篇文档合并、且旧字段已丢失归属），
    调用方应视为 ambiguous 并把候选都带出来，而不是猜一个。
    """
    from ..data_types import get_source_entries

    out: List[Tuple[str, List[int]]] = []
    for e in get_source_entries(item or {}):
        f = e.get("file") or ""
        ids = [int(i) for i in (e.get("chunk_ids") or [])]
        if f and ids:
            out.append((f, ids))
    return out


def _tokenize(text: str) -> List[str]:
    return [
        t.lower() for t in _TOKEN_RE.findall(text or "") if t.lower() not in _STOP and len(t) > 2
    ]


# ----------------------------------------------------------------------
# ChunkStore
# ----------------------------------------------------------------------


class ChunkStore:
    """分块缓存读取器（带 LRU + 候选挑选 + 回退链）。

    用法::

        store = ChunkStore(cache_suffix="Q8")
        res = store.get_for_item(kg_item)        # 单条知识单元
        ctx = store.context_window(res.found[0]) # 前后邻块
        hits = store.search("bone loss", files)  # 全文检索
    """

    def __init__(
        self,
        chunk_dir: Optional[Path] = None,
        summary_dir: Optional[Path] = None,
        cache_suffix: Optional[str] = None,
        max_loaded_files: int = 32,
    ):
        self.chunk_dir = Path(chunk_dir) if chunk_dir else DEFAULT_CHUNK_DIR
        self.summary_dir = Path(summary_dir) if summary_dir else DEFAULT_SUMMARY_DIR
        self.cache_suffix = (cache_suffix or "").strip() or None
        self.max_loaded_files = max(1, int(max_loaded_files))

        self._chunk_files: Dict[str, Path] = {}  # stem -> 选中文件
        self._loaded: "OrderedDict[str, Dict[int, Chunk]]" = OrderedDict()
        self._summaries: "OrderedDict[str, Dict[int, Chunk]]" = OrderedDict()
        self._candidate_cache: Dict[str, List[Path]] = {}
        self.diagnostics: Dict[str, int] = {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "ambiguous": 0,
            "summary_fallbacks": 0,
        }

    # ------------------------------------------------------------------
    # 候选文件挑选
    # ------------------------------------------------------------------
    def _candidates(self, stem: str) -> List[Path]:
        if stem in self._candidate_cache:
            return self._candidate_cache[stem]
        out: List[Path] = []
        if self.chunk_dir.exists() and stem:
            out = sorted(self.chunk_dir.glob(f"{stem}*_chunks.json"))
        self._candidate_cache[stem] = out
        return out

    def _pick_candidate(self, stem: str, wanted: Sequence[int]) -> Optional[Path]:
        """在多个 suffix 候选中挑一个能覆盖最多目标索引的。

        能直接匹配 cache_suffix 时优先用它（唯一无歧义的情况）。
        """
        cands = self._candidates(stem)
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]

        if self.cache_suffix:
            exact = [p for p in cands if p.name == f"{stem}_{self.cache_suffix}_chunks.json"]
            if exact:
                return exact[0]

        wanted_set = {int(i) for i in wanted}
        best: Optional[Path] = None
        best_score = (-1, -1)
        tied: List[Path] = []
        for p in cands:
            loaded = self._load_chunk_file(p)
            avail = set(loaded.keys())
            covered = len(wanted_set & avail) if wanted_set else 0
            # 覆盖率优先，其次块更多（更完整），最后按文件名保证确定性
            score = (covered, len(avail))
            if score > best_score:
                best_score, best, tied = score, p, [p]
            elif score == best_score:
                tied.append(p)
        if best is not None and len(tied) > 1:
            # 静默挑错代价很大：多个配置的分块文件块数相同、索引齐全时分数会打平，
            # 而**不同配置的分块边界并不相同**（标注会往正文里插标记字符，按字符切块随之偏移）。
            # 挑中第一个（文件名序）会让整批条目对错原文块，评测结论跟着错。这里必须喊出来，
            # 并提示调用方用 cache_suffix 明确指定。
            logger.warning(
                "[ChunkStore] %s 有 %d 个候选分块文件分数相同（%s…），已按文件名取 %s；"
                "若该 KG 来自其它配置，请显式传 cache_suffix（如 abl_Q8_agent）",
                stem,
                len(tied),
                ", ".join(t.name for t in tied[:3]),
                best.name,
            )
        return best or cands[0]

    # ------------------------------------------------------------------
    # 文件加载
    # ------------------------------------------------------------------
    def _load_chunk_file(self, path: Path) -> Dict[int, Chunk]:
        key = str(path)
        if key in self._loaded:
            self._loaded.move_to_end(key)
            return self._loaded[key]

        chunks: Dict[int, Chunk] = {}
        try:
            import json

            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("[ChunkStore] 读取失败 %s: %s", path, exc)
            self._loaded[key] = chunks
            return chunks

        items = data.get("chunks") if isinstance(data, dict) else data
        for pos, item in enumerate(items or []):
            if isinstance(item, str):
                text, idx = item, pos
                rel, cc = None, len(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                idx = item.get("chunk_index", item.get("index", pos))
                rel = item.get("relevance_score")
                cc = item.get("char_count")
                parent = item.get("parent_chunk_index")
                if parent is not None:
                    # summarizer 重编号时保留真实父块号，便于回映射
                    try:
                        chunks.setdefault(
                            int(parent),
                            Chunk(
                                text=text,
                                chunk_index=int(parent),
                                source_file=path.name,
                                relevance_score=rel,
                                char_count=cc,
                                origin="summary-parent",
                                resolved_from=path.name,
                            ),
                        )
                    except (TypeError, ValueError):
                        pass
            else:
                continue
            text = (text or "").strip()
            if not text:
                continue
            try:
                idx = int(idx)
            except (TypeError, ValueError):
                idx = pos
            chunks[idx] = Chunk(
                text=text,
                chunk_index=idx,
                source_file=path.name,
                relevance_score=rel if isinstance(rel, (int, float)) else None,
                char_count=cc if isinstance(cc, int) else len(text),
                origin="chunk",
                resolved_from=path.name,
            )

        self._loaded[key] = chunks
        while len(self._loaded) > self.max_loaded_files:
            self._loaded.popitem(last=False)
        return chunks

    def _load_summaries(self, stem: str) -> Dict[int, Chunk]:
        """摘要缓存（summarizer 开启时抽取实际用的文本源）。"""
        if stem in self._summaries:
            self._summaries.move_to_end(stem)
            return self._summaries[stem]

        out: Dict[int, Chunk] = {}
        cands: List[Path] = []
        if self.summary_dir.exists() and stem:
            cands = sorted(self.summary_dir.glob(f"{stem}*_summaries.json"))
        if self.cache_suffix:
            exact = [p for p in cands if p.name == f"{stem}_{self.cache_suffix}_summaries.json"]
            cands = exact + [p for p in cands if p not in exact]

        for path in cands[:3]:
            try:
                import json

                data = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:
                continue
            items = data.get("summaries") if isinstance(data, dict) else data
            for pos, item in enumerate(items or []):
                if not isinstance(item, dict):
                    continue
                text = (item.get("summary") or "").strip()
                if not text:
                    continue
                idx = item.get("chunk_index", pos)
                try:
                    idx = int(idx)
                except (TypeError, ValueError):
                    idx = pos
                parent = item.get("parent_chunk_index")
                try:
                    parent = int(parent) if parent is not None else None
                except (TypeError, ValueError):
                    parent = None
                out.setdefault(
                    idx,
                    Chunk(
                        text=text,
                        chunk_index=idx,
                        source_file=path.name,
                        origin="summary",
                        resolved_from=path.name,
                        parent_chunk_index=parent,
                    ),
                )
            if out:
                break

        self._summaries[stem] = out
        return out

    # ------------------------------------------------------------------
    # 取块
    # ------------------------------------------------------------------
    @staticmethod
    def _map_through_summaries(
        indices: Sequence[int], summaries: Dict[int, "Chunk"]
    ) -> Tuple[List[int], str]:
        """把"摘要位置"映射回"原始块号"。

        summarizer 会按列表位置重编号（真实父块号在 ``parent_chunk_index``），
        所以**启用摘要的配置里，下游记录的索引其实是摘要位置**。摘要位置通常
        落在原始块数范围内，直接拿它去查分块缓存会命中"编号相同但内容无关"的
        另一块，因此必须先回映射。
        """
        if not summaries:
            return [int(i) for i in indices], ""
        mapped: List[int] = []
        changed = 0
        for i in indices:
            i = int(i)
            s = summaries.get(i)
            parent = getattr(s, "parent_chunk_index", None) if s else None
            if isinstance(parent, int) and parent >= 0:
                mapped.append(parent)
                if parent != i:
                    changed += 1
            else:
                mapped.append(i)
        note = (
            f"{changed} 个索引按 summarizer 的 parent_chunk_index 回映射到原始块号"
            if changed
            else ""
        )
        return mapped, note

    def get_chunks(self, source_file: str, indices: Sequence[int]) -> ChunkLookupResult:
        """按 (source_file, chunk_index) 取原文块。"""
        self.diagnostics["lookups"] += 1
        wanted = [int(i) for i in indices]
        res = ChunkLookupResult(source_file=source_file, requested=wanted)

        stem = file_stem(source_file)
        if not stem:
            res.notes.append("source_file 为空，无法定位缓存")
            self.diagnostics["misses"] += 1
            return res

        # 该配置启用了摘要 → 索引是摘要位置，先映射回原始块号
        summaries = self._load_summaries(stem)
        lookup, map_note = self._map_through_summaries(wanted, summaries)
        if map_note:
            res.notes.append(map_note)

        path = self._pick_candidate(stem, lookup)
        if path is None:
            res.notes.append(f"未找到 {stem}*_chunks.json（缓存目录：{self.chunk_dir}）")
            self.diagnostics["misses"] += 1
            return res

        res.resolved_file = path.name
        chunks = self._load_chunk_file(path)
        for orig, idx in zip(wanted, lookup):
            if idx in chunks:
                res.found.append(chunks[idx])
            else:
                res.missing.append(orig)

        if res.missing:
            # summarizer 重编号：回映射到摘要缓存
            summaries = self._load_summaries(stem)
            recovered = []
            for i in res.missing:
                s = summaries.get(i)
                if s is not None:
                    recovered.append(s)
                    self.diagnostics["summary_fallbacks"] += 1
            if recovered:
                res.found.extend(recovered)
                res.notes.append(f"{len(recovered)} 个索引来自摘要缓存（summarizer 重编号）")
                res.missing = [
                    i for i in res.missing if i not in {c.chunk_index for c in recovered}
                ]

        if res.found:
            self.diagnostics["hits"] += 1
        else:
            self.diagnostics["misses"] += 1
            if not path.name.startswith(stem):
                res.notes.append("候选文件名与 stem 不匹配")

        # Chunk.source_file 用**调用方给的文档名**（= KG 里的 source_file），
        # 而不是磁盘上的缓存文件名：同一篇文档在 12 个消融配置下有多份缓存，
        # 把缓存文件名回传给上层（审计报告 / 前端）会让人误以为来源是另一个文件。
        # 实际读的是哪个缓存文件记录在 resolved_from 里。
        for c in res.found:
            if not c.resolved_from:
                c.resolved_from = path.name
            c.source_file = source_file
        return res

    def get_for_item(self, item: Dict[str, Any]) -> ChunkLookupResult:
        """取出一条知识单元对应的原文块（含配对歧义诊断）。"""
        pairs = item_source_pairs(item)
        files = item_source_files(item)

        if not pairs:
            # 无法确定配对：把全部候选带出来并标记 ambiguous
            from ..data_types import source_chunk_ids as _all_chunk_ids

            all_ids = _all_chunk_ids(item)
            if not files:
                self.diagnostics["lookups"] += 1
                self.diagnostics["misses"] += 1
                return ChunkLookupResult(notes=["该单元没有 source_files 信息"])
            if len(files) > 1 and all_ids:
                self.diagnostics["ambiguous"] += 1
            merged = ChunkLookupResult(source_file=files[0], requested=all_ids)
            merged.ambiguous = len(files) > 1 and bool(all_ids)
            if merged.ambiguous:
                merged.notes.append(
                    f"该单元由 {len(files)} 篇文档合并而来，"
                    "(file, chunk_id) 配对已丢失，以下为各文件候选取并集"
                )
            for f in files[:4] if merged.ambiguous else files[:1]:
                one = self.get_chunks(f, all_ids)
                for c in one.found:
                    if not any(
                        c.source_file == x.source_file and c.chunk_index == x.chunk_index
                        for x in merged.found
                    ):
                        merged.found.append(c)
                merged.missing = sorted(set(merged.missing) | set(one.missing))
                if one.resolved_file and not merged.resolved_file:
                    merged.resolved_file = one.resolved_file
                merged.notes.extend(n for n in one.notes if n not in merged.notes)
            return merged

        merged = ChunkLookupResult(source_file=pairs[0][0])
        for f, ids in pairs:
            one = self.get_chunks(f, ids)
            merged.requested.extend(ids)
            merged.found.extend(one.found)
            merged.missing.extend(one.missing)
            if one.resolved_file and not merged.resolved_file:
                merged.resolved_file = one.resolved_file
            merged.notes.extend(n for n in one.notes if n not in merged.notes)
        return merged

    # ------------------------------------------------------------------
    def context_window(self, chunk: Chunk, window: int = 1) -> List[Chunk]:
        """取某个块的相邻块（±window），用于给假说生成更完整的上下文。"""
        if window <= 0:
            return [chunk]
        stem = None
        # resolved_from 形如 {stem}{suffix}_chunks.json；直接按 source_file 找
        indices = list(range(chunk.chunk_index - window, chunk.chunk_index + window + 1))
        if chunk.origin in ("summary", "summary-parent"):
            return [chunk]
        # 用已解析的文件名反查 stem：去掉尾部 _{suffix}_chunks.json
        m = re.match(r"^(.*?)(?:_[A-Za-z0-9_\-]*)?_chunks\.json$", chunk.resolved_from or "")
        stem = m.group(1) if m else ""
        if not stem:
            return [chunk]
        chunks = self._load_chunk_file(self.chunk_dir / chunk.resolved_from)
        out = [chunks[i] for i in indices if i in chunks]
        return out or [chunk]

    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        source_files: Optional[Sequence[str]] = None,
        top_k: int = 5,
    ) -> List[Chunk]:
        """在指定文档的分块里做词法检索（覆盖该文档全部块，不限已链接块）。

        这样假说生成/核验可以主动去找"某条断言在原文里到底怎么写的"，
        而不只是被动接收抽取阶段链接的那一个块。
        """
        terms = _tokenize(query)
        if not terms:
            return []
        files = list(source_files or [])
        if not files:
            return []

        scored: List[Tuple[float, Chunk]] = []
        for f in files[:6]:
            stem = file_stem(f)
            path = self._pick_candidate(stem, [])
            if path is None:
                continue
            for chunk in self._load_chunk_file(path).values():
                low = chunk.text.lower()
                hit_terms = sum(1 for t in terms if t in low)
                if not hit_terms:
                    continue
                # 覆盖率 + 词频，长度归一，避免长块刷分
                freq = sum(low.count(t) for t in terms)
                score = hit_terms / len(terms) + 0.1 * min(freq, 5) / 5
                scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[: max(1, int(top_k))]]

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def available_cache_keys(self) -> List[str]:
        """缓存目录下所有缓存键（= 文件名去掉 ``_chunks.json``）。

        **不做后缀解析**：后缀里含任意输出目录名，且文档 stem 本身也可能含
        下划线，从文件名反推 stem 是不可靠的（曾把 ``space_bone_2021_Q8``
        误解析成 ``space``）。要得到真正的文档 stem，请用 KG 的 source_file，
        见 :func:`file_stem`。
        """
        if not self.chunk_dir.exists():
            return []
        return sorted(cache_key_from_filename(p.name) for p in self.chunk_dir.glob("*_chunks.json"))

    def count_caches_per_document(self, source_files: Sequence[str]) -> Dict[str, int]:
        """按 **KG 给出的文档**统计每篇文档有几份分块缓存。

        这是"缓存后缀不可知"问题的直接证据：同一篇文档在多个消融配置下
        会有多份缓存。用 KG 的 source_file 作为精确锚点，而不是靠文件名解析。
        """
        out: Dict[str, int] = {}
        for f in source_files or []:
            stem = file_stem(f)
            if not stem:
                continue
            out[str(f).split("/")[-1]] = len(self._candidates(stem))
        return out

    def stats(self) -> Dict[str, Any]:
        keys = self.available_cache_keys()
        return {
            **self.diagnostics,
            "chunk_dir": str(self.chunk_dir),
            "chunk_dir_exists": self.chunk_dir.exists(),
            "summary_dir": str(self.summary_dir),
            "summary_dir_exists": self.summary_dir.exists(),
            "n_cache_files": len(keys),
            # 没有文档→缓存的映射表，只能给出"缓存条目数"作为文档数的上界；
            # 精确的每文档命中情况请用 count_caches_per_document()。
            "n_documents_cached": len(set(keys)),
            "cache_suffix_hint": self.cache_suffix,
        }


__all__ = [
    "Chunk",
    "ChunkLookupResult",
    "ChunkStore",
    "file_stem",
    "cache_key_from_filename",
    "item_source_files",
    "item_source_pairs",
]
