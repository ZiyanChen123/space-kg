"""把知识单元回溯成原文分块。按缓存后缀选择 {stem}_{suffix}_chunks.json；strict_suffix 时只接受指定后缀。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import json
import logging
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

ROOT_DIR = ROOT  # noqa: E402
DEFAULT_CHUNK_DIR = ROOT_DIR / "data" / "processed" / "chunks"

@dataclass
class Chunk:
    """一个原始文本分块。"""

    text: str
    chunk_index: int
    source_file: str = ""
    relevance_score: Optional[float] = None
    char_count: Optional[int] = None
    origin: str = "chunk"
    resolved_from: str = ""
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

def file_stem(source_file: str) -> str:
    """把 KG 里的 ``source_file`` 归一到缓存使用的 stem。"""
    if not source_file:
        return ""
    raw = str(source_file).replace("\\", "/").split("/")[-1]
    return Path(raw).stem

def item_source_files(item: Dict[str, Any]) -> List[str]:
    """取出知识单元的来源文件列表（只读取嵌套 source_files）。"""
    from spacekg.agents.data_types import source_file_names

    return source_file_names(item or {})

def item_source_pairs(item: Dict[str, Any]) -> List[Tuple[str, List[int]]]:
    """还原 (来源文件, [分块索引]) 配对；空列表表示配对已丢失。"""
    from spacekg.agents.data_types import get_source_entries

    out: List[Tuple[str, List[int]]] = []
    for entry in get_source_entries(item or {}):
        name = entry.get("file") or ""
        ids = [int(i) for i in (entry.get("chunk_ids") or [])]
        if name and ids:
            out.append((name, ids))
    return out

class ChunkStore:
    """分块缓存读取器（带 LRU 与候选挑选）。"""

    def __init__(
        self,
        chunk_dir: Optional[Path] = None,
        cache_suffix: Optional[str] = None,
        max_loaded_files: int = 32,
        strict_suffix: bool = False,
    ):
        self.chunk_dir = Path(chunk_dir) if chunk_dir else DEFAULT_CHUNK_DIR
        self.cache_suffix = (cache_suffix or "").strip() or None
        self.strict_suffix = bool(strict_suffix)
        self.max_loaded_files = max(1, int(max_loaded_files))

        self._loaded: "OrderedDict[str, Dict[int, Chunk]]" = OrderedDict()
        self._candidate_cache: Dict[str, List[Path]] = {}
        self.diagnostics: Dict[str, int] = {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "ambiguous": 0,
        }

    def _candidates(self, stem: str) -> List[Path]:
        if stem in self._candidate_cache:
            return self._candidate_cache[stem]
        out: List[Path] = []
        if self.chunk_dir.exists() and stem:
            out = sorted(self.chunk_dir.glob(f"{stem}_*_chunks.json"))
        self._candidate_cache[stem] = out
        return out

    def _pick_candidate(self, stem: str, wanted: Sequence[int]) -> Optional[Path]:
        """在多个 suffix 候选中挑一个能覆盖最多目标索引的。"""
        candidates = self._candidates(stem)
        if not candidates:
            return None
        if self.cache_suffix:
            exact = [p for p in candidates if p.name == f"{stem}_{self.cache_suffix}_chunks.json"]
            if exact:
                return exact[0]
            if self.strict_suffix:
                return None
        if len(candidates) == 1:
            return candidates[0]

        wanted_set = {int(i) for i in wanted}
        best: Optional[Path] = None
        best_score = (-1, -1)
        tied: List[Path] = []
        for path in candidates:
            available = set(self._load_chunk_file(path))
            covered = len(wanted_set & available) if wanted_set else 0
            score = (covered, len(available))
            if score > best_score:
                best_score, best, tied = score, path, [path]
            elif score == best_score:
                tied.append(path)
        if best is not None and len(tied) > 1:
            logger.warning(
                "[ChunkStore] %s 有 %d 个候选分块文件分数相同（%s…），已按文件名取 %s；"
                "若该 KG 来自其它配置，请显式传 cache_suffix（如 abl_Q8_agent）",
                stem,
                len(tied),
                ", ".join(t.name for t in tied[:3]),
                best.name,
            )
        return best or candidates[0]

    def _load_chunk_file(self, path: Path) -> Dict[int, Chunk]:
        key = str(path)
        if key in self._loaded:
            self._loaded.move_to_end(key)
            return self._loaded[key]

        chunks: Dict[int, Chunk] = {}
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("[ChunkStore] 读取失败 %s: %s", path, exc)
            self._loaded[key] = chunks
            return chunks

        items = data.get("chunks") if isinstance(data, dict) else data
        for position, item in enumerate(items or []):
            if isinstance(item, str):
                text, index = item, position
                relevance, char_count = None, len(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                index = item.get("chunk_index", item.get("index", position))
                relevance = item.get("relevance_score")
                char_count = item.get("char_count")
            else:
                continue

            text = (text or "").strip()
            if not text:
                continue
            try:
                index = int(index)
            except (TypeError, ValueError):
                index = position
            chunks[index] = Chunk(
                text=text,
                chunk_index=index,
                source_file=path.name,
                relevance_score=relevance if isinstance(relevance, (int, float)) else None,
                char_count=char_count if isinstance(char_count, int) else len(text),
                origin="chunk",
                resolved_from=path.name,
            )

        self._loaded[key] = chunks
        while len(self._loaded) > self.max_loaded_files:
            self._loaded.popitem(last=False)
        return chunks

    def get_chunks(self, source_file: str, indices: Sequence[int]) -> ChunkLookupResult:
        """按 (source_file, chunk_index) 取原文块。"""
        self.diagnostics["lookups"] += 1
        wanted = [int(i) for i in indices]
        result = ChunkLookupResult(source_file=source_file, requested=wanted)

        stem = file_stem(source_file)
        if not stem:
            result.notes.append("source_file 为空，无法定位缓存")
            self.diagnostics["misses"] += 1
            return result

        path = self._pick_candidate(stem, wanted)
        if path is None:
            result.notes.append(f"未找到 {stem}*_chunks.json（缓存目录：{self.chunk_dir}）")
            if self.cache_suffix and self.strict_suffix:
                result.notes.append(
                    f"strict_suffix=True：只接受 {stem}_{self.cache_suffix}_chunks.json，"
                    "不会回退到其它后缀"
                )
            self.diagnostics["misses"] += 1
            return result

        result.resolved_file = path.name
        chunks = self._load_chunk_file(path)
        for index in wanted:
            if index in chunks:
                result.found.append(chunks[index])
            else:
                result.missing.append(index)

        if result.found:
            self.diagnostics["hits"] += 1
        else:
            self.diagnostics["misses"] += 1

        result.found = [
            replace(chunk, source_file=source_file) for chunk in result.found
        ]
        return result

    def get_for_item(self, item: Dict[str, Any]) -> ChunkLookupResult:
        """取出一条知识单元对应的原文块；只接受 (file, chunk_id) 配对。"""
        pairs = item_source_pairs(item)
        files = item_source_files(item)

        if not pairs:
            self.diagnostics["lookups"] += 1
            self.diagnostics["misses"] += 1
            if not files:
                return ChunkLookupResult(notes=["该单元没有 source_files 信息"])
            if len(files) > 1:
                self.diagnostics["ambiguous"] += 1
            return ChunkLookupResult(
                source_file=files[0],
                ambiguous=len(files) > 1,
                notes=[
                    "该单元没有可用的 (file, chunk_id) 配对，拒绝用全局 chunk 并集猜测；"
                    f"files={files}"
                ],
            )

        paired_files = {name for name, _ids in pairs}
        unpaired = list(dict.fromkeys(name for name in files if name not in paired_files))
        merged = ChunkLookupResult(source_file=pairs[0][0])
        if unpaired:
            merged.ambiguous = True
            self.diagnostics["ambiguous"] += 1
            merged.notes.append(
                "以下来源只有文件名、没有 chunk_ids，已跳过："
                f"{unpaired}"
            )
        for name, ids in pairs:
            one = self.get_chunks(name, ids)
            merged.requested.extend(ids)
            merged.found.extend(one.found)
            merged.missing.extend(one.missing)
            if one.resolved_file and not merged.resolved_file:
                merged.resolved_file = one.resolved_file
            merged.notes.extend(n for n in one.notes if n not in merged.notes)
        return merged

    def stats(self) -> Dict[str, Any]:
        n_cache_files = (
            len(list(self.chunk_dir.glob("*_chunks.json"))) if self.chunk_dir.exists() else 0
        )
        return {
            **self.diagnostics,
            "chunk_dir": str(self.chunk_dir),
            "chunk_dir_exists": self.chunk_dir.exists(),
            "n_cache_files": n_cache_files,
            "cache_suffix_hint": self.cache_suffix,
        }

__all__ = [
    "Chunk",
    "ChunkLookupResult",
    "ChunkStore",
    "file_stem",
    "item_source_files",
    "item_source_pairs",
]
