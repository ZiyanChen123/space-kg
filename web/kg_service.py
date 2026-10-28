"""web/kg_service.py — 知识图谱加载与缓存服务。"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.kgstore import (
    SQLiteKGStore,
    is_db_path,
    list_kg_files,
    resolve_kg_path,
)

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
KG_DIR = ROOT_DIR / "data" / "final"


#: 真实图谱的名字只含字母数字下划线；带第二个点的都是修复过程留下的快照。
_KG_NAME_RE = re.compile(r"^kg_global[A-Za-z0-9_]*$")
_SNAPSHOT_MARKERS = (
    ".pre_dedupfix",
    ".pre_suffixfix",
    ".before_rebuild",
    ".dedupfix",
    ".corrupt-",
    ".bak",
    ".old",
)


def _natural_key(name: str) -> str:
    """自然排序键：数字按数值补零，避免 Q10 排在 Q2 前面。

    全部返回字符串，避免不同长度名字比较时出现 int 与 str 相比的 TypeError。
    """
    return "".join(t.rjust(6, "0") if t.isdigit() else t for t in re.split(r"(\d+)", name))


def _is_snapshot(name: str) -> bool:
    """判断某个 stem 是不是备份快照而不是一张真实图谱。

    只能按名字判断：快照与真图同在 ``data/final`` 下，所以只能在列举时过滤。
    """
    if any(m in name for m in _SNAPSHOT_MARKERS):
        return True
    return not _KG_NAME_RE.match(name)


def _paper_stem(file_or_stem: str) -> str:
    """来源文件名 → 论文 stem（去掉路径与 .md/.txt 后缀），用于查标题索引。"""
    name = str(file_or_stem or "").replace("\\", "/").split("/")[-1]
    for suf in (".markdown", ".md", ".txt"):
        if name.lower().endswith(suf):
            return name[: -len(suf)]
    return name


#: 摄取缓存目录。文章标题从这里读；模块级常量是为了让测试能指到临时目录。
INGESTED_DIR = ROOT_DIR / "data" / "processed" / "ingested"

_TITLE_CACHE: Dict[str, Dict[str, str]] = {}
_TITLE_LOCK = threading.Lock()


def _title_index() -> Dict[str, str]:
    """{论文 stem: 文章标题}，来源是摄取缓存。

    用摄取缓存而不是单篇 KG：它不带消融缓存后缀、各组共享，同一篇论文在任何一组里
    都查到同一个标题。扫描一次后按目录缓存。
    """
    key = str(INGESTED_DIR)
    cached = _TITLE_CACHE.get(key)
    if cached is not None:
        return cached
    with _TITLE_LOCK:
        cached = _TITLE_CACHE.get(key)
        if cached is not None:
            return cached
        idx: Dict[str, str] = {}
        if INGESTED_DIR.exists():
            for p in INGESTED_DIR.glob("*_ingested.json"):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    continue
                md = data.get("metadata") if isinstance(data, dict) else None
                title = str((md or {}).get("title") or "").strip()
                if title and title.upper() != "N/A":
                    idx[p.name[: -len("_ingested.json")]] = title
        else:
            logger.info("[KGService] 没有摄取缓存目录 %s，来源标题将留空", INGESTED_DIR)
        _TITLE_CACHE[key] = idx
        logger.info("[KGService] 标题索引: %d 篇（来自 %s）", len(idx), INGESTED_DIR)
        return idx


def _with_titles(entries: Any) -> Any:
    """给来源条目补上 ``title``（查不到就空串，前端自行决定怎么显示）。"""
    if not isinstance(entries, list):
        return entries
    titles = _title_index()
    return [
        {**e, "title": titles.get(_paper_stem(e.get("file", "")), "")} if isinstance(e, dict) else e
        for e in entries
    ]


def _hyper_id(h: Dict[str, Any], seq: int) -> str:
    """超边在图里的节点 id。

    统一加 ``hyper::`` 前缀：实体名与超边 id 本是两套命名空间，不加前缀一旦撞名
    （或旧数据里超边没有 id）就会把两个东西混成一个节点。
    """
    raw = h.get("id") or f"seq{seq}"
    return f"hyper::{raw}"


def _hyper_node(h: Dict[str, Any], members: List[str], seq: int) -> Dict[str, Any]:
    """超边的"元节点"表示。``type`` 用伪类别 ``__hyper__``，前端据此画菱形。"""
    desc = (h.get("description") or "").strip()
    label = desc[:24] + ("…" if len(desc) > 24 else "") or "超边"
    return {
        "id": _hyper_id(h, seq),
        "type": "__hyper__",
        "kind": "hyperedge",
        "label": label,
        "description": desc[:220],
        "members": members,
        # 度数 = 成员数：元节点大小按"它把多少实体连在一起"来定
        "degree": len(members),
    }


class LoadedKG:
    """一张已加载（或按需加载）的图谱。

    ``.db`` 走 :class:`SQLiteKGStore`：``data`` / ``interface`` / ``stats`` 都是
    惰性属性，列表与检索端点可以只查索引，不把整图搬进内存；``.json`` 仍按
    原行为一次性读入。
    """

    def __init__(
        self,
        name: str,
        path: Path,
        *,
        data: Optional[Dict[str, Any]] = None,
        store: Optional[SQLiteKGStore] = None,
        loaded_at: Optional[float] = None,
        mtime_at_load: float = 0.0,
        stats_fn=None,
    ):
        self.name = name
        self.path = path
        self.store = store
        self.loaded_at = loaded_at if loaded_at is not None else time.time()
        self.mtime_at_load = mtime_at_load
        self._data = data
        self._interface = None
        self._stats: Optional[Dict[str, Any]] = None
        self._stats_fn = stats_fn

    @property
    def backend(self) -> str:
        return "sqlite" if self.store is not None else "json"

    @property
    def data(self) -> Dict[str, Any]:
        if self._data is None:
            self._data = self.store.load() if self.store is not None else {}
        return self._data

    @property
    def interface(self):
        if self._interface is None:
            from agent.reasoning.kg_interface import KGInterface

            self._interface = KGInterface(self.data, llm_factory=None)
        return self._interface

    @property
    def stats(self) -> Dict[str, Any]:
        if self._stats is None:
            if self._stats_fn is not None:
                self._stats = self._stats_fn()
            else:
                self._stats = {}
        return self._stats

    @property
    def n_entities(self) -> int:
        if self.store is not None:
            return self.store.counts()["knowledge_nodes"]
        return len(self.data.get("knowledge_nodes", []))

    @property
    def n_binary(self) -> int:
        if self.store is not None:
            return self.store.counts()["binary_relations"]
        return len(self.data.get("binary_relations", []))

    @property
    def n_hyperedges(self) -> int:
        if self.store is not None:
            return self.store.counts()["hyperedges"]
        return len(self.data.get("hyperedges", []))

    def close(self) -> None:
        if self.store is not None:
            self.store.close()


class KGService:
    def __init__(self, kg_dir: Optional[Path] = None):
        self.kg_dir = Path(kg_dir) if kg_dir else KG_DIR
        self._cache: Dict[str, LoadedKG] = {}
        self._chunk_stores: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def _chunk_store(self, loaded: LoadedKG):
        """按 (KG, cache_suffix) 复用 ChunkStore；分块缓存按文档懒加载。"""
        if loaded.store is not None:
            # 只读 meta 表，不触发整图载入
            suffix = (loaded.store.get_metadata() or {}).get("cache_suffix") or ""
        else:
            suffix = (loaded.data.get("metadata") or {}).get("cache_suffix") or ""
        key = f"{loaded.name}::{suffix}"
        with self._lock:
            if key in self._chunk_stores:
                return self._chunk_stores[key]
        store = None
        try:
            from agent.reasoning.chunk_store import ChunkStore

            store = ChunkStore(cache_suffix=suffix or None)
        except Exception as exc:  # 展示层不应因回溯失败而 500
            logger.warning("[KGService] ChunkStore 初始化失败: %s", exc)
        with self._lock:
            self._chunk_stores[key] = store
        return store

    def resolve_chunks(
        self, loaded: LoadedKG, item: Dict[str, Any], limit: int = 6
    ) -> Dict[str, Any]:
        """把一条知识单元回溯到原文分块（供前端「查看原始分块」）。"""
        from agent.data_types import get_source_entries

        payload: Dict[str, Any] = {
            "source_files": _with_titles(get_source_entries(item)),
            "found": False,
            "chunks": [],
            "notes": [],
        }
        store = self._chunk_store(loaded)
        if store is None:
            payload["notes"] = ["分块缓存不可用（data/processed/chunks 缺失或未同步）"]
            return payload
        try:
            res = store.get_for_item(item)
        except Exception as exc:
            payload["notes"] = [f"回溯失败: {exc}"]
            return payload
        payload["found"] = res.found
        payload["resolved_file"] = res.resolved_file
        payload["ambiguous"] = res.ambiguous
        payload["requested"] = res.requested
        payload["missing"] = res.missing
        payload["notes"] = list(res.notes)
        titles = _title_index()
        payload["chunks"] = [
            {
                "source_file": c.source_file,
                "chunk_index": c.chunk_index,
                "origin": c.origin,
                "char_count": c.char_count or len(c.text),
                # 每块带文章标题：「查看原始分块」的块头除了文件名还能显示是哪篇文章
                "title": titles.get(_paper_stem(c.source_file), ""),
                # 返回完整分块。分块本身已经受 chunk_size 限制（默认 3000 字符），
                # 再截一次只会让前端看到半句话，没有意义。
                "text": c.text,
            }
            for c in res.found[:limit]
        ]
        return payload

    def list_available(self) -> List[Dict[str, Any]]:
        """列出可选的全局知识图谱（``kg_global*.db`` / ``.json``）。

        逐篇 ``*_result.json`` 不在这里列（几百个文件既没人选也没人看），
        它们通过实体/超边的原文分块接口按需访问。同一 stem 同时存在
        ``.db`` 与 ``.json`` 时只列数据库（DB 主存，JSON 视作导出副本）。
        """
        out: List[Dict[str, Any]] = []
        if not self.kg_dir.exists():
            return out
        for path in list_kg_files(self.kg_dir, "kg_global*"):
            name = path.stem
            if name.endswith("_error"):
                continue
            if _is_snapshot(name):
                # 修复/回溯留下的备份快照：留档但不该出现在选择器里
                continue
            try:
                size_mb = round(path.stat().st_size / 1024 / 1024, 2)
            except OSError:
                size_mb = 0.0
            out.append(
                {
                    "name": name,
                    "file": path.name,
                    "size_mb": size_mb,
                    "loaded": name in self._cache,
                    "is_global": True,
                    "backend": "sqlite" if is_db_path(path) else "json",
                }
            )
        # 自然排序（P1…P4、Q1…Q8）；默认加载哪张图交给 default_name()
        out.sort(key=lambda x: _natural_key(x["name"]))
        return out

    def default_name(self) -> Optional[str]:
        """默认加载的图谱：优先本系统 Q8，其次列表第一个。"""
        avail = self.list_available()
        if not avail:
            return None
        names = [x["name"] for x in avail]
        for preferred in ("kg_global_Q8", "kg_global"):
            if preferred in names:
                return preferred
        return names[0]

    def _resolve_path(self, name: str) -> Path:
        name = (name or "").strip()
        if not name:
            name = self.default_name() or ""
        if not name:
            raise FileNotFoundError("data/final/ 下没有任何知识图谱文件")
        return resolve_kg_path(name, kg_dir=self.kg_dir)

    @staticmethod
    def _latest_mtime(path: Path) -> float:
        """主文件与 ``-wal`` 侧车里最新的 mtime。"""
        latest = 0.0
        for candidate in (path, path.with_name(path.name + "-wal")):
            try:
                latest = max(latest, candidate.stat().st_mtime)
            except OSError:
                continue
        return latest or time.time()

    def _needs_reload(self, cached: LoadedKG, path: Path) -> bool:
        """判断磁盘文件是否比缓存新（数据库还要看 WAL 侧车文件）。"""
        return self._latest_mtime(path) > cached.mtime_at_load + 0.001

    def load(self, name: str = "", force: bool = False) -> LoadedKG:
        """加载或从缓存返回。

        每次调用都会 stat 一次磁盘文件，mtime 比缓存记录新就自动重新加载，这样后台
        pipeline 更新同名文件后 Web 端无需重启；``force`` 忽略该检查强制重读。
        """
        path = self._resolve_path(name)
        key = path.stem

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and not force and not self._needs_reload(cached, path):
                return cached

            if cached is not None:
                reason = "force" if force else "mtime changed"
                logger.info("[KGService] reloading %s (%s)", path.name, reason)

            logger.info("[KGService] 正在加载 %s ...", path.name)
            t0 = time.time()

            if is_db_path(path):
                store = SQLiteKGStore(path, create=False)
                loaded = LoadedKG(
                    name=key,
                    path=path,
                    store=store,
                    loaded_at=time.time(),
                )
                # 总览数字仍走 kg_stats 的唯一口径；只在该端点真正读取时才算
                loaded._stats_fn = lambda: self._compute_stats(loaded.data)
            else:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                loaded = LoadedKG(
                    name=key,
                    path=path,
                    data=data,
                    loaded_at=time.time(),
                    stats_fn=lambda: self._compute_stats(data),
                )

            # 打开连接可能改写 journal_mode 而刷新 mtime，必须等加载完成后再记基线，
            # 否则下次调用会误判为「磁盘更新了」并无限重载。
            loaded.mtime_at_load = self._latest_mtime(path)

            logger.info(
                "[KGService] %s 加载完成(%s)：实体 %d，二元关系 %d，超边 %d（%.1fs）",
                key,
                loaded.backend,
                loaded.n_entities,
                loaded.n_binary,
                loaded.n_hyperedges,
                time.time() - t0,
            )
            if cached is not None:
                cached.close()
            self._cache[key] = loaded
            return loaded

    @staticmethod
    def _compute_stats(data: Dict[str, Any]) -> Dict[str, Any]:
        """总览卡片的数字。

        计数、映射率、质量均值**一律取** ``agent.analysis.kg_stats`` 的口径 —— 这里
        曾经自己又算了一遍质量均值，与「唯一口径」模块两套实现并存，同一份 KG 在
        不同页面会给出不同的数字。只有类型分布与超边均长属于展示层，留在本地。
        """
        from collections import Counter

        # 口径唯一来源：计数 / 映射率 / 质量三指标
        from agent.analysis.kg_stats import (
            QUALITY_METRICS,
            iter_items,
            normalize_status,
            quality_summary,
            structural_counts,
        )

        counts = structural_counts(data)
        entities = iter_items(data, "entity")
        binary = iter_items(data, "binary")
        hyper = iter_items(data, "hyper")

        quality = quality_summary(data)

        def means(item_type: str) -> Dict[str, float]:
            # 空集合时 _describe 给的是 None，卡片要的是 0.0；其余位置统一 4 位小数。
            return {m: round(quality[item_type][m]["mean"] or 0.0, 4) for m in QUALITY_METRICS}

        hyper_sizes = [len(h.get("entities") or []) for h in hyper]
        return {
            "n_entities": counts["entity"],
            "n_binary_relations": counts["binary"],
            "n_hyperedges": counts["hyperedge"],
            "entity_types": dict(Counter(e.get("type", "Unknown") for e in entities).most_common()),
            "relation_types": dict(
                Counter(b.get("relation", "Unknown") for b in binary).most_common(30)
            ),
            "avg_hyperedge_size": round(sum(hyper_sizes) / len(hyper_sizes), 3)
            if hyper_sizes
            else 0.0,
            "n_mapped_entities": normalize_status(data)["mapped"],
            "entity_quality": means("entity"),
            "binary_quality": means("binary"),
            "hyperedge_quality": means("hyperedge"),
        }

    def search_entities(
        self,
        kg_name: str,
        query: str = "",
        etype: str = "",
        limit: int = 50,
        offset: int = 0,
        sort: str = "degree",
    ) -> Dict[str, Any]:
        loaded = self.load(kg_name)
        sort_key = (sort or "degree").lower()

        if loaded.store is not None:
            hits, total = loaded.store.search_entities(
                query=query or "",
                etype=etype or "",
                limit=limit,
                offset=offset,
                sort=sort_key,
            )
            return {
                "total": total,
                "offset": offset,
                "limit": limit,
                "sort": sort_key,
                "items": [self._entity_brief(h.item, loaded, degree=h.degree) for h in hits],
            }

        q = (query or "").strip().lower()
        items = []
        for ent in loaded.data.get("knowledge_nodes", []):
            if etype and (ent.get("type") or "").upper() != etype.upper():
                continue
            if q:
                hay = f"{ent.get('name', '')} {ent.get('description', '')}".lower()
                if q not in hay:
                    continue
            items.append(ent)

        briefs = [self._entity_brief(e, loaded) for e in items]

        if sort_key == "name":
            briefs.sort(key=lambda b: (b.get("name") or "").lower())
        elif sort_key == "confidence":
            briefs.sort(key=lambda b: -float((b.get("quality") or {}).get("confidence") or 0.0))
        elif sort_key == "relevance":
            briefs.sort(key=lambda b: -float((b.get("quality") or {}).get("relevance") or 0.0))
        else:
            briefs.sort(key=lambda b: -(b.get("degree") or 0))

        total = len(briefs)
        return {
            "total": total,
            "offset": offset,
            "limit": limit,
            "sort": sort_key,
            "items": briefs[offset : offset + limit],
        }

    @staticmethod
    def _entity_brief(
        ent: Dict[str, Any], loaded: "LoadedKG", degree: Optional[int] = None
    ) -> Dict[str, Any]:
        from agent.data_types import get_source_entries, source_file_names

        name = ent.get("name", "")
        files = source_file_names(ent)
        if degree is None:
            if loaded.store is not None:
                degree = loaded.store.degree_of(name or ent.get("id") or "")
            else:
                degree = (
                    len(loaded.interface.get_relations_from(name))
                    + len(loaded.interface.get_relations_to(name))
                    + len(loaded.interface.get_hyperedges_with_entity(name))
                )
        return {
            "id": ent.get("id", ""),
            "name": name,
            "type": ent.get("type", ""),
            "description": (ent.get("description") or "")[:400],
            "evidence_sentence": (ent.get("evidence_sentence") or "")[:400],
            "source_files": _with_titles(get_source_entries(ent)),
            "source_file": files[0] if files else "",
            "n_source_files": len(files),
            "normalized_id": ent.get("normalized_id", "N/A"),
            "normalized_name": ent.get("normalized_name", ""),
            "quality": ent.get("quality") or {},
            "degree": degree,
        }

    @staticmethod
    def _relation_view(r: Dict[str, Any]) -> Dict[str, Any]:
        from agent.data_types import get_source_entries, source_file_names

        files = source_file_names(r)
        return {
            "head": r.get("head"),
            "relation": r.get("relation"),
            "tail": r.get("tail"),
            "confidence": r.get("confidence"),
            "evidence_sentence": (r.get("evidence_sentence") or "")[:300],
            "source_files": _with_titles(get_source_entries(r)),
            "source_file": files[0] if files else "",
        }

    @staticmethod
    def _hyperedge_view(h: Dict[str, Any]) -> Dict[str, Any]:
        from agent.data_types import get_source_entries, source_file_names

        files = source_file_names(h)
        return {
            "id": h.get("id", ""),
            "entities": h.get("entities", []),
            "description": (h.get("description") or "")[:400],
            "confidence": h.get("confidence"),
            "evidence_sentence": (h.get("evidence_sentence") or "")[:300],
            "source_files": _with_titles(get_source_entries(h)),
            "source_file": files[0] if files else "",
        }

    def get_entity_detail(
        self, kg_name: str, name: str, max_items: int = 40, with_chunks: bool = True
    ) -> Dict[str, Any]:
        """实体详情。

        ``with_chunks=False`` 用于只画子图的调用方（避免为每个中心节点读分块缓存）。

        只在精确命中时返回实体：拿模糊检索第一条冒充会让用户「点 A 显示 B」且没有任何
        提示；miss 时把模糊候选作为 ``suggestions`` 交给前端做「你是不是想找」。
        """
        loaded = self.load(kg_name)
        store = loaded.store
        ent = (
            store.get_entity(name) if store is not None else loaded.interface.get_entity(name)
        )  # 内部已做 strip + 小写
        if not ent:
            return {
                "found": False,
                "query": name,
                # 仅作为候选提示，前端必须显式说明这是"相似"而非"就是它"
                "suggestions": [
                    c.get("name")
                    for c in loaded.interface.search_entity(name, fuzzy=True, top_k=5)
                    if c.get("name")
                ],
            }

        canonical = ent.get("name", name)
        if store is not None:
            out_relations = store.relations_from(canonical)
            in_relations = store.relations_to(canonical)
            hyperedges = store.hyperedges_with(canonical)
        else:
            out_relations = loaded.interface.get_relations_from(canonical)
            in_relations = loaded.interface.get_relations_to(canonical)
            hyperedges = loaded.interface.get_hyperedges_with_entity(canonical)
        return {
            "found": True,
            "entity": self._entity_brief(ent, loaded),
            # 实体自身的原文回溯：前端的「原始分块」面板直接用这个结果，
            # 不需要为每条知识单元再发一次请求。
            "chunks": (
                self.resolve_chunks(loaded, ent, limit=6)
                if with_chunks
                else {"found": False, "chunks": [], "notes": ["未请求原文分块"]}
            ),
            "out_relations": [self._relation_view(r) for r in out_relations[:max_items]],
            "in_relations": [self._relation_view(r) for r in in_relations[:max_items]],
            "hyperedges": [self._hyperedge_view(h) for h in hyperedges[:max_items]],
        }

    def locate_item(
        self,
        kg_name: str,
        kind: str,
        name: str = "",
        head: str = "",
        relation: str = "",
        tail: str = "",
        entities: str = "",
        description: str = "",
    ) -> Optional[Dict[str, Any]]:
        """按字段在 KG 中定位一条知识单元（供分块回溯接口使用）。

        只做等值/精确匹配：前端传来的是它刚展示过的字段值，模糊匹配会回溯到错误单元。
        """
        loaded = self.load(kg_name)
        kind = (kind or "entity").lower()
        store = loaded.store

        if store is not None:
            if kind == "entity":
                return store.locate_entity(name)
            if kind == "binary":
                return store.locate_relation(head, relation, tail)
            members = [x for x in (entities or "").split("|") if x]
            found = store.locate_hyperedge(members, description)
            if found is None and description:
                # 与原 JSON 逻辑一致：描述对不上时退回「同成员集合的第一条」
                found = store.locate_hyperedge(members, "")
            return found

        data = loaded.data

        if kind == "entity":
            for e in data.get("knowledge_nodes", []):
                if e.get("name") == name or e.get("id") == name:
                    return e
            for e in data.get("knowledge_nodes", []):
                for alias in e.get("original_names") or []:
                    if alias == name:
                        return e
            return None

        if kind == "binary":
            for b in data.get("binary_relations", []):
                if (
                    b.get("head") == head
                    and b.get("relation") == relation
                    and b.get("tail") == tail
                ):
                    return b
            return None

        members = [x for x in (entities or "").split("|") if x]
        members_key = sorted(members)
        for h in data.get("hyperedges", []):
            if sorted(h.get("entities") or []) == members_key:
                if not description or (h.get("description") or "")[:400] == description:
                    return h
        for h in data.get("hyperedges", []):
            if sorted(h.get("entities") or []) == members_key:
                return h
        return None

    def graph_sample(self, kg_name: str, limit: int = 200, focus: str = "") -> Dict[str, Any]:
        """子图采样：实体 + 二元关系 + 超边元节点。

        超边按元节点返回：``kind="hyperedge"`` 的节点，以及与每个成员实体之间的无向边
        （``directed=False, kind="member"``）。只画两两二元边会丢掉「若干实体共同参与
        同一过程」的语义（N 个成员退化成 N² 条边），前端把超边画成菱形即可。
        """
        loaded = self.load(kg_name)
        store = loaded.store
        # 超边元节点数量上限：它们是"解释性"节点，不该淹没实体
        max_hyper = max(6, limit // 4)

        def binary_degree(node: str) -> int:
            if store is not None:
                return store.binary_degree_of(node)
            return len(loaded.interface.get_relations_from(node)) + len(
                loaded.interface.get_relations_to(node)
            )

        def entity_of(node: str) -> Dict[str, Any]:
            if store is not None:
                return store.get_entity(node) or {}
            return loaded.interface.get_entity(node) or {}

        if focus:
            detail = self.get_entity_detail(kg_name, focus, max_items=limit, with_chunks=False)
            if not detail.get("found"):
                return {"nodes": [], "links": [], "focus": focus}

            node_map: Dict[str, Dict[str, Any]] = {}
            links: List[Dict[str, Any]] = []

            center = detail["entity"]
            node_map[center["name"]] = {
                "id": center["name"],
                "type": center["type"],
                "kind": "entity",
                "degree": center["degree"],
                "center": True,
            }
            for r in detail["out_relations"] + detail["in_relations"]:
                for n in (r["head"], r["tail"]):
                    if n and n not in node_map:
                        node_map[n] = {
                            "id": n,
                            "type": entity_of(n).get("type", ""),
                            "kind": "entity",
                            "degree": binary_degree(n),
                        }
                links.append(
                    {
                        "source": r["head"],
                        "target": r["tail"],
                        "relation": r["relation"],
                        "confidence": r["confidence"],
                        "kind": "binary",
                        "directed": True,
                    }
                )

            added = 0
            for h in detail["hyperedges"]:
                if added >= max_hyper:
                    break
                members = [e for e in (h.get("entities") or []) if e]
                if len(members) < 2:
                    continue
                node_map[_hyper_id(h, added)] = _hyper_node(h, members, added)
                for e in members:
                    if e not in node_map:
                        node_map[e] = {
                            "id": e,
                            "type": entity_of(e).get("type", ""),
                            "kind": "entity",
                            "degree": binary_degree(e),
                        }
                    links.append(
                        {
                            "source": _hyper_id(h, added),
                            "target": e,
                            "relation": "成员",
                            "confidence": h.get("confidence"),
                            "kind": "member",
                            "directed": False,
                        }
                    )
                added += 1
            return {"nodes": list(node_map.values()), "links": links, "focus": focus}

        cap = max(10, min(limit, 400))
        if store is not None:
            # 子图节点度数只看二元关系；与旧 JSON 路径保持同一排序口径
            hits = store.top_entities(cap, include_hyperedges=False)
            scored = [
                (h.degree, h.item.get("name", ""), h.item.get("type", ""))
                for h in hits
                if h.item.get("name")
            ]
            scored.sort(reverse=True)
        else:
            scored = []
            for ent in loaded.data.get("knowledge_nodes", []):
                name = ent.get("name", "")
                if not name:
                    continue
                deg = len(loaded.interface.get_relations_from(name)) + len(
                    loaded.interface.get_relations_to(name)
                )
                scored.append((deg, name, ent.get("type", "")))
            scored.sort(reverse=True)

        top = scored[:cap]
        names = {n for _, n, _ in top}

        node_list: List[Dict[str, Any]] = [
            {"id": n, "type": t, "kind": "entity", "degree": d} for d, n, t in top
        ]

        edge_list: List[Dict[str, Any]] = []
        seen = set()
        for _, n, _ in top:
            rels = (
                store.relations_from(n)
                if store is not None
                else (loaded.interface.get_relations_from(n))
            )
            for r in rels:
                t = r.get("tail")
                if t in names:
                    sig = (n, r.get("relation"), t)
                    if sig in seen:
                        continue
                    seen.add(sig)
                    edge_list.append(
                        {
                            # 起点用 n 而非 r["head"]：正是按 n 取的出边，而关系记录里的
                            # head 与实体名可能大小写/空白不一致，前端会因找不到端点丢掉这条边。
                            "source": n,
                            "target": t,
                            "relation": r.get("relation"),
                            "confidence": r.get("confidence"),
                            "kind": "binary",
                            "directed": True,
                        }
                    )

        # 超边：只保留"至少两个成员落在已选实体里"的，否则画出来只是一个孤立菱形
        candidates = (
            store.hyperedges_with_members(names, 2)
            if store is not None
            else loaded.data.get("hyperedges", [])
        )
        added = 0
        for h in candidates:
            if added >= max_hyper:
                break
            members = [e for e in (h.get("entities") or []) if e]
            # 数据库按 lower/strip 匹配，这里再按原字符串校验一次，与 JSON 路径一致
            if sum(1 for e in members if e in names) < 2:
                continue
            node_list.append(_hyper_node(h, members, added))
            for e in members:
                if e in names:
                    edge_list.append(
                        {
                            "source": _hyper_id(h, added),
                            "target": e,
                            "relation": "成员",
                            "confidence": h.get("confidence"),
                            "kind": "member",
                            "directed": False,
                        }
                    )
            added += 1

        return {"nodes": node_list, "links": edge_list, "focus": ""}


_service: Optional[KGService] = None
_service_lock = threading.Lock()


def get_kg_service() -> KGService:
    global _service
    with _service_lock:
        if _service is None:
            _service = KGService()
        return _service


__all__ = ["KGService", "LoadedKG", "get_kg_service", "KG_DIR", "ROOT_DIR"]
