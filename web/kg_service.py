"""web/kg_service.py — 知识图谱加载与缓存服务。"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
KG_DIR = ROOT_DIR / "data" / "final"


def _hyper_id(h: Dict[str, Any], seq: int) -> str:
    """超边在图里的节点 id。

    统一加 ``hyper::`` 前缀：实体名和超边 id 本来是两套命名空间，不加前缀一旦
    撞名（或旧数据里超边没有 id）就会把两个东西混成一个节点。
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


@dataclass
class LoadedKG:
    name: str
    path: Path
    data: Dict[str, Any]
    interface: Any
    loaded_at: float = field(default_factory=time.time)
    mtime_at_load: float = 0.0
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_entities(self) -> int:
        return len(self.data.get("knowledge_nodes", []))

    @property
    def n_binary(self) -> int:
        return len(self.data.get("binary_relations", []))

    @property
    def n_hyperedges(self) -> int:
        return len(self.data.get("hyperedges", []))


class KGService:
    def __init__(self, kg_dir: Optional[Path] = None):
        self.kg_dir = Path(kg_dir) if kg_dir else KG_DIR
        self._cache: Dict[str, LoadedKG] = {}
        self._chunk_stores: Dict[str, Any] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 原文分块回溯
    # ------------------------------------------------------------------
    def _chunk_store(self, loaded: LoadedKG):
        """按 (KG, cache_suffix) 复用 ChunkStore；分块缓存按文档懒加载。"""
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

    def resolve_chunks(self, loaded: LoadedKG, item: Dict[str, Any],
                       limit: int = 6) -> Dict[str, Any]:
        """把一条知识单元回溯到原文分块（供前端「查看原始分块」）。"""
        from agent.data_types import get_source_entries

        payload: Dict[str, Any] = {
            "source_files": get_source_entries(item),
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
        payload["chunks"] = [
            {
                "source_file": c.source_file,
                "chunk_index": c.chunk_index,
                "origin": c.origin,
                "char_count": c.char_count or len(c.text),
                # 返回完整分块。分块本身已经受 chunk_size 限制（默认 3000 字符），
                # 再截一次只会让前端看到半句话，没有意义。
                "text": c.text,
            }
            for c in res.found[:limit]
        ]
        return payload

    def list_available(self, include_per_document: bool = False) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not self.kg_dir.exists():
            return out
        for path in sorted(self.kg_dir.glob("*.json")):
            name = path.stem
            if name.endswith("_error"):
                continue
            is_global = name.startswith("kg_global")
            if not is_global and not include_per_document:
                continue
            try:
                size_mb = round(path.stat().st_size / 1024 / 1024, 2)
            except OSError:
                size_mb = 0.0
            out.append({
                "name": name,
                "file": path.name,
                "size_mb": size_mb,
                "loaded": name in self._cache,
                "is_global": is_global,
            })
        priority = {"kg_global_Q8": 0, "kg_global_P1": 1, "kg_global": 2}
        out.sort(key=lambda x: (0 if x["is_global"] else 1,
                                priority.get(x["name"], 50), x["name"]))
        return out

    def default_name(self) -> Optional[str]:
        avail = self.list_available()
        return avail[0]["name"] if avail else None

    def _resolve_path(self, name: str) -> Path:
        name = (name or "").strip()
        if not name:
            name = self.default_name() or ""
        if not name:
            raise FileNotFoundError("data/final/ 下没有任何知识图谱 JSON 文件")
        candidate = Path(name)
        if candidate.is_absolute() and candidate.exists():
            return candidate
        path = self.kg_dir / (name if name.endswith(".json") else f"{name}.json")
        if not path.exists():
            alt = ROOT_DIR / name
            if alt.exists():
                return alt
            raise FileNotFoundError(f"知识图谱不存在: {path}")
        return path

    def _needs_reload(self, cached: LoadedKG, path: Path) -> bool:
        """判断磁盘文件是否比缓存新。"""
        try:
            disk_mtime = path.stat().st_mtime
        except OSError:
            return False
        return disk_mtime > cached.mtime_at_load + 0.001

    def load(self, name: str = "", force: bool = False) -> LoadedKG:
        """加载或从缓存返回。

        每次调用都会 stat 一次磁盘文件，如果 mtime 比缓存里的记录新，
        自动重新加载。这样后台 pipeline 更新同名文件后，
        Web 端无需重启就能读到最新版本。

        Args:
            force: 忽略 mtime 检查，强制从磁盘重新读取。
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
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            try:
                mtime = path.stat().st_mtime
            except OSError:
                mtime = time.time()

            from agent.reasoning.kg_interface import KGInterface

            interface = KGInterface(data, llm_factory=None)
            loaded = LoadedKG(
                name=key, path=path, data=data, interface=interface,
                loaded_at=time.time(),
                mtime_at_load=mtime,
                stats=self._compute_stats(data),
            )
            logger.info(
                "[KGService] %s 加载完成：实体 %d，二元关系 %d，超边 %d（%.1fs）",
                key, loaded.n_entities, loaded.n_binary, loaded.n_hyperedges,
                time.time() - t0,
            )
            self._cache[key] = loaded
            return loaded

    @staticmethod
    def _compute_stats(data: Dict[str, Any]) -> Dict[str, Any]:
        from collections import Counter

        entities = data.get("knowledge_nodes", [])
        binary = data.get("binary_relations", [])
        hyper = data.get("hyperedges", [])

        def quality_avg(items: List[Dict[str, Any]], key: str) -> float:
            vals = []
            for it in items:
                q = it.get("quality") or {}
                v = q.get(key, it.get(key))
                if isinstance(v, (int, float)):
                    vals.append(float(v))
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        hyper_sizes = [len(h.get("entities") or []) for h in hyper]
        mapped = sum(
            1 for e in entities
            if (e.get("normalized_id") or "N/A") not in ("N/A", "none", "", None)
        )
        return {
            "n_entities": len(entities),
            "n_binary_relations": len(binary),
            "n_hyperedges": len(hyper),
            "entity_types": dict(Counter(e.get("type", "Unknown") for e in entities).most_common()),
            "relation_types": dict(
                Counter(b.get("relation", "Unknown") for b in binary).most_common(30)
            ),
            "avg_hyperedge_size": round(sum(hyper_sizes) / len(hyper_sizes), 3) if hyper_sizes else 0.0,
            "n_mapped_entities": mapped,
            "entity_quality": {
                k: quality_avg(entities, k) for k in ("confidence", "clarity", "relevance")
            },
            "binary_quality": {
                k: quality_avg(binary, k) for k in ("confidence", "clarity", "relevance")
            },
            "hyperedge_quality": {
                k: quality_avg(hyper, k) for k in ("confidence", "clarity", "relevance")
            },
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

        sort_key = (sort or "degree").lower()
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
            "items": briefs[offset: offset + limit],
        }

    @staticmethod
    def _entity_brief(ent: Dict[str, Any], loaded: "LoadedKG") -> Dict[str, Any]:
        from agent.data_types import get_source_entries, source_file_names

        name = ent.get("name", "")
        files = source_file_names(ent)
        return {
            "id": ent.get("id", ""),
            "name": name,
            "type": ent.get("type", ""),
            "description": (ent.get("description") or "")[:400],
            "evidence_sentence": (ent.get("evidence_sentence") or "")[:400],
            "source_files": get_source_entries(ent),
            "source_file": files[0] if files else "",
            "n_source_files": len(files),
            "normalized_id": ent.get("normalized_id", "N/A"),
            "normalized_name": ent.get("normalized_name", ""),
            "quality": ent.get("quality") or {},
            "degree": (
                len(loaded.interface.get_relations_from(name))
                + len(loaded.interface.get_relations_to(name))
                + len(loaded.interface.get_hyperedges_with_entity(name))
            ),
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
            "source_files": get_source_entries(r),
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
            "source_files": get_source_entries(h),
            "source_file": files[0] if files else "",
        }

    def get_entity_detail(self, kg_name: str, name: str, max_items: int = 40,
                          with_chunks: bool = True) -> Dict[str, Any]:
        """实体详情。

        ``with_chunks=False`` 用于只画子图的调用方（避免为每个中心节点读分块缓存）。

        **绝不能拿模糊检索的结果冒充用户点的实体。** 精确匹配失败时若取
        ``search_entity(fuzzy=True, top_k=1)`` 的第一条当命中返回，查一个图谱里
        不存在的名字会静默显示成另一个毫不相干的实体（用户看到的是"点 A 显示 B"），
        且没有任何提示。这里只在**精确命中**时返回实体，miss 时把模糊候选作为
        ``suggestions`` 交给前端做"你是不是想找"。
        """
        loaded = self.load(kg_name)
        ent = loaded.interface.get_entity(name)   # 内部已做 strip + 小写
        if not ent:
            return {
                "found": False,
                "query": name,
                # 仅作为候选提示，前端必须显式说明这是"相似"而非"就是它"
                "suggestions": [
                    c.get("name") for c in
                    loaded.interface.search_entity(name, fuzzy=True, top_k=5)
                    if c.get("name")
                ],
            }

        canonical = ent.get("name", name)
        return {
            "found": True,
            "entity": self._entity_brief(ent, loaded),
            # 实体自身的原文回溯：前端的「原始分块」面板直接用这个结果，
            # 不需要为每条知识单元再发一次请求。
            "chunks": (self.resolve_chunks(loaded, ent, limit=6) if with_chunks
                       else {"found": False, "chunks": [], "notes": ["未请求原文分块"]}),
            "out_relations": [
                self._relation_view(r)
                for r in loaded.interface.get_relations_from(canonical)[:max_items]
            ],
            "in_relations": [
                self._relation_view(r)
                for r in loaded.interface.get_relations_to(canonical)[:max_items]
            ],
            "hyperedges": [
                self._hyperedge_view(h)
                for h in loaded.interface.get_hyperedges_with_entity(canonical)[:max_items]
            ],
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

        只做等值/精确匹配：前端传来的是它刚展示过的字段值，模糊匹配会让
        回溯到错误单元上。
        """
        loaded = self.load(kg_name)
        kind = (kind or "entity").lower()
        data = loaded.data

        if kind == "entity":
            for e in data.get("knowledge_nodes", []):
                if e.get("name") == name or e.get("id") == name:
                    return e
            for e in data.get("knowledge_nodes", []):
                for alias in (e.get("original_names") or []):
                    if alias == name:
                        return e
            return None

        if kind == "binary":
            for b in data.get("binary_relations", []):
                if (b.get("head") == head and b.get("relation") == relation
                        and b.get("tail") == tail):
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
        """子图采样：实体 + 二元关系 + **超边元节点**。

        超边按"元节点"返回：``kind="hyperedge"`` 的节点，以及它与每个成员实体之间
        的**无向**边（``directed=False, kind="member"``）。

        为什么必须这样画：超边表达的是"若干实体**共同**参与同一过程"，只画两两
        二元边会把这个信息丢掉 —— N 个成员会退化成 N² 条边，而且看不出它们是一组。
        前端把超边画成菱形节点、成员用虚线无向边连上去，语义就完整了。
        """
        loaded = self.load(kg_name)
        # 超边元节点数量上限：它们是"解释性"节点，不该淹没实体
        max_hyper = max(6, limit // 4)

        if focus:
            detail = self.get_entity_detail(kg_name, focus, max_items=limit,
                                            with_chunks=False)
            if not detail.get("found"):
                return {"nodes": [], "links": [], "focus": focus}

            node_map: Dict[str, Dict[str, Any]] = {}
            links: List[Dict[str, Any]] = []

            center = detail["entity"]
            node_map[center["name"]] = {
                "id": center["name"], "type": center["type"], "kind": "entity",
                "degree": center["degree"], "center": True,
            }
            for r in detail["out_relations"] + detail["in_relations"]:
                for n in (r["head"], r["tail"]):
                    if n and n not in node_map:
                        ent = loaded.interface.get_entity(n)
                        node_map[n] = {
                            "id": n,
                            "type": (ent or {}).get("type", ""),
                            "kind": "entity",
                            "degree": (len(loaded.interface.get_relations_from(n))
                                       + len(loaded.interface.get_relations_to(n))),
                        }
                links.append({
                    "source": r["head"], "target": r["tail"],
                    "relation": r["relation"], "confidence": r["confidence"],
                    "kind": "binary", "directed": True,
                })

            # 焦点实体参与的超边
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
                        ent = loaded.interface.get_entity(e)
                        node_map[e] = {
                            "id": e, "type": (ent or {}).get("type", ""),
                            "kind": "entity",
                            "degree": (len(loaded.interface.get_relations_from(e))
                                       + len(loaded.interface.get_relations_to(e))),
                        }
                    links.append({
                        "source": _hyper_id(h, added), "target": e,
                        "relation": "成员", "confidence": h.get("confidence"),
                        "kind": "member", "directed": False,
                    })
                added += 1
            return {"nodes": list(node_map.values()), "links": links, "focus": focus}

        scored = []
        for ent in loaded.data.get("knowledge_nodes", []):
            name = ent.get("name", "")
            if not name:
                continue
            deg = (
                len(loaded.interface.get_relations_from(name))
                + len(loaded.interface.get_relations_to(name))
            )
            scored.append((deg, name, ent.get("type", "")))
        scored.sort(reverse=True)

        top = scored[: max(10, min(limit, 400))]
        names = {n for _, n, _ in top}

        node_list: List[Dict[str, Any]] = [
            {"id": n, "type": t, "kind": "entity", "degree": d} for d, n, t in top
        ]

        edge_list: List[Dict[str, Any]] = []
        seen = set()
        for _, n, _ in top:
            for r in loaded.interface.get_relations_from(n):
                t = r.get("tail")
                if t in names:
                    sig = (n, r.get("relation"), t)
                    if sig in seen:
                        continue
                    seen.add(sig)
                    edge_list.append({
                        # 起点用 n 而不是 r["head"]：我们正是按 n 取的出边，
                        # 而关系记录里的 head 有些大小写/空白与实体名不完全一致，
                        # 直接用会让前端按 id 找不到端点、把这条边静默丢掉。
                        "source": n, "target": t,
                        "relation": r.get("relation"), "confidence": r.get("confidence"),
                        "kind": "binary", "directed": True,
                    })

        # 超边：只保留"至少两个成员落在已选实体里"的，否则画出来只是一个孤立菱形
        added = 0
        for h in loaded.data.get("hyperedges", []):
            if added >= max_hyper:
                break
            members = [e for e in (h.get("entities") or []) if e]
            if sum(1 for e in members if e in names) < 2:
                continue
            node_list.append(_hyper_node(h, members, added))
            for e in members:
                if e in names:
                    edge_list.append({
                        "source": _hyper_id(h, added), "target": e,
                        "relation": "成员", "confidence": h.get("confidence"),
                        "kind": "member", "directed": False,
                    })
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