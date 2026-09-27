"""
internal_tools.py — 内部核验智能体的工具集（本研究知识超图 + 原文分块）

与 ``agent/validation/external_tools.py`` 一一对应：外部的工具查的是外部知识库，
这里的工具查的是**本研究构建的知识超图与它背后的原始文献分块**。两侧工具命名
刻意保持相似（``find_relation`` ↔ ``check_relation``、``find_hyperedge`` ↔
``check_hyperedge``），使内部核验智能体可以复用外部核验智能体的判定口径。

为什么需要它
------------
旧的内部支持率只看「能不能匹配上」：``_find_relation`` 返回非空就算支持；
超边更模糊 —— ``search_hyperedges`` 以 Jaccard ≥ 0.2 **或** 向量相似度 ≥ 0.3
召回 top-3，只要召回非空就整条算支持。于是一条只共享 1/4 个实体的 KG 超边
也能让断言"获得支持"。本工具把**相似度明细**（实体交集、Jaccard、向量分）
如实交给智能体，由它判断这是真支持、部分支持还是只沾了边。

工具本身**不做判定**，只返回证据。
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.tools import StructuredTool

from ..validation.tool_protocol import clip_text, jaccard, never_raises
from .chunk_store import ChunkStore, item_source_pairs
from .kg_interface import KGInterface

logger = logging.getLogger(__name__)

MAX_TEXT = 1800


#: 证据文本截断与实体集合重合度都只有一份实现（见 tool_protocol），
#: 这里只绑定内部侧的默认长度，并保留 ``_jaccard`` 旧名以免打断既有导入。
_clip = partial(clip_text, limit=MAX_TEXT)
_jaccard = jaccard


def _source_note(item: Dict[str, Any]) -> str:
    pairs = item_source_pairs(item)
    if not pairs:
        return ""
    parts = ["Source: " + ", ".join(
        f"{str(f).split('/')[-1]}#{','.join(str(i) for i in ids[:4])}" for f, ids in pairs[:3]
    )]
    total = sum(len(ids) for _, ids in pairs)
    parts.append(f"{len(pairs)} files / {total} chunks")
    return " | ".join(parts)


class InternalEvidenceTools:
    """Wrap the knowledge hypergraph and source chunks as ReAct tools.

    Like the external tool set it follows the "never raises" contract: any tool
    failure returns a readable error string so the ReAct loop can continue.
    Every tool is wrapped by ``tool_protocol.never_raises``.
    Tool names and hyperedge member counts differ deliberately on the two sides,
    see ``agent/validation/tool_protocol.py``.
    """

    def __init__(
        self,
        kg: KGInterface,
        chunk_store: Optional[ChunkStore] = None,
        observation_entities: Optional[Sequence[str]] = None,
        doc_scope: Optional[Sequence[str]] = None,
    ):
        self.kg = kg
        self.chunks = chunk_store or ChunkStore()
        self.observation_entities = [e for e in (observation_entities or []) if e]
        self._doc_scope: List[str] = [f for f in (doc_scope or []) if f]

    # ------------------------------------------------------------------
    def _scope_files(self) -> List[str]:
        """Documents involved in the current verification context (used for source search)."""
        return list(self._doc_scope)

    def add_doc_scope(self, files: Sequence[str]) -> None:
        for f in files or []:
            if f and f not in self._doc_scope:
                self._doc_scope.append(f)

    # ------------------------------------------------------------------
    # 工具 1：二元关系（对应外部 check_relation）
    # ------------------------------------------------------------------
    @never_raises
    def find_relation(self, head: str, relation: str, tail: str) -> str:
        """Find a binary relation and its source evidence in the knowledge hypergraph.

        Args:
            head: head entity name
            relation: relation description
            tail: tail entity name
        """
        head = (head or "").strip()
        tail = (tail or "").strip()
        if not head or not tail:
            return "Error: both head and tail are required."

        resolved_head = self.kg.resolve_name(head) if hasattr(self.kg, "resolve_name") else head
        resolved_tail = self.kg.resolve_name(tail) if hasattr(self.kg, "resolve_name") else tail

        forward = self.kg.get_relations_between(resolved_head, resolved_tail)
        backward = self.kg.get_relations_between(resolved_tail, resolved_head)

        if not forward and not backward:
            return (
                f"No binary relation between \"{resolved_head}\" and \"{resolved_tail}\" in the knowledge hypergraph. "
                "(Note: a failed entity name resolution also gives this result, so use get_entity first to confirm the entity exists.)"
            )

        lines: List[str] = []
        if forward:
            lines.append(f"[forward] {resolved_head} → {resolved_tail}: {len(forward)} hits")
            for r in forward[:6]:
                lines.append(self._format_binary(r, exact_relation=relation))
        if backward:
            lines.append(f"[reverse] {resolved_tail} → {resolved_head}: {len(backward)} hits")
            for r in backward[:6]:
                lines.append(self._format_binary(r, exact_relation=relation, reversed_dir=True))
        lines.append(
            "\nJudgement hint: support requires that the relation semantics match the claim "
            "and that the evidence sentence really states this relation; "
            "identical head and tail entities with unrelated relation semantics count as not supported."
        )
        return _clip("\n".join(lines))

    def _format_binary(self, r: Dict[str, Any], exact_relation: str = "",
                       reversed_dir: bool = False) -> str:
        rel = r.get("relation", "")
        match = ""
        if exact_relation:
            if rel.strip().lower() == exact_relation.strip().lower():
                match = "(relation terms identical)"
            elif exact_relation.strip().lower() in rel.strip().lower() or \
                    rel.strip().lower() in exact_relation.strip().lower():
                match = "(relation terms partially match)"
            else:
                match = "(relation terms differ)"
        if reversed_dir:
            match += " (direction reversed)"
        conf = r.get("confidence")
        conf_s = f" confidence={float(conf):.2f}" if isinstance(conf, (int, float)) else ""
        ev = (r.get("evidence_sentence") or "").strip()
        out = [f"  - {r.get('head')} --[{rel}]--> {r.get('tail')}{conf_s} {match}"]
        if ev:
            out.append(f"    evidence: {ev[:300]}")
        note = _source_note(r)
        if note:
            out.append(f"    {note}")
        return "\n".join(out)

    # ------------------------------------------------------------------
    # 工具 2：超边（对应外部 check_hyperedge）—— 模糊匹配明细是重点
    # ------------------------------------------------------------------
    @never_raises
    def find_hyperedge(self, entities: str, description: str = "") -> str:
        """Find the hyperedges closest to a claim in the knowledge hypergraph with similarity details.

        Args:
            entities: member entities of the claim, comma separated
            description: high-order relation description of the claim
        """
        names = [
            p.strip() for p in
            (entities or "").replace("；", ",").replace(";", ",").replace("、", ",").split(",")
            if p.strip()
        ]
        if len(names) < 2:
            return "Error: at least 2 member entities are required."

        resolved = [self.kg.resolve_name(n) if hasattr(self.kg, "resolve_name") else n for n in names]

        exact = self.kg.get_hyperedges_with_entities(resolved)
        fuzzy: List[Dict[str, Any]] = []
        if hasattr(self.kg, "search_hyperedges"):
            try:
                fuzzy = self.kg.search_hyperedges(
                    query_entities=resolved,
                    query_description=description or "",
                    top_k=5,
                    entity_jaccard_threshold=0.0,
                    vector_threshold=0.0,
                )
            except Exception as exc:
                logger.debug("[InternalTools] 超边模糊检索失败: %s", exc)

        # 去重合并
        pool: List[Dict[str, Any]] = []
        seen = set()
        for h in list(exact) + list(fuzzy):
            key = (tuple(sorted(str(e).lower() for e in h.get("entities", []))),
                   (h.get("description") or "").strip().lower())
            if key in seen:
                continue
            seen.add(key)
            pool.append(h)

        if not pool:
            return (
                f"No hyperedge related to ({', '.join(resolved)}) in the knowledge hypergraph. "
                "The claimed high-order process has no matching record in this KG."
            )

        lines = [f"Claim hyperedge: ({', '.join(resolved)}) → {(description or '(no description)')[:100]}"]
        lines.append(f"{len(pool)} candidate hyperedges (sorted by entity overlap), judge each one for real equivalence:")
        scored = []
        for h in pool:
            h_ents = list(h.get("entities") or [])
            jac = _jaccard(resolved, h_ents)
            inter = sorted({str(e).lower() for e in resolved} & {str(e).lower() for e in h_ents})
            missing = sorted({str(e).lower() for e in resolved} - {str(e).lower() for e in h_ents})
            extra = sorted({str(e).lower() for e in h_ents} - {str(e).lower() for e in resolved})
            scored.append((jac, inter, missing, extra, h))
        scored.sort(key=lambda x: x[0], reverse=True)

        for jac, inter, missing, extra, h in scored[:5]:
            desc = (h.get("description") or "")[:200]
            conf = h.get("confidence")
            lines.append(
                f"  - entity set Jaccard={jac:.2f}"
                f"{' (identical)' if jac >= 0.999 else ''}"
            )
            lines.append(f"    candidate: ({', '.join(h.get('entities') or [])}) → {desc}")
            if isinstance(conf, (int, float)):
                lines.append(f"    candidate confidence: {float(conf):.2f}")
            lines.append(f"    shared entities: {inter or 'none'}")
            if missing:
                lines.append(f"    in the claim but not in the candidate: {missing}")
            if extra:
                lines.append(f"    in the candidate but not in the claim: {extra}")
            ev = (h.get("evidence_sentence") or "").strip()
            if ev:
                lines.append(f"    evidence: {ev[:300]}")
            note = _source_note(h)
            if note:
                lines.append(f"    {note}")

        lines.append(
            "\nJudgement hint (a hyperedge must be judged as a whole, never split into entity pairs):\n"
            "  - Jaccard ≈ 1 and equivalent description semantics → really supported by the KG;\n"
            "  - only part of the member entities matched, or clearly different description semantics → a different process, not supported;\n"
            "  - call get_source_chunk / search_corpus to re-read the source text and confirm whether the descriptions are equivalent."
        )
        return _clip("\n".join(lines))

    # ------------------------------------------------------------------
    # 工具 3：实体
    # ------------------------------------------------------------------
    @never_raises
    def get_entity(self, name: str) -> str:
        """Check whether an entity exists in the knowledge hypergraph and return its type, description and quality scores."""
        name = (name or "").strip()
        if not name:
            return "Error: entity name is empty."
        ent = self.kg.get_entity(name)
        if not ent:
            hits = self.kg.search_entity(name, fuzzy=True, top_k=5) if hasattr(self.kg, "search_entity") else []
            if not hits:
                return f"Entity \"{name}\" does not exist in the knowledge hypergraph (fuzzy search returned nothing)."
            lines = [f"No exact match for \"{name}\"; fuzzy search found {len(hits)} candidates:"]
            for h in hits[:5]:
                lines.append(f"  - {h.get('name')} ({h.get('type')}) confidence={h.get('confidence')}")
            return "\n".join(lines)

        q = ent.get("quality") or {}
        lines = [
            f"Entity \"{ent.get('name')}\"",
            f"  type: {ent.get('type')}",
            f"  description: {(ent.get('description') or '')[:300]}",
            f"  quality: confidence={q.get('confidence')} clarity={q.get('clarity')} relevance={q.get('relevance')}",
            f"  normalized id: {ent.get('normalized_id') or 'N/A'}",
        ]
        ev = (ent.get("evidence_sentence") or "").strip()
        if ev:
            lines.append(f"  evidence: {ev[:300]}")
        note = _source_note(ent)
        if note:
            lines.append(f"  {note}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 工具 4：邻域
    # ------------------------------------------------------------------
    @never_raises
    def get_neighborhood(self, entity: str, depth: int = 1) -> str:
        """Show the one-hop neighborhood of an entity in the knowledge hypergraph (out relations, in relations, hyperedges)."""
        name = (entity or "").strip()
        if not name:
            return "Error: entity name is empty."
        try:
            depth = max(1, min(int(depth or 1), 2))
        except (TypeError, ValueError):
            depth = 1
        nb = self.kg.get_neighborhood(name, depth=depth)
        if not nb:
            return f"No neighborhood found for entity \"{name}\"."
        ent = nb.get("entity") or {}
        lines = [f"Entity \"{ent.get('name', name)}\" ({ent.get('type', '?')}) {depth}-hop neighborhood:"]
        outs = nb.get("out_relations", [])[:12]
        ins = nb.get("in_relations", [])[:12]
        hypers = nb.get("hyperedges", [])[:6]
        if outs:
            lines.append("  out relations:")
            for r in outs:
                lines.append(f"    --[{r.get('relation')}]--> {r.get('tail')}"
                             f" (confidence {r.get('confidence')})")
        if ins:
            lines.append("  in relations:")
            for r in ins:
                lines.append(f"    {r.get('head')} --[{r.get('relation')}]-->"
                             f" (confidence {r.get('confidence')})")
        if hypers:
            lines.append("  related hyperedges:")
            for h in hypers:
                lines.append(f"    ({', '.join(h.get('entities') or [])}) → "
                             f"{(h.get('description') or '')[:120]}")
        if not (outs or ins or hypers):
            lines.append("  (this entity has no edges in the graph)")
        return _clip("\n".join(lines))

    # ------------------------------------------------------------------
    # 工具 5：原文分块回溯
    # ------------------------------------------------------------------
    @never_raises
    def get_source_chunk(self, source_file: str, chunk_index: int) -> str:
        """Retrieve the original text chunk a knowledge unit came from.

        Args:
            source_file: source file (from the source note of find_relation / find_hyperedge / get_entity)
            chunk_index: chunk index (integer)
        """
        try:
            idx = int(chunk_index)
        except (TypeError, ValueError):
            return "Error: chunk_index must be an integer."
        res = self.chunks.get_chunks(source_file, [idx])
        if not res.found:
            return (
                f"Could not retrieve chunk {idx} of {source_file}. "
                f"{'; '.join(res.notes) or 'index not in the chunk cache'}"
            )
        out = []
        for c in res.found:
            out.append(f"[{c.source_file} #{c.chunk_index} / {c.origin}]")
            out.append(c.text)
        return _clip("\n".join(out))

    @never_raises
    def search_corpus(self, query: str, top_k: int = 4) -> str:
        """Search the source text of the documents involved in this hypothesis to recover the full context of a claim.

        Use it to check what the source text actually says when the single chunk
        linked during extraction is not enough to judge.

        Args:
            query: query terms (natural language or entity name)
            top_k: number of results
        """
        query = (query or "").strip()
        if not query:
            return "Error: query is empty."
        files = self._scope_files()
        if not files:
            return ("No document scope available in the current verification context. "
                    "Call find_relation / find_hyperedge / get_entity first; "
                    "they add the relevant documents to the search scope.")
        try:
            top_k = max(1, min(int(top_k or 4), 8))
        except (TypeError, ValueError):
            top_k = 4
        hits = self.chunks.search(query, files, top_k=top_k)
        if not hits:
            return f"No content related to \"{query}\" found in the source text of {len(files)} related documents."
        lines = [f"Found {len(hits)} relevant items in the source text:"]
        for i, c in enumerate(hits, 1):
            lines.append(f"[{i}] {c.source_file} #{c.chunk_index}")
            lines.append(c.text[:700])
        return _clip("\n".join(lines))

    @never_raises
    def context_window(self, source_file: str, chunk_index: int, window: int = 1) -> str:
        """Show the neighbouring chunks before and after a chunk to complete the context."""
        try:
            idx = int(chunk_index)
            window = max(0, min(int(window or 1), 3))
        except (TypeError, ValueError):
            return "Error: arguments must be integers."
        res = self.chunks.get_chunks(source_file, [idx])
        if not res.found:
            return f"Could not retrieve chunk {idx} of {source_file}."
        ctx = self.chunks.context_window(res.found[0], window=window)
        lines = [f"Context of chunk {idx} in {source_file}, ±{window} (total {len(ctx)} chunks):"]
        for c in ctx:
            mark = " <- current" if c.chunk_index == idx else ""
            lines.append(f"--- #{c.chunk_index}{mark} ---")
            lines.append(c.text[:600])
        return _clip("\n".join(lines))

    # ------------------------------------------------------------------
    def build(self) -> List[Any]:
        """Build the internal tool table (satisfies ``tool_protocol.ToolProvider``'s ``build(**kwargs)``)."""
        return [
            StructuredTool.from_function(
                func=self.find_relation, name="find_relation",
                description=(
                    "Find a binary relation in the knowledge hypergraph built by this study and return the matched KG relations, "
                    "whether the relation terms match, how the direction is interpreted, the evidence sentence and the source chunks. "
                    "Input: head entity, relation, tail entity."
                ),
            ),
            StructuredTool.from_function(
                func=self.find_hyperedge, name="find_hyperedge",
                description=(
                    "Find the hyperedges closest to a claim in the knowledge hypergraph and return the entity overlap Jaccard, "
                    "the shared, missing and extra entities, the description, the evidence sentence and the source. "
                    "Use it to judge whether an n-ary high-order claim is really supported by the KG "
                    "(judged as a whole, not split into entity pairs). Input: member entities (comma separated) and description."
                ),
            ),
            StructuredTool.from_function(
                func=self.get_entity, name="get_entity",
                description=(
                    "Check whether an entity exists in the knowledge hypergraph and return its type, description, quality scores, "
                    "normalized id and evidence sentence. Input: entity name."
                ),
            ),
            StructuredTool.from_function(
                func=self.get_neighborhood, name="get_neighborhood",
                description=(
                    "Show the one-hop (or two-hop) neighborhood of an entity: out relations, in relations, related hyperedges. "
                    "Use it to confirm whether the paths involved in a claim exist in the graph. Input: entity name and optional depth."
                ),
            ),
            StructuredTool.from_function(
                func=self.get_source_chunk, name="get_source_chunk",
                description=(
                    "Retrieve the original text chunk a knowledge unit came from (not a summary, not the evidence sentence). "
                    "Input: source file name and chunk index. Use it to check whether the evidence sentence is faithful to the source text."
                ),
            ),
            StructuredTool.from_function(
                func=self.search_corpus, name="search_corpus",
                description=(
                    "Search keywords in the source text of the documents involved in this hypothesis and recover the full context of a claim. "
                    "Input: query terms. Use it when the single linked chunk is not enough to judge."
                ),
            ),
            StructuredTool.from_function(
                func=self.context_window, name="context_window",
                description=(
                    "Show the neighbouring chunks before and after a chunk to complete the context. "
                    "Input: source file, chunk index and optional window size."
                ),
            ),
        ]


__all__ = ["InternalEvidenceTools", "_jaccard"]
