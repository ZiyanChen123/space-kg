"""
assertion.py — 断言（assertion）的统一表示

本模块为「可被外部知识库独立核验的最小命题」定义统一结构，供三处复用：

1. 假说推理：知识超图执行条数统计（内部断言）与外部核验（外部断言）；
2. 基线方法：联网检索与向量检索按要求输出**结构化断言**，与图谱方法对齐输出格式；
3. 事后验证脚本：``scripts/kg/verify_grounding.py`` 对外部核验智能体的复用。

断言只有两类：

- ``binary``    —— 一条二元关系 ``(head) --[relation]--> (tail)``
- ``hyperedge`` —— 一条 n 元超边 ``(e1, e2, ..., en) -> description``

**超边永远整体作为一条断言核验，不拆成实体对。** 拆分会把
「多个实体共同参与同一过程」这一高阶语义降级为若干独立二元事实，
既改变被评价对象，也会让外部证据检索失去意义。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .protocol import MIN_HYPEREDGE_MEMBERS

KIND_BINARY = "binary"
KIND_HYPEREDGE = "hyperedge"
VALID_KINDS = (KIND_BINARY, KIND_HYPEREDGE)


@dataclass
class Assertion:
    """一条待核验的断言。

    二元断言用 ``head`` / ``relation`` / ``tail``；
    超边断言用 ``entities`` / ``description``。
    """

    kind: str = KIND_BINARY
    head: str = ""
    relation: str = ""
    tail: str = ""
    entities: List[str] = field(default_factory=list)
    description: str = ""
    aid: str = ""
    confidence: float = 0.0

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.kind = (self.kind or KIND_BINARY).strip().lower()
        if self.kind not in VALID_KINDS:
            self.kind = KIND_BINARY
        self.head = (self.head or "").strip()
        self.relation = (self.relation or "").strip()
        self.tail = (self.tail or "").strip()
        self.entities = [str(e).strip() for e in (self.entities or []) if str(e).strip()]
        self.description = (self.description or "").strip()

    # ------------------------------------------------------------------
    @property
    def is_valid(self) -> bool:
        if self.kind == KIND_BINARY:
            return bool(self.head and self.tail)
        return len(self.entities) >= MIN_HYPEREDGE_MEMBERS

    @property
    def signature(self) -> str:
        """稳定签名，用作缓存键与去重键。"""
        if self.kind == KIND_BINARY:
            raw = f"binary||{self.head.lower()}|{self.relation.lower()}|{self.tail.lower()}"
        else:
            ents = "|".join(sorted(e.lower() for e in self.entities))
            raw = f"hyperedge||{ents}||{self.description.lower()}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def to_text(self) -> str:
        if self.kind == KIND_BINARY:
            return f"({self.head}) --[{self.relation}]--> ({self.tail})"
        return f"({', '.join(self.entities)}) → {self.description}"

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"kind": self.kind, "statement": self.to_text()}
        if self.aid:
            d["aid"] = self.aid
        if self.kind == KIND_BINARY:
            d.update({"head": self.head, "relation": self.relation, "tail": self.tail})
        else:
            d.update({"entities": list(self.entities), "description": self.description})
        return d

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Assertion":
        """从 LLM / KG / 假说字典的多种写法中解析出一条断言。

        兼容写法：
        - ``{"kind": "binary", "head":..., "relation":..., "tail":...}``
        - ``{"head":..., "relation":..., "tail":...}``（无 kind 时按二元处理）
        - ``{"kind": "hyperedge", "entities": [...], "description": ...}``
        - ``{"entities": [a, b, c], "description": ...}``
        - ``{"relations": [head, relation, tail]}`` / ``{"triple": [h, r, t]}``
        """
        if not isinstance(data, dict):
            return cls()

        kind = str(data.get("kind") or data.get("type") or "").strip().lower()
        ents_raw = data.get("entities") or data.get("members") or []
        if isinstance(ents_raw, str):
            ents_raw = [p.strip() for p in ents_raw.replace(";", ",").split(",") if p.strip()]
        ents = [str(e) for e in ents_raw if str(e).strip()]

        triple = data.get("relations") or data.get("triple")
        if isinstance(triple, (list, tuple)) and len(triple) >= 3:
            return cls(
                kind=KIND_BINARY,
                head=str(triple[0]),
                relation=str(triple[1]),
                tail=str(triple[2]),
            )

        if kind == KIND_HYPEREDGE or (not data.get("head") and ents):
            return cls(
                kind=KIND_HYPEREDGE,
                entities=ents,
                description=str(data.get("description") or data.get("relation") or ""),
                aid=str(data.get("aid") or data.get("hid") or ""),
                confidence=float(data.get("confidence") or 0.0),
            )

        return cls(
            kind=KIND_BINARY,
            head=str(data.get("head") or ""),
            relation=str(data.get("relation") or ""),
            tail=str(data.get("tail") or ""),
            aid=str(data.get("aid") or data.get("hid") or ""),
            confidence=float(data.get("confidence") or 0.0),
        )


# ======================================================================
# 构造辅助
# ======================================================================


def assertions_from_hypothesis(hypothesis: Dict[str, Any]) -> List[Assertion]:
    """从 ``Hypothesis.to_dict()`` 结构提取全部断言（二元 + 超边，超边不拆）。"""
    out: List[Assertion] = []
    for i, b in enumerate(hypothesis.get("binary_relations") or []):
        a = Assertion(
            kind=KIND_BINARY,
            head=b.get("head", ""),
            relation=b.get("relation", ""),
            tail=b.get("tail", ""),
            aid=f"b{i}",
            confidence=float(b.get("confidence") or 0.0),
        )
        if a.is_valid:
            out.append(a)
    for i, h in enumerate(hypothesis.get("hyperedges") or []):
        a = Assertion(
            kind=KIND_HYPEREDGE,
            entities=list(h.get("entities") or []),
            description=h.get("description", ""),
            aid=f"h{i}",
            confidence=float(h.get("confidence") or 0.0),
        )
        if a.is_valid:
            out.append(a)
    return out


def parse_assertions(payload: Any) -> List[Assertion]:
    """解析 LLM 输出的结构化断言（容忍多种字段命名）。"""
    if payload is None:
        return []
    if isinstance(payload, dict):
        items = (
            payload.get("assertions")
            or payload.get("structured_assertions")
            or payload.get("claims")
            or payload.get("relations")
            or []
        )
        if isinstance(items, dict):
            items = [items]
    elif isinstance(payload, (list, tuple)):
        items = list(payload)
    else:
        return []

    out: List[Assertion] = []
    seen = set()
    for item in items:
        a = Assertion.from_dict(item) if isinstance(item, dict) else _from_short(item)
        if a is None or not a.is_valid:
            continue
        if a.signature in seen:
            continue
        seen.add(a.signature)
        out.append(a)
    return out


def _from_short(item: Any) -> Optional[Assertion]:
    """解析 ``["head", "relation", "tail"]`` 形式的简写。"""
    if isinstance(item, (list, tuple)) and len(item) >= 3:
        return Assertion(
            kind=KIND_BINARY, head=str(item[0]), relation=str(item[1]), tail=str(item[2])
        )
    return None


def dedupe(assertions: Iterable[Assertion]) -> List[Assertion]:
    seen = set()
    out: List[Assertion] = []
    for a in assertions:
        if a.signature in seen:
            continue
        seen.add(a.signature)
        out.append(a)
    return out


def normalize_sequence(assertions: Optional[Sequence[Any]]) -> List[Assertion]:
    """把任意混合输入（Assertion / dict / 简写列表）归一为断言列表。"""
    if not assertions:
        return []
    out: List[Assertion] = []
    for item in assertions:
        if isinstance(item, Assertion):
            out.append(item)
        elif isinstance(item, dict):
            out.append(Assertion.from_dict(item))
        else:
            a = _from_short(item)
            if a is not None:
                out.append(a)
    return dedupe([a for a in out if a.is_valid])


__all__ = [
    "Assertion",
    "KIND_BINARY",
    "KIND_HYPEREDGE",
    "VALID_KINDS",
    "assertions_from_hypothesis",
    "parse_assertions",
    "dedupe",
    "normalize_sequence",
]
