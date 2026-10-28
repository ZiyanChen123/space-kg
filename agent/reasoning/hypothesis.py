"""
hypothesis.py — 解释（断言集合）的数据结构。

一份解释就是**一组断言** + 结论 + 证据缺口 + 实验设计：

* 二元断言 ``binary_relations``：``(主语) --[关系]--> (宾语)``；
* n 元断言 ``hyperedges``：≥3 个实体共同构成的关联（超边整体算一条断言）。

断言不区分"锚点"和"机制链条"——那是同一件东西被写了两遍。断言从图谱里查到的还是
从文献里查到的，由**评估智能体读检索轨迹**判定（``trajectory_audit``），不由生成器
自己申报；生成器自称的标签不算证据。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set
from datetime import datetime


@dataclass
class BinaryHypothesis:
    """单条二元关系假说"""

    head: str
    relation: str
    tail: str
    confidence: float = 0.0
    evidence: str = ""

    def to_dict(self) -> Dict:
        return {
            "head": self.head,
            "relation": self.relation,
            "tail": self.tail,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }

    def to_triple(self) -> str:
        return f"({self.head}) --[{self.relation}]--> ({self.tail})"


@dataclass
class HyperedgeHypothesis:
    """单条超边假说"""

    entities: List[str]
    description: str
    confidence: float = 0.0
    evidence: str = ""

    def to_dict(self) -> Dict:
        return {
            "entities": self.entities,
            "description": self.description,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }

    def to_string(self) -> str:
        return f"({', '.join(self.entities)}) → {self.description}"


@dataclass
class ExperimentDesign:
    """ "怎么做实验证明"的结构化答案。

    原来的提示词只让模型输出三元组和超边，**没有任何地方放实验设计** ——
    于是用户问"怎么做实验证明"，系统一个字都答不出来。
    """

    model_system: str = ""
    intervention: str = ""
    readout: str = ""
    control: str = ""
    expected_outcome: str = ""
    falsifiable_if: str = ""

    def to_dict(self) -> Dict:
        return {
            "model_system": self.model_system,
            "intervention": self.intervention,
            "readout": self.readout,
            "control": self.control,
            "expected_outcome": self.expected_outcome,
            "falsifiable_if": self.falsifiable_if,
        }

    def is_empty(self) -> bool:
        return not any(self.to_dict().values())


@dataclass
class Hypothesis:
    """一份完整的解释：断言集合 + 结论 + 证据缺口 + 实验设计。"""

    query: str  # 原始用户问题
    observations: List[str]  # 观察到的实体列表
    binary_relations: List[BinaryHypothesis] = field(default_factory=list)
    hyperedges: List[HyperedgeHypothesis] = field(default_factory=list)
    #: 直接回答问题的结论句（不答问题的解释没有意义）
    conclusion: str = ""
    #: 检索轨迹里补不上的缺口 —— 既是诚实性，也是可挖掘的新方向
    evidence_gaps: List[str] = field(default_factory=list)
    #: "怎么做实验证明"
    experiment_design: ExperimentDesign = field(default_factory=ExperimentDesign)
    confidence: float = 0.0
    reasoning: str = ""
    feedback_history: List[Dict] = field(default_factory=list)
    iteration: int = 0
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def all_entities(self) -> Set[str]:
        """假说涉及的所有实体"""
        entities = set(self.observations)
        for b in self.binary_relations:
            entities.add(b.head)
            entities.add(b.tail)
        for h in self.hyperedges:
            entities.update(h.entities)
        return entities

    @property
    def n_assertions(self) -> int:
        """断言条数：二元关系 + 超边（超边整体算一条）。"""
        return len(self.binary_relations) + len(self.hyperedges)

    @property
    def is_complete(self) -> bool:
        """至少有一条断言才算产出。"""
        return bool(self.binary_relations or self.hyperedges)

    def to_dict(self) -> Dict:
        return {
            "query": self.query,
            "observations": self.observations,
            "conclusion": self.conclusion,
            "binary_relations": [b.to_dict() for b in self.binary_relations],
            "hyperedges": [h.to_dict() for h in self.hyperedges],
            "evidence_gaps": self.evidence_gaps,
            "experiment_design": self.experiment_design.to_dict(),
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "feedback_history": self.feedback_history,
            "iteration": self.iteration,
            "generated_at": self.generated_at,
        }

    def to_nl(self) -> str:
        """自然语言描述（RCA 诊断、总结都吃这个）。"""
        parts = [f"问题: {self.query}"]
        parts.append(f"\n观察实体: {', '.join(self.observations)}")

        if self.conclusion:
            parts.append(f"\n结论: {self.conclusion}")

        if self.binary_relations:
            parts.append("\n二元断言:")
            for b in self.binary_relations:
                parts.append(f"  - {b.to_triple()} (置信度: {b.confidence:.2f})")

        if self.hyperedges:
            parts.append("\nn 元断言:")
            for h in self.hyperedges:
                parts.append(f"  - {h.to_string()} (置信度: {h.confidence:.2f})")

        if self.evidence_gaps:
            parts.append("\n证据缺口:")
            for g in self.evidence_gaps:
                parts.append(f"  - {g}")

        if not self.experiment_design.is_empty():
            d = self.experiment_design
            parts.append("\n实验设计:")
            for label, val in (
                ("模型系统", d.model_system),
                ("干预", d.intervention),
                ("读出", d.readout),
                ("对照", d.control),
                ("预期结果", d.expected_outcome),
                ("证伪条件", d.falsifiable_if),
            ):
                if val:
                    parts.append(f"  - {label}: {val}")

        if self.reasoning:
            parts.append(f"\n推理过程: {self.reasoning}")

        return "\n".join(parts)
