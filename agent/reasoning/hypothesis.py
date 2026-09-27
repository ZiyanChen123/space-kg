"""
hypothesis.py — 假说数据结构

假说有两种形态，缺一不可：

* **锚点**（``binary_relations`` / ``hyperedges``）：能从 KG 直接匹配到的事实。
  它们是"钉子"，把推断固定在真实存在的实体与关系上；也正是断言支持率的统计对象。
* **机制链条**（``mechanism_steps``）：从个体/系统一路下探到**分子层**的多步因果链，
  每步标注证据状态（``[已知]/[文献]/[推断]``）。这才是回答"为什么"的部分 ——
  只有锚点的话，系统就退化成"复述 KG 里已有的关系"，被问到"哪个阶段/怎么证明"时
  一个都答不上（真实事故：问"不同物种 DNA 甲基化在太空飞行哪个阶段变化最大、
  怎么用实验证明"，系统只回了一串三元组，两个问题都没答）。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from datetime import datetime

#: 机制链条的层级，从宏观到分子。回答科学问题时要求**至少下探到 cellular/molecular**。
LAYERS = ("organismal", "systemic", "tissue", "cellular", "molecular")
LAYER_LABELS = {
    "organismal": "个体", "systemic": "系统", "tissue": "组织",
    "cellular": "细胞", "molecular": "分子",
}
#: 允许"往下一层走"的边界，防止模型一步从个体跳到分子（那种链条没有解释力）
MAX_LAYER_JUMP = 2

#: 每一步的证据状态
EVIDENCE_KNOWN = "known"            # KG 锚点里直接存在这条关系
EVIDENCE_LITERATURE = "literature"  # 有公开文献支持，但 KG 里没有
EVIDENCE_INFERRED = "inferred"      # 纯推理，尚无直接证据
EVIDENCE_STATES = (EVIDENCE_KNOWN, EVIDENCE_LITERATURE, EVIDENCE_INFERRED)
EVIDENCE_LABELS = {
    EVIDENCE_KNOWN: "已知", EVIDENCE_LITERATURE: "文献", EVIDENCE_INFERRED: "推断",
}


@dataclass
class BinaryHypothesis:
    """单条二元关系假说"""
    head: str
    relation: str
    tail: str
    confidence: float = 0.0
    evidence: str = ""
    is_observed: bool = False  # 是已知关系还是新推测

    def to_dict(self) -> Dict:
        return {
            "head": self.head,
            "relation": self.relation,
            "tail": self.tail,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "is_observed": self.is_observed,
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
    is_observed: bool = False

    def to_dict(self) -> Dict:
        return {
            "entities": self.entities,
            "description": self.description,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "is_observed": self.is_observed,
        }

    def to_string(self) -> str:
        return f"({', '.join(self.entities)}) → {self.description}"


@dataclass
class MechanismStep:
    """机制链条上的一步：从某一层跨到另一层。

    ``evidence_state`` 是**模型自称**；``grounded`` 是**框架核验后的真相**：

    * ``[已知]`` 必须能在 KG 上查到对应边，查不到就降级为 ``[推断]``（打回重标）；
    * 核验是确定性的、不花 LLM 调用，因为"这条边在不在图谱里"是可查的事实。

    这正是"带框架"相对裸模型的实质差别：裸模型只能*声称*某步已知，框架能*核对*。
    """

    start: str
    relation: str
    end: str
    source_layer: str = "systemic"
    target_layer: str = "cellular"
    evidence_state: str = EVIDENCE_INFERRED
    evidence: str = ""
    #: None=未核验；True=核验通过；False=原标"已知"但 KG 查不到，已降级
    grounded: Optional[bool] = None

    def to_dict(self) -> Dict:
        return {
            "start": self.start, "relation": self.relation, "end": self.end,
            "source_layer": self.source_layer, "target_layer": self.target_layer,
            "evidence_state": self.evidence_state, "evidence": self.evidence,
            "grounded": self.grounded,
        }

    def to_text(self) -> str:
        return (f"{self.source_layer}→{self.target_layer} | "
                f"{self.start} —[{self.relation}]→ {self.end} | "
                f"[{EVIDENCE_LABELS.get(self.evidence_state, self.evidence_state)}]")


@dataclass
class ExperimentDesign:
    """"怎么做实验证明"的结构化答案。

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
            "model_system": self.model_system, "intervention": self.intervention,
            "readout": self.readout, "control": self.control,
            "expected_outcome": self.expected_outcome,
            "falsifiable_if": self.falsifiable_if,
        }

    def is_empty(self) -> bool:
        return not any(self.to_dict().values())


@dataclass
class Hypothesis:
    """
    完整的假说：锚点（可核验的事实）+ 机制链条（可检验的解释）+ 实验设计。
    """
    query: str  # 原始用户问题
    observations: List[str]  # 观察到的实体列表
    binary_relations: List[BinaryHypothesis] = field(default_factory=list)
    hyperedges: List[HyperedgeHypothesis] = field(default_factory=list)
    #: 直接回答问题的结论句（不答问题的假说没有意义）
    conclusion: str = ""
    #: 分层机制链条
    mechanism_steps: List[MechanismStep] = field(default_factory=list)
    #: 链条里 KG/文献都补不上的缺口 —— 既是诚实性，也是可挖掘的新方向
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
        for s in self.mechanism_steps:
            entities.add(s.start)
            entities.add(s.end)
        return entities

    @property
    def is_complete(self) -> bool:
        """假说是否完整（至少有一个锚点或一条机制步骤）"""
        return bool(self.binary_relations or self.hyperedges or self.mechanism_steps)

    @property
    def has_mechanism(self) -> bool:
        return bool(self.mechanism_steps)

    @property
    def deepest_layer(self) -> str:
        """链条下探到的最深层（用来判断有没有到分子层）。"""
        if not self.mechanism_steps:
            return ""
        idx = max(LAYERS.index(s.target_layer)
                  for s in self.mechanism_steps if s.target_layer in LAYERS)
        return LAYERS[idx]

    def evidence_state_counts(self) -> Dict[str, int]:
        out = {k: 0 for k in EVIDENCE_STATES}
        for s in self.mechanism_steps:
            out[s.evidence_state] = out.get(s.evidence_state, 0) + 1
        return out

    def to_dict(self) -> Dict:
        return {
            "query": self.query,
            "observations": self.observations,
            "conclusion": self.conclusion,
            "binary_relations": [b.to_dict() for b in self.binary_relations],
            "hyperedges": [h.to_dict() for h in self.hyperedges],
            "mechanism_steps": [s.to_dict() for s in self.mechanism_steps],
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
        parts = [f"假说: {self.query}"]
        parts.append(f"\n观察实体: {', '.join(self.observations)}")

        if self.conclusion:
            parts.append(f"\n结论: {self.conclusion}")

        if self.binary_relations:
            parts.append("\n二元关系锚点:")
            for b in self.binary_relations:
                parts.append(f"  - {b.to_triple()} (置信度: {b.confidence:.2f})")

        if self.hyperedges:
            parts.append("\n超边锚点:")
            for h in self.hyperedges:
                parts.append(f"  - {h.to_string()} (置信度: {h.confidence:.2f})")

        if self.mechanism_steps:
            parts.append("\n机制链条:")
            for i, s in enumerate(self.mechanism_steps, 1):
                parts.append(f"  {i}. {s.to_text()}")

        if self.evidence_gaps:
            parts.append("\n证据缺口:")
            for g in self.evidence_gaps:
                parts.append(f"  - {g}")

        if not self.experiment_design.is_empty():
            d = self.experiment_design
            parts.append("\n实验设计:")
            for label, val in (("模型系统", d.model_system), ("干预", d.intervention),
                               ("读出", d.readout), ("对照", d.control),
                               ("预期结果", d.expected_outcome),
                               ("证伪条件", d.falsifiable_if)):
                if val:
                    parts.append(f"  - {label}: {val}")

        if self.reasoning:
            parts.append(f"\n推理过程: {self.reasoning}")

        return "\n".join(parts)