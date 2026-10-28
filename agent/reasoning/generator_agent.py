"""generator_agent.py — 假说生成智能体"""

import json
import logging
from typing import Dict, List, Optional

from ..llm_factory import LLMFactory
from ..validation.protocol import is_valid_assertion
from .kg_interface import KGInterface
from .json_utils import extract_json_object
from .hypothesis import (
    ExperimentDesign,
    Hypothesis,
    BinaryHypothesis,
    HyperedgeHypothesis,
)
from .prompts import (
    HYPOTHESIS_GENERATION_PROMPT,
    HYPOTHESIS_JSON_SCHEMA,
    HYPOTHESIS_REFINEMENT_PROMPT,
)

logger = logging.getLogger(__name__)


class HypothesisGenerator:
    MAX_REFINED_BINARY = 10
    MAX_REFINED_HYPEREDGES = 5

    def __init__(self, llm_factory: LLMFactory, kg_interface: KGInterface):
        self.llm_factory = llm_factory
        self.kg = kg_interface

    def _build_llm(self, temperature: float = 0.3):
        return self.llm_factory.create(temperature=temperature)

    def _format_corrections_block(self, corrections: Optional[Dict]) -> str:
        if not corrections:
            return ""

        lines = [
            "[corrections suggested by the RCA step, prefer these unless they conflict "
            "with the neighborhood information]"
        ]

        reliable = corrections.get("reliable_fragments") or []
        if reliable:
            lines.append("fragments the graph confirmed as reliable, keep them:")
            for d in reliable[: self.MAX_REFINED_BINARY]:
                frag = d.get("fragment", {}) or {}
                hits = d.get("overlap_count", 0)
                if frag.get("kind") == "binary":
                    lines.append(
                        f"  - ({frag.get('head')}) --[{frag.get('relation')}]--> "
                        f"({frag.get('tail')})  [explains {hits} observed entities]"
                    )
                elif frag.get("kind") == "hyperedge":
                    ents = ", ".join(frag.get("entities") or [])
                    desc = (frag.get("description") or "")[:80]
                    lines.append(f"  - ({ents}) -> {desc}  [explains {hits} observed entities]")

        cands = corrections.get("neighborhood_candidates") or []
        if cands:
            lines.append(
                "candidate anchors from the neighborhood, best first; use them to replace "
                "unreliable fragments:"
            )
            for c in cands[:5]:
                hits = c.get("hits") or []
                lines.append(
                    f"  - [{c.get('relation')}] {c.get('neighbor')} "
                    f"explains {c.get('hit_count', 0)} observed entities: "
                    f"{', '.join(hits[:5])}"
                )

        rb = corrections.get("refined_binary") or []
        if rb:
            lines.append("suggested binary relations:")
            for b in rb[: self.MAX_REFINED_BINARY]:
                if not isinstance(b, dict):
                    continue
                head = b.get("head", "")
                rel = b.get("relation", "")
                tail = b.get("tail", "")
                conf = b.get("confidence", 0.5)
                if head and rel and tail:
                    lines.append(f"  - ({head}) --[{rel}]--> ({tail}) confidence={conf}")

        rh = corrections.get("refined_hyperedges") or []
        if rh:
            lines.append("suggested hyperedges:")
            for h in rh[: self.MAX_REFINED_HYPEREDGES]:
                if not isinstance(h, dict):
                    continue
                ents = h.get("entities") or []
                desc = (h.get("description") or "")[:100]
                conf = h.get("confidence", 0.5)
                if len(ents) >= 2 and desc:
                    lines.append(f"  - ({', '.join(ents)}) -> {desc} confidence={conf}")

        if len(lines) == 1:
            return ""
        return "\n".join(lines)

    async def generate(
        self,
        query: str,
        observations: List[str],
        constraints: Optional[Dict] = None,
        feedback: Optional[str] = None,
        structured_corrections: Optional[Dict] = None,
        temperature: float = 0.3,
        retrieved_evidence: str = "",
    ) -> Hypothesis:
        constraints = constraints or {}
        constraints.setdefault("max_depth", 2)
        constraints.setdefault("prefer_hyperedges", True)

        neighborhood_info = self._get_neighborhood_info(observations, constraints["max_depth"])
        # 留给轨迹审计与惊奇度：它们要知道生成时到底看到了什么材料
        self.last_neighborhood_info = neighborhood_info

        if feedback:
            prompt = HYPOTHESIS_REFINEMENT_PROMPT.format(
                query=query,
                observations=", ".join(observations),
                neighborhood_info=json.dumps(neighborhood_info, ensure_ascii=False, indent=2),
                constraints=json.dumps(constraints, ensure_ascii=False, indent=2),
                feedback=feedback,
                structured_corrections=self._format_corrections_block(structured_corrections),
                schema=HYPOTHESIS_JSON_SCHEMA,
            )
        else:
            prompt = HYPOTHESIS_GENERATION_PROMPT.format(
                query=query,
                observations=", ".join(observations),
                neighborhood_info=json.dumps(neighborhood_info, ensure_ascii=False, indent=2),
                constraints=json.dumps(constraints, ensure_ascii=False, indent=2),
                schema=HYPOTHESIS_JSON_SCHEMA,
                retrieved_evidence=retrieved_evidence,
            )

        llm = self._build_llm(temperature=temperature)
        response = await llm.ainvoke(prompt)

        hypothesis = self._parse_response(
            response.content,
            query=query,
            observations=observations,
            retrieved_evidence=retrieved_evidence,
        )
        return hypothesis

    def _get_neighborhood_info(self, observations: List[str], depth: int) -> Dict:
        info = {}

        for name in observations:
            neighborhood = self.kg.get_neighborhood(name, depth=depth)
            if neighborhood:
                simplified = {
                    "entity": neighborhood.get("entity", {}).get("name", name),
                    "type": neighborhood.get("entity", {}).get("type", "Unknown"),
                    "relations_from": [
                        f"{r.get('relation')} -> {r.get('tail')}"
                        for r in neighborhood.get("out_relations", [])[:10]
                    ],
                    "relations_to": [
                        f"{r.get('head')} -> {r.get('relation')}"
                        for r in neighborhood.get("in_relations", [])[:10]
                    ],
                    "hyperedges": [
                        f"({', '.join(h.get('entities', [])[:4])}) → {h.get('description', '')[:100]}"
                        for h in neighborhood.get("hyperedges", [])[:5]
                    ],
                }
                info[name] = simplified

        if len(observations) >= 2:
            common = self.kg.get_common_relations(observations)
            if common:
                info["common_relations"] = [
                    f"{r.get('head')} --[{r.get('relation')}]--> {r.get('tail')}"
                    for r in common[:5]
                ]

        return info

    def _parse_response(
        self,
        content: str,
        query: str,
        observations: List[str],
        retrieved_evidence: str = "",
    ) -> Hypothesis:
        data = extract_json_object(content)
        if not isinstance(data, dict):
            data = {}

        binary_relations = []
        binary_data = data.get("binary_relations", [])
        dropped_binary = 0
        if isinstance(binary_data, list):
            for b in binary_data:
                if not isinstance(b, dict):
                    continue
                head = str(b.get("head") or "").strip()
                relation = str(b.get("relation") or "").strip()
                tail = str(b.get("tail") or "").strip()
                # head/tail 缺失的二元关系是**废的**：KG 上没法验证，还会作为一条
                # "必然不成立"的断言把内部断言支持率算低（实测把 2/2=100% 压成
                # 2/3=66.7%）。口径由 validation.protocol 统一给出，解析阶段与
                # 执行器、表 5 抽样池共用同一份实现。
                if not is_valid_assertion("binary", head=head, tail=tail):
                    dropped_binary += 1
                    continue
                confidence = b.get("confidence", 0.5)
                if not isinstance(confidence, (int, float)):
                    confidence = 0.5
                # 一律保留模型写下的实体名，不做"规范化改写"。
                # 这里的 resolve_name 在精确匹配失败时会取模糊检索的第一名（且无相似度
                # 门槛）：实测 "CD4+ T cells" 因为实体 "T" 是它的子串而被改成 "T"，
                # 断言的措辞被框架悄悄换掉，审计只能看到残缺的实体名。
                # 谱匹配交给执行器（它有自己的容错匹配），断言文本必须保持原样。
                binary_relations.append(
                    BinaryHypothesis(
                        head=head,
                        relation=relation,
                        tail=tail,
                        confidence=confidence,
                        evidence=b.get("evidence", ""),
                    )
                )
        if dropped_binary:
            logger.warning(
                "[%s] 丢弃 %d 条 head/tail 为空的二元关系假说（模型没按格式输出）",
                type(self).__name__,
                dropped_binary,
            )

        hyperedges = []
        hyper_data = data.get("hyperedges", [])
        dropped_hyper = 0
        if isinstance(hyper_data, list):
            for h in hyper_data:
                if not isinstance(h, dict):
                    continue
                entities = h.get("entities", [])
                if not isinstance(entities, list):
                    entities = []
                description = str(h.get("description") or "").strip()
                # 超边至少要 3 个成员且有描述（与执行器、表 5 抽样池同一口径），
                # 否则它连断言都构不成，留着只会污染统计。
                if not is_valid_assertion("hyperedge", entities=entities, description=description):
                    dropped_hyper += 1
                    continue
                confidence = h.get("confidence", 0.5)
                if not isinstance(confidence, (int, float)):
                    confidence = 0.5
                hyperedges.append(
                    HyperedgeHypothesis(
                        entities=list(entities),
                        description=description,
                        confidence=confidence,
                        evidence=h.get("evidence", ""),
                    )
                )
        if dropped_hyper:
            logger.warning(
                "[%s] 丢弃 %d 条成员不足/无描述的超边假说", type(self).__name__, dropped_hyper
            )

        confidence = data.get("confidence", 0.0)
        if not isinstance(confidence, (int, float)):
            confidence = 0.0

        reasoning = data.get("reasoning", "")
        if not isinstance(reasoning, str):
            reasoning = ""

        iteration = data.get("iteration", 0)
        if not isinstance(iteration, int):
            iteration = 0

        conclusion = str(data.get("conclusion") or "").strip()

        return Hypothesis(
            query=query,
            observations=observations,
            binary_relations=binary_relations,
            hyperedges=hyperedges,
            conclusion=conclusion,
            evidence_gaps=self._parse_gaps(data.get("evidence_gaps")),
            experiment_design=self._parse_experiment(data.get("experiment_design")),
            confidence=confidence,
            reasoning=reasoning,
            iteration=iteration,
        )

    # ------------------------------------------------------------------
    # 实验设计解析
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_gaps(raw) -> List[str]:
        if isinstance(raw, list):
            return [str(g).strip() for g in raw if str(g).strip()][:12]
        if isinstance(raw, str) and raw.strip():
            return [raw.strip()]
        return []

    @staticmethod
    def _parse_experiment(raw) -> ExperimentDesign:
        if not isinstance(raw, dict):
            return ExperimentDesign()
        pick = lambda *keys: next(  # noqa: E731
            (str(raw[k]).strip() for k in keys if raw.get(k)), ""
        )
        return ExperimentDesign(
            model_system=pick("model_system", "model", "species"),
            intervention=pick("intervention", "treatment"),
            readout=pick("readout", "readout_metrics", "measurement"),
            control=pick("control", "controls"),
            expected_outcome=pick("expected_outcome", "expected"),
            falsifiable_if=pick("falsifiable_if", "falsification", "falsify"),
        )

    async def generate_initial(
        self,
        query: str,
        observations: List[str],
        constraints: Optional[Dict] = None,
        retrieved_evidence: str = "",
    ) -> Hypothesis:
        return await self.generate(
            query, observations, constraints=constraints, retrieved_evidence=retrieved_evidence
        )

    async def refine(
        self,
        hypothesis: Hypothesis,
        feedback: str,
        constraints: Optional[Dict] = None,
        structured_corrections: Optional[Dict] = None,
        retrieved_evidence: str = "",
    ) -> Hypothesis:
        return await self.generate(
            query=hypothesis.query,
            observations=hypothesis.observations,
            constraints=constraints,
            feedback=feedback,
            structured_corrections=structured_corrections,
            retrieved_evidence=retrieved_evidence,
            temperature=0.2,
        )
