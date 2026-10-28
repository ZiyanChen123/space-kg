"""rca_agent.py — 根因分析智能体（有界 ReAct）。"""

import json
import logging
from typing import Any, Dict, List

from ..llm_factory import LLMFactory
from .hypothesis import Hypothesis
from .executor import ExecutionResult
from .json_utils import extract_json_object
from .kg_interface import KGInterface
from .prompts import RCA_PROMPT
from .rca_tools import RCATools

logger = logging.getLogger(__name__)


class RootCauseAnalysisAgent:
    MAX_PROBE_ENTITIES = 3
    MAX_FRAGMENTS_TO_DIAGNOSE = 20
    RELIABLE_FRAGMENT_THRESHOLD = 0.5

    def __init__(self, llm_factory: LLMFactory, kg_interface: KGInterface):
        self.llm_factory = llm_factory
        self.kg = kg_interface
        self.tools = RCATools(kg_interface)

    def _build_llm(self, temperature: float = 0.0):
        return self.llm_factory.create(temperature=temperature)

    async def analyze(
        self,
        hypothesis: Hypothesis,
        execution_result: ExecutionResult,
    ) -> Dict:
        tool_output = self._run_tools(hypothesis)
        context = self._build_context(hypothesis, execution_result, tool_output)

        prompt = RCA_PROMPT.format(
            query=hypothesis.query,
            observations=", ".join(hypothesis.observations),
            hypothesis_nl=hypothesis.to_nl(),
            assertion_support_rate=execution_result.assertion_support_rate,
            matched_entities=", ".join(execution_result.matched_entities),
            unexplained_entities=", ".join(
                set(hypothesis.observations) - set(execution_result.matched_entities)
            ),
            assertion_diagnosis=json.dumps(
                self._format_assertion_diagnosis(execution_result),
                ensure_ascii=False,
                indent=2,
            ),
            fragment_diagnosis=json.dumps(
                self._format_fragment_diagnosis(tool_output),
                ensure_ascii=False,
                indent=2,
            ),
            neighborhood_probing=json.dumps(
                self._format_neighborhood_probing(tool_output),
                ensure_ascii=False,
                indent=2,
            ),
            context=json.dumps(context, ensure_ascii=False, indent=2),
        )

        llm = self._build_llm(temperature=0.0)
        response = await llm.ainvoke(prompt)
        analysis = self._parse_response(response.content)

        analysis["reliable_fragments"] = tool_output["reliable_fragments"]
        analysis["unreliable_fragments"] = tool_output["unreliable_fragments"]
        analysis["neighborhood_candidates"] = tool_output["intersection_candidates"]
        analysis["fragment_diagnosis"] = {
            "fragments": tool_output["fragments"],
            "neighborhoods": tool_output["neighborhoods"],
        }
        return analysis

    def _run_tools(self, hypothesis: Hypothesis) -> Dict[str, Any]:
        try:
            return self.tools.diagnose_hypothesis(
                hypothesis,
                observations=hypothesis.observations,
                max_unreliable_to_probe=self.MAX_PROBE_ENTITIES,
                reliable_threshold=self.RELIABLE_FRAGMENT_THRESHOLD,
                max_fragments=self.MAX_FRAGMENTS_TO_DIAGNOSE,
            )
        except Exception as exc:
            logger.warning("[RCA] 工具预处理失败，退化为纯 LLM 诊断: %s", exc)
            return {
                "fragments": [],
                "reliable_fragments": [],
                "unreliable_fragments": [],
                "neighborhoods": {},
                "intersection_candidates": [],
            }

    @staticmethod
    def _format_assertion_diagnosis(execution_result: ExecutionResult) -> List[Dict[str, Any]]:
        """把评测智能体（轨迹审计）的诊断整理成 RCA 可用的紧凑结构。"""
        out: List[Dict[str, Any]] = []
        for d in (getattr(execution_result, "diagnoses", None) or [])[:12]:
            diag = d.get("diagnosis") or {}
            issues = diag.get("issues") or []
            if isinstance(issues, str):
                issues = [issues]
            missing = diag.get("missing_evidence") or []
            if isinstance(missing, str):
                missing = [missing]
            out.append(
                {
                    "statement": d.get("statement", ""),
                    "match": d.get("match", ""),
                    "summary": diag.get("summary", "") or d.get("reasoning", ""),
                    "issues": [str(i)[:200] for i in issues[:4]],
                    "missing_evidence": [str(i)[:200] for i in missing[:3]],
                    "suggested_fix": str(diag.get("suggested_fix", ""))[:300],
                }
            )
        return out

    def _format_fragment_diagnosis(self, tool_output: Dict[str, Any]) -> List[Dict[str, Any]]:
        out = []
        for d in (tool_output.get("fragments") or [])[: self.MAX_FRAGMENTS_TO_DIAGNOSE]:
            frag = d.get("fragment", {})
            if frag.get("kind") == "binary":
                stmt = f"({frag.get('head')}) --[{frag.get('relation')}]--> ({frag.get('tail')})"
            else:
                ents = ", ".join(frag.get("entities") or [])
                stmt = f"({ents}) → {(frag.get('description') or '')[:80]}"
            out.append(
                {
                    "statement": stmt,
                    "overlap_count": d.get("overlap_count", 0),
                    "overlap_ratio": round(d.get("overlap_ratio", 0.0), 3),
                    "kg_supported": d.get("kg_supported", False),
                    "matched_in_observations": d.get("matched_entities", []),
                }
            )
        return out

    def _format_neighborhood_probing(self, tool_output: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for ent, nb in (tool_output.get("neighborhoods") or {}).items():
            out[ent] = {
                "flat_candidates": [
                    {
                        "relation": c.get("relation"),
                        "neighbor": c.get("neighbor"),
                        "direction": c.get("direction"),
                        "confidence": round(c.get("confidence", 0.5), 3),
                    }
                    for c in (nb.get("flat_candidates") or [])[:8]
                ],
                "two_hop_candidates": [
                    {
                        "mid": c.get("mid"),
                        "relation_1": c.get("relation_1"),
                        "relation_2": c.get("relation_2"),
                        "neighbor": c.get("neighbor"),
                        "confidence": round(c.get("confidence", 0.5), 3),
                    }
                    for c in (nb.get("two_hop_candidates") or [])[:5]
                ],
                "hyperedges": [
                    {"entities": h.get("entities"), "description": h.get("description")}
                    for h in (nb.get("hyperedges") or [])[:3]
                ],
            }
        out["__intersection__"] = [
            {
                "relation": c.get("relation"),
                "neighbor": c.get("neighbor"),
                "hits": c.get("hits"),
                "hit_count": c.get("hit_count"),
                "observation_hit_ratio": round(c.get("observation_hit_ratio", 0.0), 3),
            }
            for c in (tool_output.get("intersection_candidates") or [])[:5]
        ]
        return out

    def _build_context(
        self,
        hypothesis: Hypothesis,
        result: ExecutionResult,
        tool_output: Dict[str, Any],
    ) -> Dict:
        context = {
            "binary_relations": [b.to_dict() for b in hypothesis.binary_relations],
            "hyperedges": [h.to_dict() for h in hypothesis.hyperedges],
            "matched_entity_count": len(result.matched_entities),
            "matched_binary_count": len(result.matched_binary),
            "matched_hyper_count": len(result.matched_hyperedges),
            "reliable_fragment_count": len(tool_output.get("reliable_fragments") or []),
            "unreliable_fragment_count": len(tool_output.get("unreliable_fragments") or []),
        }

        probed = set((tool_output.get("neighborhoods") or {}).keys())
        for name in hypothesis.observations:
            if name in result.matched_entities:
                continue
            if name in probed:
                continue
            neighborhood = self.kg.get_neighborhood(name, depth=1)
            if neighborhood:
                context[f"neighborhood_of_{name}"] = {
                    "relations": [
                        f"{r.get('head')} --[{r.get('relation')}]--> {r.get('tail')}"
                        for r in neighborhood.get("out_relations", [])[:5]
                    ],
                    "hyperedges": [
                        f"({', '.join(h.get('entities', [])[:3])}) → "
                        f"{h.get('description', '')[:80]}"
                        for h in neighborhood.get("hyperedges", [])[:3]
                    ],
                }
        return context

    def _parse_response(self, content: str) -> Dict:
        data = extract_json_object(content)
        if data:
            data.setdefault("diagnosis", "")
            data.setdefault("issues", [])
            data.setdefault("suggestions", [])
            data.setdefault("refined_binary", [])
            data.setdefault("refined_hyperedges", [])
            return data

        return {
            "diagnosis": "low overlap between the hypothesis and the graph; widen the search",
            "issues": ["too few matched entities", "some relations are not supported by the graph"],
            "suggestions": [
                "use more general relation words",
                "consider linking through a hyperedge",
            ],
            "refined_binary": [],
            "refined_hyperedges": [],
        }

    @staticmethod
    def format_feedback(analysis: Dict, execution_result: ExecutionResult) -> str:
        parts = [
            f"graph anchor coverage: {execution_result.assertion_support_rate:.2%} "
            f"({execution_result.n_supported}/{execution_result.n_assertions} assertions "
            f"supported by the graph)",
        ]
        if analysis.get("diagnosis"):
            parts.append(f"diagnosis: {analysis['diagnosis']}")
        if analysis.get("issues"):
            parts.append("issues:")
            for issue in analysis["issues"][:3]:
                parts.append(f"  - {issue}")
        if analysis.get("suggestions"):
            parts.append("suggestions:")
            for suggestion in analysis["suggestions"][:3]:
                parts.append(f"  - {suggestion}")

        # 内部核验智能体的逐条诊断：比 overlap 统计更具体，优先反馈给生成方
        diag_lines: List[str] = []
        for d in RootCauseAnalysisAgent._format_assertion_diagnosis(execution_result)[:5]:
            head = f"  - {d['statement']}"
            if d.get("summary"):
                head += f" -> {d['summary']}"
            diag_lines.append(head)
            for issue in d.get("issues", [])[:2]:
                diag_lines.append(f"      issue: {issue}")
            if d.get("missing_evidence"):
                diag_lines.append(f"      missing evidence: {d['missing_evidence'][0]}")
            if d.get("suggested_fix"):
                diag_lines.append(f"      suggested fix: {d['suggested_fix']}")
        if diag_lines:
            parts.append(
                "per-assertion diagnosis from the internal verifier, correct along these lines:"
            )
            parts.extend(diag_lines)

        reliable = analysis.get("reliable_fragments") or []
        if reliable:
            parts.append(f"fragments the graph confirmed as reliable: {len(reliable)} (keep)")
        unreliable = analysis.get("unreliable_fragments") or []
        if unreliable:
            parts.append(
                f"fragments that explain no observed entity: {len(unreliable)} (replace or delete)"
            )
        cands = analysis.get("neighborhood_candidates") or []
        if cands:
            parts.append("candidate anchors from the neighborhood, best first:")
            for c in cands[:3]:
                parts.append(
                    f"  - [{c.get('relation')}] {c.get('neighbor')} "
                    f"explains {c.get('hit_count')} observed entities"
                )

        return "\n".join(parts)

    async def generate_feedback(
        self,
        hypothesis: Hypothesis,
        result: ExecutionResult,
    ) -> str:
        analysis = await self.analyze(hypothesis, result)
        return self.format_feedback(analysis, result)
