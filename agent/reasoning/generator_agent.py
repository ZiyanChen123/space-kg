"""generator_agent.py — 假说生成智能体"""

import json
import logging
from typing import Dict, List, Optional

from ..llm_factory import LLMFactory
from ..validation.protocol import is_valid_assertion
from .kg_interface import KGInterface
from .json_utils import extract_json_object
from .hypothesis import (
    EVIDENCE_INFERRED, EVIDENCE_KNOWN, EVIDENCE_LABELS, EVIDENCE_LITERATURE,
    EVIDENCE_STATES, LAYERS, MAX_LAYER_JUMP, ExperimentDesign, Hypothesis,
    BinaryHypothesis, HyperedgeHypothesis, MechanismStep,
)
from .prompts import (
    HYPOTHESIS_GENERATION_PROMPT, HYPOTHESIS_JSON_SCHEMA, HYPOTHESIS_REFINEMENT_PROMPT,
)

logger = logging.getLogger(__name__)

#: 注入生成提示词的检索证据上限。实测 2 万字符会让 9B 干脆不看材料
#: （链条退化成"氧化应激 → 基因表达 → 甲基化"这种不含任何分子名的空话），
#: 截断后它才会真的用上直连检索与模型总结里的分子实体。
MAX_EVIDENCE_CHARS = 10000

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

        lines = ["[corrections suggested by the RCA step, prefer these unless they conflict "
                 "with the neighborhood information]"]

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
                retrieved_evidence=self._bounded_evidence(retrieved_evidence),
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

    @staticmethod
    def _bounded_evidence(evidence: str, limit: int = MAX_EVIDENCE_CHARS) -> str:
        """把检索证据裁到可消化的长度，并明确标注"未启用检索"。

        实测：一次检索能拿到近 2 万字符（直连联网两段 + 模型总结 + 工具原始返回）。
        整段塞进提示词后，9B 反而**不看它** —— 链条退化成
        `氧化应激 → 基因表达 → DNA 甲基化` 这种空话，分子名一个都没用上。
        截断保留最有价值的前段（直连检索 + 模型总结），并显式告诉模型后面还有内容，
        避免它以为材料就到这儿。
        """
        text = (evidence or "").strip()
        if not text:
            return ("(no external retrieval was run: molecular steps rest on the model's own "
                    "knowledge, so mark every one of them inferred and list the key gaps in "
                    "evidence_gaps)")
        if len(text) <= limit:
            return text
        return text[:limit] + f"\n\n...[evidence truncated here, {len(text)} characters in full]"

    def _molecular_pool(self, observations: List[str], depth: int = 3,
                        limit: int = 45) -> List[str]:
        """收集观察实体邻域里的 **GENE / PROTEIN** 实体名，作为分子层的候选池。

        为什么必须有这个池子：图谱里有约 1600 个基因/蛋白实体，且真带边
        （``Runx2 --[regulates]--> osteoblastogenesis``、``p53 --[inhibits]--> mTOR``）。
        但**具体到某个问题的分子可能压根不存在** —— 例如甲基化机器
        （``DNMT1``/``TET2``/``5-methylcytosine``/``CpG``）在图谱里是 0 个。

        不给池子，模型只能自己造缩写（实测出现 ``DN``/``OB``/``ALT``，等于没点名，
        而且凭空冒出 ``fluoride treatment`` 这种与问题无关的内容）；给了池子，
        它要么选到图谱里真实存在的分子，要么就**知道图谱里没有** —— 后者正是最该
        被写进 ``evidence_gaps`` 的东西，也是"带框架"相对裸模型的价值所在。
        """
        names: List[str] = []
        seen = set()
        for obs in observations:
            try:
                nb = self.kg.get_neighborhood(obs, depth=depth)
            except Exception:
                continue
            if not nb:
                continue
            cand = set()
            for r in (nb.get("out_relations") or []):
                cand.add(str(r.get("tail") or ""))
            for r in (nb.get("in_relations") or []):
                cand.add(str(r.get("head") or ""))
            for h in (nb.get("hyperedges") or []):
                cand.update(str(x) for x in (h.get("entities") or []))
            for name in cand:
                if not name or name.lower() in seen:
                    continue
                ent = self.kg.get_entity(name)
                if ent and (ent.get("type") or "").upper() in ("GENE", "PROTEIN"):
                    seen.add(name.lower())
                    names.append(ent.get("name") or name)
        return names[:limit]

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

        # 分子层候选池：模型要写 molecular 步骤时可以从这里挑真实存在的基因/蛋白。
        # 池子为空也是**有效信息** —— 说明这个方向在自有图谱里没有分子层支撑，
        # 那就该如实写进 evidence_gaps，而不是造一个缩写糊过去。
        pool = self._molecular_pool(observations)
        info["__molecular_pool__"] = pool or [
            "(no GENE/PROTEIN entity in the neighborhood of this question: write molecular "
            "steps with full canonical names, mark them inferred, and list them in "
            "evidence_gaps)"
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
                binary_relations.append(BinaryHypothesis(
                    head=self.kg.resolve_name(head),
                    relation=relation,
                    tail=self.kg.resolve_name(tail),
                    confidence=confidence,
                    evidence=b.get("evidence", ""),
                    is_observed=b.get("is_observed", False),
                ))
        if dropped_binary:
            logger.warning(
                "[%s] 丢弃 %d 条 head/tail 为空的二元关系假说（模型没按格式输出）",
                type(self).__name__, dropped_binary)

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
                if not is_valid_assertion("hyperedge", entities=entities,
                                          description=description):
                    dropped_hyper += 1
                    continue
                confidence = h.get("confidence", 0.5)
                if not isinstance(confidence, (int, float)):
                    confidence = 0.5
                hy_entities = self.kg.resolve_names(entities)
                hyperedges.append(HyperedgeHypothesis(
                    entities=hy_entities,
                    description=description,
                    confidence=confidence,
                    evidence=h.get("evidence", ""),
                    is_observed=h.get("is_observed", False),
                ))
        if dropped_hyper:
            logger.warning(
                "[%s] 丢弃 %d 条成员不足/无描述的超边假说",
                type(self).__name__, dropped_hyper)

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
            mechanism_steps=self._parse_mechanism_steps(
                data.get("mechanism_steps"), retrieved_evidence),
            evidence_gaps=self._parse_gaps(data.get("evidence_gaps")),
            experiment_design=self._parse_experiment(data.get("experiment_design")),
            confidence=confidence,
            reasoning=reasoning,
            iteration=iteration,
        )

    # ------------------------------------------------------------------
    # 机制链条 / 实验设计 的解析与核验
    # ------------------------------------------------------------------

    def _parse_mechanism_steps(self, raw, retrieved_evidence: str = "") -> List[MechanismStep]:
        """解析分层机制链条，并对 ``[已知]``/``[文献]`` 声称做核验。"""
        if not isinstance(raw, list):
            return []
        steps: List[MechanismStep] = []
        prev_layer = "organismal"
        dropped = 0
        for item in raw:
            if not isinstance(item, dict):
                continue
            start = str(item.get("start") or item.get("from") or "").strip()
            end = str(item.get("end") or item.get("to") or "").strip()
            relation = str(item.get("relation") or "").strip()
            # 端点为空的步骤是废话（跟空二元关系一个道理），直接丢
            if not start or not end:
                dropped += 1
                continue
            src = str(item.get("source_layer") or "").strip().lower()
            dst = str(item.get("target_layer") or item.get("layer") or "").strip().lower()
            if src not in LAYERS:
                src = prev_layer
            if dst not in LAYERS:
                # 只给了单层：把上一步的落点当起点，缺的落点往下一层
                dst = LAYERS[min(len(LAYERS) - 1, LAYERS.index(src) + 1)]
            state = self._norm_evidence_state(item.get("evidence_state"))
            step = MechanismStep(
                start=self.kg.resolve_name(start), relation=relation,
                end=self.kg.resolve_name(end),
                source_layer=src, target_layer=dst, evidence_state=state,
                evidence=str(item.get("evidence") or "")[:400],
            )
            steps.append(self._ground_step(step, retrieved_evidence))
            prev_layer = dst
        if dropped:
            logger.warning("[%s] 丢弃 %d 条端点为空的机制步骤",
                           type(self).__name__, dropped)

        # 质量体检：只记日志、不动内容。
        # 缩写名（DN/OB/ISS）和回跳（molecular 之后又回 organismal）是提示词明令禁止的，
        # 但仍然会出现；记下来才知道提示词约束到底起没起作用。
        short = [s for s in steps if self._looks_abbreviated(s.start)
                 or self._looks_abbreviated(s.end)]
        back = [s for s in steps
                if s.source_layer in LAYERS and s.target_layer in LAYERS
                and LAYERS.index(s.target_layer) < LAYERS.index(s.source_layer) - MAX_LAYER_JUMP]
        if short:
            logger.warning("[%s] %d 条机制步骤用了疑似缩写名（提示词要求完整规范名）: %s",
                           type(self).__name__, len(short),
                           [f"{s.start}->{s.end}" for s in short[:3]])
        if back:
            logger.warning("[%s] %d 条机制步骤层级回跳（应逐级向下或同层）: %s",
                           type(self).__name__, len(back),
                           [f"{s.source_layer}->{s.target_layer}" for s in back[:3]])
        return steps

    @staticmethod
    def _looks_abbreviated(name: str) -> bool:
        """疑似自造缩写：全大写 1-4 个字母（``DN`` / ``OB`` / ``ISS``）。

        真正合法的全大写实体名（如 ``BDNF``）会有图谱锚点背书，这里只看形态、
        命中率低也无所谓 —— 它只用来记日志，不参与任何判定。
        """
        n = (name or "").strip()
        return bool(n) and n.isupper() and 1 <= len(n) <= 4 and n.isalpha()

    @staticmethod
    def _norm_evidence_state(value) -> str:
        """证据状态归一化：模型可能给英文 token，也可能给中文标签。"""
        if isinstance(value, str):
            v = value.strip().lower()
            if v in EVIDENCE_STATES:
                return v
            for key, label in EVIDENCE_LABELS.items():
                if label in value:
                    return key
        return EVIDENCE_INFERRED

    def _ground_step(self, step: MechanismStep, retrieved_evidence: str = "") -> MechanismStep:
        """核验这一步：``[已知]`` KG 认不认？``[文献]`` 检索材料里到底提没提？端点可核对吗？

        **这是"带框架"相对裸模型的核心差别** —— 裸模型只能*声称*某一步已知/有文献，
        框架能*核对*。核不上就降级并留下说明，免得把"我觉得显然"包装成"图谱里有"。

        核验是确定性的、零 LLM 调用。
        """
        step.grounded = None
        if step.evidence_state == EVIDENCE_KNOWN:
            linked = bool(self.kg.get_relations_between(step.start, step.end))
            step.grounded = linked
            if not linked:
                step.evidence_state = EVIDENCE_INFERRED
                note = "框架核验：KG 中没有这两个实体之间的直接关系，已由「已知」降级为「推断」"
                step.evidence = f"{step.evidence}；{note}" if step.evidence else note
        elif step.evidence_state == EVIDENCE_LITERATURE:
            # `literature` 必须真的能在**本轮检索到的材料**里找到痕迹。
            # 两端一个都没出现，说明这一步并不是"查出来的"，而是模型自己的知识 ——
            # 那就该老实降为 `inferred`。只要求"至少出现一个端点"是为了避免
            # 模型总结时换了写法（DNMT1 / DNA methyltransferase 1）造成误降级。
            blob = (retrieved_evidence or "").lower()
            hits = [x for x in (step.start, step.end) if x and x.lower() in blob]
            if blob and hits:
                step.grounded = True
            elif blob:
                step.grounded = False
                step.evidence_state = EVIDENCE_INFERRED
                note = ("框架核验：本轮检索到的材料里没有出现 "
                        f"{'、'.join(x for x in (step.start, step.end) if x)}，"
                        "该步并非检索所得，已由「文献」降级为「推断」")
                step.evidence = f"{step.evidence}；{note}" if step.evidence else note

        # 端点是不是自造缩写？模型在图谱里找不到想说的分子时会缩写成 ``DN``/``OB``，
        # 那不是实体名、谁也无法核对。**不删步骤**（删了会连带丢掉整条链），
        # 只把"框架核不上"这件事记明白，由界面标出来。
        bad = [x for x in (step.start, step.end) if self._looks_abbreviated(x)]
        if bad:
            if step.grounded is None:
                step.grounded = False
            note = (f"框架未能核对端点 {'、'.join(bad)}：疑似自造缩写，"
                    f"不是可查证的实体名")
            step.evidence = f"{step.evidence}；{note}" if step.evidence else note
        return step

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
            (str(raw[k]).strip() for k in keys if raw.get(k)), "")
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
        return await self.generate(query, observations, constraints=constraints,
                                   retrieved_evidence=retrieved_evidence)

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