"""
orchestrator.py — 推理编排器
协调各智能体完成假说生成与验证
"""

import logging
import asyncio
import time
from typing import Dict, List, Optional, Any
from datetime import datetime

from ..llm_factory import LLMFactory
from .kg_interface import KGInterface
from .intent_agent import IntentAgent
from .generator_agent import HypothesisGenerator
from .executor import ExecutionResult, HypothesisExecutor
from .rca_agent import RootCauseAnalysisAgent
from .hypothesis import Hypothesis
from .action_to_nl import hypothesis_to_nl, rule_summary, summarize_execution
from .trajectory_audit import (
    TrajectoryAuditor,
    audit_hypothesis,
    as_diagnoses,
    format_material,
    hypothesis_statements,
)

logger = logging.getLogger(__name__)


def _reasoning_cfg(path: str, default: Any) -> Any:
    """读 config/pipeline.yaml 的 ``reasoning.*`` 默认值。

    调用方显式传参时以调用方为准（传 ``None`` 才走这里），配置文件只是部署级兜底。
    """
    try:
        from ..config import get_config

        val = get_config().get_nested(f"reasoning.{path}")
        return default if val is None else val
    except Exception:  # noqa: BLE001
        return default


def _round_key(rate: float, threshold: float = 0.6, established: bool = True) -> tuple:
    """挑历史最优轮次的排序键：先看"达标且论证成立"，再看支持率本身。

    论证成立参与排序是必要的：支持率高但结论推不出来的轮次，不该赢过结论站得住的那轮。
    """
    return (bool(established) and rate >= threshold, bool(established), round(rate, 4))


class ReasoningOrchestrator:
    """推理编排器：意图识别 → 假说生成 → 执行 → 根因分析 → 迭代优化 →（可选）外部断言核验。"""

    def __init__(
        self,
        llm_factory: LLMFactory,
        kg_data: Dict,
        max_iterations: int = 3,
        assertion_threshold: float = 0.6,
        chunk_store: Optional[Any] = None,
        surprise: bool = False,
        surprise_samples: int = 30,
        surprise_concurrency: int = 2,
        mechanism_retrieval: Optional[bool] = None,
        mechanism_retrieval_tool_calls: Optional[int] = None,
        mechanism_retrieval_web_search: Optional[bool] = None,
        mechanism_retrieval_external: Optional[bool] = None,
    ):
        self.llm_factory = llm_factory
        self.max_iterations = max_iterations
        self.assertion_threshold = assertion_threshold
        self.kg = KGInterface(kg_data, llm_factory=llm_factory)
        self.intent_agent = IntentAgent(llm_factory, self.kg)
        self.generator = HypothesisGenerator(llm_factory, self.kg)
        self.executor = HypothesisExecutor(self.kg)
        self.rca_agent = RootCauseAnalysisAgent(llm_factory, self.kg)

        # 断言核验 = 轨迹审计：评估智能体读生成阶段的材料与工具轨迹，判断哪些断言有据、
        # 依据来自内部图谱还是外部检索。
        self.auditor = TrajectoryAuditor(llm_factory)
        self._chunk_store = chunk_store

        # 贝叶斯惊奇度（默认关闭：每断言 2n 次 LLM 采样，成本明显）
        self.surprise = bool(surprise)
        self.surprise_samples = max(1, int(surprise_samples))
        self.surprise_concurrency = max(1, int(surprise_concurrency))

        # 分子机制证据检索：写假说之前先用核验者那套工具查一遍，留下可审计的轨迹。
        self.mechanism_retrieval = bool(
            _reasoning_cfg("mechanism_retrieval.enabled", False)
            if mechanism_retrieval is None
            else mechanism_retrieval
        )
        self.retriever = None
        self.last_retrieval: Dict[str, Any] = {}
        if self.mechanism_retrieval:
            try:
                from .mechanism_retrieval import MechanismEvidenceRetriever

                self.retriever = MechanismEvidenceRetriever(
                    llm_factory=llm_factory,
                    sources=None,
                    entity_types=None,
                    # 内外两套工具都给它，使它能在图谱里先走、断掉的地方再补。
                    kg=self.kg,
                    chunk_store=chunk_store,
                    enable_web_search=bool(
                        _reasoning_cfg("mechanism_retrieval.web_search", True)
                        if mechanism_retrieval_web_search is None
                        else mechanism_retrieval_web_search
                    ),
                    # 关掉后检索只用自有图谱工具：用于对照"外部知识对推理的影响"
                    enable_external=bool(
                        _reasoning_cfg("mechanism_retrieval.external", True)
                        if mechanism_retrieval_external is None
                        else mechanism_retrieval_external
                    ),
                    # 下限：提示词里"至少查几次"（界面上那个"最少工具调用次数"）
                    min_tool_calls=int(
                        _reasoning_cfg("mechanism_retrieval.tool_calls", 3)
                        if mechanism_retrieval_tool_calls is None
                        else mechanism_retrieval_tool_calls
                    ),
                    # 上限：检索预算，默认 20（与联网基线同一个数）
                    max_tool_calls=int(_reasoning_cfg("mechanism_retrieval.max_tool_calls", 20)),
                )
            except Exception as exc:
                logger.warning("[Reasoning] 机制检索器初始化失败，跳过检索: %s", exc)
                self.mechanism_retrieval = False

        self._stats = {
            "total_queries": 0,
            "successful_queries": 0,
            "avg_iterations": 0,
            "total_time": 0.0,
        }

    async def reason(
        self,
        query: str,
        context: Optional[Dict] = None,
        max_iterations: Optional[int] = None,
        on_progress: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """执行完整推理流程。

        返回最终假说、执行结果、迭代历史、总结与自然语言描述。
        ``on_progress`` 是可选的 ``(frac, message)`` 回调，frac 为本次推理的完成比例。
        """
        start_time = datetime.now()
        self._stats["total_queries"] += 1

        max_iter = max_iterations or self.max_iterations

        def _step(frac: float, msg: str) -> None:
            if on_progress is None:
                return
            try:
                on_progress(max(0.0, min(1.0, float(frac))), msg)
            except Exception:  # 进度回调失败不该影响推理
                logger.debug("[Reasoning] 进度回调失败", exc_info=True)

        logger.info(f"[Reasoning] 开始处理: {query}")

        # 分段计时：一次假说生成要花几分钟，不区分段只能凭感觉猜瓶颈；结果随返回值回传。
        timings: Dict[str, float] = {}

        # Step 1: 意图识别
        _step(0.02, "意图识别…")
        _t = time.perf_counter()
        intent = await self.intent_agent.parse_intent(query, context)
        timings["意图识别"] = time.perf_counter() - _t
        _step(0.10, "机制证据检索…")
        observations = intent.get("observations", [])
        constraints = {
            "target_entity_types": intent.get("target_entity_types", []),
            "relation_constraints": intent.get("relation_constraints", []),
            "entity_constraints": intent.get("entity_constraints", []),
            "max_depth": intent.get("max_depth", 2),
            "prefer_hyperedges": intent.get("prefer_hyperedges", True),
        }

        if not observations:
            logger.warning(f"[Reasoning] 未识别到观察实体: {query}")
            return {
                "error": "无法从问题中提取实体",
                "intent": intent,
            }

        # 将观察实体规范化为 KG 中的标准名称，便于后续邻域/匹配
        observations = self.kg.resolve_names(observations)
        logger.info(f"[Reasoning] 观察实体(规范化): {observations}")

        # Step 2 前置：先用**内外两套工具**检索证据。分子层不再靠模型记忆；
        # 检索失败就当没有（流程照常，只是退回纯推断）。
        retrieved_evidence = ""
        self.last_retrieval = {}
        if self.mechanism_retrieval and self.retriever is not None:
            # 观察实体在这一步才知道：内部工具的原文检索范围要靠它们预填
            self.retriever.observation_entities = list(observations or [])
            _t = time.perf_counter()
            self.last_retrieval = await self.retriever.retrieve(
                query, observations, anchors=self._anchors_brief(observations)
            )
            retrieved_evidence = self.last_retrieval.get("evidence_text") or ""
            timings["机制检索"] = time.perf_counter() - _t
            if self.last_retrieval.get("ok"):
                logger.info(
                    "[Reasoning] 机制检索: %d 次工具调用（%s），注入 %d 字符证据，耗时 %.1fs",
                    self.last_retrieval.get("n_tool_calls", 0),
                    ",".join(self.last_retrieval.get("tools_used") or []) or "无",
                    len(retrieved_evidence),
                    timings["机制检索"],
                )
            else:
                logger.warning(
                    "[Reasoning] 机制检索无结果，分子层将依赖模型推断: %s",
                    self.last_retrieval.get("error"),
                )

        # Step 2: 生成初始假说
        _step(0.30, "生成机制解释…")
        _t = time.perf_counter()
        hypothesis = await self.generator.generate_initial(
            query,
            observations,
            constraints=constraints,
            retrieved_evidence=retrieved_evidence,
        )
        timings["回答生成"] = time.perf_counter() - _t
        logger.info(
            f"[Reasoning] 初始假说: {len(hypothesis.binary_relations)} 二元关系, {len(hypothesis.hyperedges)} 超边"
        )

        history = []
        iteration = 0
        # 保留历史上最优的一轮：始终返回它，而不是最后一轮精炼的产物（后者未经评估）。
        best_hypothesis = hypothesis
        best_result: Optional[ExecutionResult] = None
        best_audit: Dict[str, Any] = {}
        best_key: Optional[tuple] = None

        # Step 3: 迭代优化
        while iteration < max_iter:
            iteration += 1
            logger.info(f"[Reasoning] 迭代 {iteration}/{max_iter}")
            _step(
                0.30 + 0.50 * (iteration - 1) / max(1, max_iter),
                f"第 {iteration}/{max_iter} 轮：轨迹审计…",
            )

            # 执行假说（布尔匹配层）：只给锚点覆盖度与置信度做底，不构成指标。
            # 走线程池：这一步是纯 CPU 的图谱匹配，直接 await 同步调用会把事件循环卡住
            # （期间 /api/jobs 轮询与"中止任务"都进不来）；不涉及 LLM 工厂。
            _t = time.perf_counter()
            result = await asyncio.to_thread(self.executor.execute, hypothesis)
            timings["图谱执行_布尔"] = timings.get("图谱执行_布尔", 0.0) + (
                time.perf_counter() - _t
            )

            # 轨迹审计：评估智能体读生成阶段的材料与工具轨迹，判断哪些断言有据、来源为何。
            _t = time.perf_counter()
            material = format_material(
                neighborhood_info=getattr(self.generator, "last_neighborhood_info", None),
                tool_steps=self.last_retrieval.get("steps"),
                # 不另传拼在一起的合并文本：它与工具轨迹是同一批内容却少了工具名，其中
                # "检索总结"还是模型自己的转述，当材料交给审计会变成"模型说过就算有依据"。
                # 执行器刚匹配到的锚点也要给审计看，否则"图谱里有"的断言会被判成无依据。
                graph_matches=(result.supported_assertions or None),
            )
            audit = await audit_hypothesis(self.auditor, hypothesis, material, query=query)
            timings["轨迹审计"] = timings.get("轨迹审计", 0.0) + (time.perf_counter() - _t)

            # 审计失败时 support_rate 是 None：**不能当 0 用**。0 是"审了一条都没依据"，
            # None 是"这次没审出来"，报告里完全不是一回事。
            audit_failed = audit.get("support_rate") is None
            rate = float(audit.get("support_rate") or 0.0)
            if audit_failed:
                logger.warning("[Reasoning] 轨迹审计不可用：%s", audit.get("error"))
                _step(1.0, "评测智能体未返回可解析判定，提前结束")
            else:
                logger.info(
                    "[Reasoning] 断言支持率（轨迹审计）: %.2f%% (%s/%s)，来源 %s",
                    rate * 100,
                    audit.get("n_supported"),
                    audit.get("n_total"),
                    audit.get("source_counts"),
                )

            # 论证是否成立：支持率达标 ≠ 结论推得出来。两者都是停止条件，任一条不满足
            # 就继续迭代（结论推不出来时由 RCA 去补缺的那一侧断言）。
            established = audit.get("conclusion_established")
            argument_ok = established is not False
            history.append(
                {
                    "iteration": iteration,
                    "hypothesis": hypothesis.to_dict(),
                    "assertion_support_rate": rate,
                    "n_assertions": audit.get("n_total", 0),
                    "n_supported": audit.get("n_supported", 0),
                    "source_counts": audit.get("source_counts"),
                    "conclusion_established": established,
                    "missing": audit.get("missing") or [],
                    "audit": audit,
                    "anchor_coverage_rate": result.assertion_support_rate,
                }
            )

            # 排序：支持率达标且论证成立 > 其余；同档里比支持率
            key = _round_key(rate, threshold=self.assertion_threshold, established=argument_ok)
            if best_key is None or (not audit_failed and key > best_key):
                best_key = key
                best_hypothesis = hypothesis
                best_result = result
                best_audit = audit

            # 审计没出结果：迭代下去也是拿同一批材料再问一遍，不如就此打住
            if audit_failed:
                break

            # 停止条件两条：支持率达标 **且** 结论能由这些断言推出；只看支持率会放过
            # "断言都有据、却没有一条支撑结论"的答案。
            if rate >= self.assertion_threshold and argument_ok:
                logger.info(
                    "[Reasoning] 达标！支持率 %.2f%% >= %.2f%%，且结论由断言推出",
                    rate * 100,
                    self.assertion_threshold * 100,
                )
                self._stats["successful_queries"] += 1
                break
            if rate >= self.assertion_threshold and not argument_ok:
                logger.warning(
                    "[Reasoning] 支持率 %.2f%% 达标，但找不出结论：%s（继续迭代）",
                    rate * 100,
                    "；".join(audit.get("missing") or [])[:200] or "审计未给理由",
                )

            if iteration >= max_iter:
                break

            # 本轮没有超过历史最优 → 精炼无收益，提前停止
            if key < best_key:
                logger.warning(
                    "[Reasoning] 本轮未超过历史最优（断言支持率 %.2f%%），提前停止",
                    rate * 100,
                )
                break

            # 把审计里"没有依据"的断言作为诊断反馈给 RCA，让精炼定向修正
            result.diagnoses = as_diagnoses(audit)

            # 根因分析
            _step(
                0.30 + 0.50 * (iteration - 0.4) / max(1, max_iter),
                f"第 {iteration}/{max_iter} 轮：根因分析与精炼…",
            )
            _t = time.perf_counter()
            analysis = await self.rca_agent.analyze(hypothesis, result)
            feedback = self.rca_agent.format_feedback(analysis, result)
            timings["根因分析RCA"] = timings.get("根因分析RCA", 0.0) + (time.perf_counter() - _t)
            logger.info(f"[Reasoning] RCA反馈: {feedback[:200]}...")

            n_refined_b = len(analysis.get("refined_binary") or [])
            n_refined_h = len(analysis.get("refined_hyperedges") or [])
            if n_refined_b or n_refined_h:
                logger.info(
                    f"[Reasoning] RCA 给出结构化修正: "
                    f"{n_refined_b} 条二元关系, {n_refined_h} 条超边"
                )

            # 精炼假说
            try:
                _t = time.perf_counter()
                refined = await self.generator.refine(
                    hypothesis,
                    feedback,
                    constraints=constraints,
                    structured_corrections=analysis,
                    retrieved_evidence=retrieved_evidence,
                )
                timings["回答精炼"] = timings.get("回答精炼", 0.0) + (time.perf_counter() - _t)
                logger.info(
                    f"[Reasoning] 精炼后: {len(refined.binary_relations)} 二元关系, {len(refined.hyperedges)} 超边"
                )
            except Exception as e:
                logger.error(f"[Reasoning] 精炼失败: {e}")
                break

            # 精炼什么都没产出 → 下一轮必定零覆盖，没必要再跑（is_complete 的定义就是
            # "至少有一条二元关系或超边"，见 hypothesis.py）。
            if not refined.is_complete:
                logger.warning("[Reasoning] 精炼结果为空，停止迭代")
                break

            hypothesis = refined

        # 最终总结
        final_hypothesis = best_hypothesis
        if best_result is None:
            best_result = await asyncio.to_thread(self.executor.execute, best_hypothesis)
        final_result = best_result

        # 生成自然语言描述 + 总结。
        _step(0.86, "生成结论与总结…")
        # 两者**互不依赖**（都只读 final_hypothesis / final_result），原先却串行两次完整
        # 生成，光这一步就白等几十秒到一两分钟。改为并发；任一侧失败回落到规则文本。
        _t = time.perf_counter()

        async def _safe(coro, fallback_factory):
            try:
                return await coro
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Reasoning] 文本生成失败，改用规则文本: %s", exc)
                try:
                    return fallback_factory()
                except Exception:  # noqa: BLE001
                    return ""

        nl_description, summary = await asyncio.gather(
            _safe(
                hypothesis_to_nl(final_hypothesis, self.llm_factory),
                lambda: final_hypothesis.to_nl(),
            ),
            _safe(
                summarize_execution(
                    final_hypothesis, final_result, audit=best_audit, llm_factory=self.llm_factory
                ),
                lambda: rule_summary(final_hypothesis, final_result, audit=best_audit),
            ),
        )
        timings["NL与总结（并发）"] = time.perf_counter() - _t

        # Step 4:（可选）贝叶斯惊奇度：先验只看最终断言，后验看完整上下文
        surprise_report: Dict[str, Any] = {"enabled": False}
        if self.surprise:
            _step(0.90, "计算贝叶斯惊奇度（每条断言 2n 次采样）…")
            _t = time.perf_counter()
            surprise_report = await self._compute_surprise(final_hypothesis, query)
            timings["贝叶斯惊奇度"] = time.perf_counter() - _t

        elapsed = (datetime.now() - start_time).total_seconds()
        _step(1.0, "完成")
        self._stats["total_time"] += elapsed
        self._stats["avg_iterations"] = (
            self._stats["avg_iterations"] * (self._stats["total_queries"] - 1) + iteration
        ) / self._stats["total_queries"]

        logger.info(f"[Reasoning] 完成，耗时 {elapsed:.1f}s，迭代 {iteration} 轮")
        # 分段耗时从大到小打一行，瓶颈一眼可见
        if timings:
            logger.info(
                "[Reasoning] 分段耗时: %s",
                ", ".join(
                    f"{k}={v:.1f}s" for k, v in sorted(timings.items(), key=lambda kv: -kv[1])
                ),
            )

        return {
            "hypothesis": final_hypothesis.to_dict(),
            # 概念拆分结果：概念词 + 图谱里查无对应实体的概念。后者本身就是产出
            # （"图谱缺这个分子/过程"），也解释了为什么某些问题锚点会偏少。
            "intent": {
                "concepts": list(intent.get("concepts") or []),
                "concept_gaps": list(intent.get("concept_gaps") or []),
                "observations": list(observations or []),
            },
            "execution_result": {
                "matched_entities": final_result.matched_entities,
                "matched_binary": final_result.matched_binary,
                "matched_hyperedges": final_result.matched_hyperedges,
                # 图谱锚点覆盖度：布尔层能在图上匹配到的比例。不是支持率指标。
                "anchor_coverage_rate": final_result.assertion_support_rate,
                "n_assertions": final_result.n_assertions,
                "n_supported": final_result.n_supported,
                "evidence": final_result.evidence,
            },
            "history": history,
            "summary": summary,
            "nl": nl_description,
            # 断言支持率与依据来源：由轨迹审计给出（表 6 的第一行）
            "audit": best_audit or {"n_total": 0, "n_supported": 0, "support_rate": None},
            # 论证是否成立：支持率达标但结论推不出来时，这里如实记 false + 缺什么
            "argument_established": (best_audit or {}).get("conclusion_established") is not False,
            "argument_missing": (best_audit or {}).get("missing") or [],
            "surprise": surprise_report,
            "mechanism_retrieval": self._retrieval_brief(),
            "generation_external_access": bool(retrieved_evidence),
            "stats": {
                "iterations": iteration,
                "elapsed_seconds": elapsed,
                "timings": {
                    k: round(v, 2) for k, v in sorted(timings.items(), key=lambda kv: -kv[1])
                },
            },
        }

    # ------------------------------------------------------------------
    async def _compute_surprise(
        self,
        hypothesis: Hypothesis,
        query: str,
    ) -> Dict[str, Any]:
        """贝叶斯惊奇度（单一指标，不区分证据来源）。

        先验 = 只给最终断言的 LLM 信念采样；后验 = 给生成时完整上下文的信念采样。
        主指标为按理论上界归一化的均值变化 Δμ，KL 保留为对照。后验材料在这里现组：
        图谱邻域 + 检索智能体的工具轨迹（工具输出里就带着查到的文献/联网原文）。
        """
        try:
            from ..validation.bayesian_surprise import (
                BayesianSurpriseScorer,
                compute_context_surprise,
            )

            # 与轨迹审计同一组断言、同一份材料，否则两个指标在量不同的东西
            statements = hypothesis_statements(hypothesis)
            material = format_material(
                neighborhood_info=getattr(self.generator, "last_neighborhood_info", None),
                tool_steps=self.last_retrieval.get("steps"),
            )
            if not statements:
                return {"enabled": True, "n": 0, "note": "没有可用于惊奇度计算的断言"}

            # 逐轮采样（batch=False）：批处理会把 n 次判断压成同一条，使 k/n 退化成 0 或 1，
            # 分布失去意义。要省成本请调小 surprise_samples。
            scorer = BayesianSurpriseScorer(
                llm_factory=self.llm_factory,
                samples=self.surprise_samples,
                batch=False,
            )
            report = await compute_context_surprise(
                scorer,
                statements,
                material,
                question=query,
                concurrency=self.surprise_concurrency,
            )
            report["enabled"] = True
            report["samples"] = self.surprise_samples
            logger.info(
                "[Reasoning] 惊奇度: n=%s, Δμ=%s",
                report.get("n"),
                report.get("mean_normalized_surprise"),
            )
            return report
        except Exception as exc:
            logger.warning("[Reasoning] 惊奇度计算失败，已跳过: %s", exc)
            return {"enabled": True, "error": str(exc)}

    def _anchors_brief(self, observations: List[str], limit: int = 18) -> str:
        """给检索提示词用的锚点摘要（自有图谱里确实存在的关系）。

        检索器拿它当"起点"：从确实存在的宏观锚点出发找分子层的下文，比让模型凭空猜靠谱。
        """
        lines: List[str] = []
        for name in (observations or [])[:6]:
            if len(lines) >= limit:
                break
            try:
                nb = self.kg.get_neighborhood(name, depth=1)
            except Exception:
                continue
            if not nb:
                continue
            for r in (nb.get("out_relations") or [])[:4]:
                lines.append(f"{r.get('head')} --[{r.get('relation')}]--> {r.get('tail')}")
            for h in (nb.get("hyperedges") or [])[:2]:
                ents = ", ".join((h.get("entities") or [])[:4])
                lines.append(f"({ents}) → {str(h.get('description'))[:80]}")
        return "\n".join(lines[:limit])

    def _retrieval_brief(self) -> Dict[str, Any]:
        """把机制检索的材料原样回传前端。

        文本本身就是带工具名的轨迹，界面要能让人逐条看模型到底读到了什么，所以不节选、
        也不再另拼一份（拼一份只会重复、而且少了工具名）。
        """
        if not self.last_retrieval:
            return {"enabled": False}
        text = self.last_retrieval.get("evidence_text") or ""
        return {
            "enabled": True,
            "ok": bool(self.last_retrieval.get("ok")),
            "n_tool_calls": int(self.last_retrieval.get("n_tool_calls") or 0),
            "tools_used": list(self.last_retrieval.get("tools_used") or []),
            "evidence_chars": len(text),
            "evidence_text": text,
            "budget": self.last_retrieval.get("budget"),
            "budget_exhausted": bool(self.last_retrieval.get("budget_exhausted")),
            "error": self.last_retrieval.get("error"),
        }
