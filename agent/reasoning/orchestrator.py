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
from .hypothesis import EVIDENCE_KNOWN, LAYERS, Hypothesis
from .action_to_nl import hypothesis_to_nl, rule_summary, summarize_execution
from .validation_agent import HypothesisValidationAgent

logger = logging.getLogger(__name__)


def _reasoning_cfg(path: str, default: Any) -> Any:
    """读 config/pipeline.yaml 的 ``reasoning.*`` 默认值。

    调用方显式传参时以调用方为准（传 ``None`` 才走这里）——
    这样 Web 表单/CLI 的开关始终是权威，配置文件只是部署级的兜底默认。
    """
    try:
        from ..config import get_config

        val = get_config().get_nested(f"reasoning.{path}")
        return default if val is None else val
    except Exception:  # noqa: BLE001 - 配置缺失不该影响推理
        return default


def _mech_score(hypothesis: Hypothesis) -> tuple:
    """机制链条的"刨根问底"程度：深度 → 步数 → 可核验步数。

    **这不是对外指标**，只用于在同样达标的几轮里挑更好的一轮。
    """
    if hypothesis is None or not hypothesis.mechanism_steps:
        return (-1, 0, 0)
    deepest = hypothesis.deepest_layer
    depth = LAYERS.index(deepest) if deepest in LAYERS else -1
    known = sum(1 for s in hypothesis.mechanism_steps
                if s.evidence_state == EVIDENCE_KNOWN)
    return (depth, len(hypothesis.mechanism_steps), known)


def _outranks(candidate: ExecutionResult, current: ExecutionResult,
              threshold: float = 0.6) -> bool:
    """挑选历史最优轮次。

    优先级（**不新增任何对外指标**，只改挑选规则）：

    1. 内部断言支持率**是否达标** —— 可靠性门槛。一边达标一边不达标时，达标的赢。
    2. 两边都达标时，比**机制链条的深度**（是否下探到 cellular/molecular），
       再比步数与可核验步数。
    3. 其余情况退回旧规则：内部断言支持率 → 置信度。

    为什么必须改：原来只按 `支持率 → 置信度` 排。而"复述 KG 里已有的关系"能轻松
    拿到 100% 支持率，于是迭代会**系统性地淘汰深层假说、留下最保守的那个** ——
    真实事故里模型的总结自己写着"未被直接超边支持的具体观测实体**已被移除**，
    仅保留了核心概念间的可靠关联"。深度不是被提示词限制的，是被这个排序剪掉的。
    """
    c_ok = candidate.assertion_support_rate >= threshold
    k_ok = current.assertion_support_rate >= threshold
    if c_ok != k_ok:
        return c_ok
    if c_ok:
        c_mech, k_mech = _mech_score(candidate.hypothesis), _mech_score(current.hypothesis)
        if c_mech != k_mech:
            return c_mech > k_mech
    return (
        candidate.assertion_support_rate, candidate.confidence
    ) > (
        current.assertion_support_rate, current.confidence
    )


class ReasoningOrchestrator:
    """
    推理编排器
    完整流程：意图识别 → 假说生成 → 执行 → 根因分析 → 迭代优化
              →（可选）外部断言核验
    """

    def __init__(
        self,
        llm_factory: LLMFactory,
        kg_data: Dict,
        max_iterations: int = 3,
        assertion_threshold: float = 0.6,
        external_validation: bool = False,
        validation_sources: Optional[List[Any]] = None,
        external_verifier: Optional[Any] = None,
        internal_verification: bool = False,
        internal_verifier: Optional[Any] = None,
        chunk_store: Optional[Any] = None,
        internal_concurrency: int = 3,
        surprise: bool = False,
        surprise_samples: int = 30,
        surprise_concurrency: int = 2,
        mechanism_retrieval: Optional[bool] = None,
        mechanism_retrieval_tool_calls: Optional[int] = None,
        mechanism_retrieval_web_search: Optional[bool] = None,
    ):
        self.llm_factory = llm_factory
        self.max_iterations = max_iterations
        self.assertion_threshold = assertion_threshold
        self.kg = KGInterface(kg_data, llm_factory=llm_factory)
        # 初始化各组件
        self.intent_agent = IntentAgent(llm_factory, self.kg)
        self.generator = HypothesisGenerator(llm_factory, self.kg)
        self.executor = HypothesisExecutor(self.kg)
        self.rca_agent = RootCauseAnalysisAgent(llm_factory, self.kg)

        # 内部断言核验（ReAct 智能体 + 知识超图/原文分块工具）
        # 内部核验汇总
        self.internal_verification = internal_verification
        self.internal_concurrency = max(1, int(internal_concurrency))
        self._chunk_store = chunk_store
        self.internal_verifier = internal_verifier
        # 贝叶斯惊奇度（默认关闭：每断言 2n 次 LLM 采样，成本明显）
        self.surprise = bool(surprise)
        self.surprise_samples = max(1, int(surprise_samples))
        self.surprise_concurrency = max(1, int(surprise_concurrency))
        if self.internal_verification and self.internal_verifier is None:
            try:
                from .chunk_store import ChunkStore
                from .internal_verifier import InternalAssertionVerifier

                self.internal_verifier = InternalAssertionVerifier(
                    kg=self.kg,
                    llm_factory=llm_factory,
                    chunk_store=chunk_store or ChunkStore(),
                )
            except Exception as exc:
                logger.warning("[Reasoning] 内部核验智能体初始化失败，退回布尔匹配: %s", exc)
                self.internal_verification = False

        # 外部断言核验（ReAct 智能体 + 外部知识库工具；默认关闭）
        self.external_validation = external_validation
        self.validation_agent = HypothesisValidationAgent(
            llm_factory=llm_factory,
            sources=validation_sources,
            verifier=external_verifier,
            enabled=external_validation,
        )

        # 分子机制证据检索：**生成假说之前**先用与核验者相同的工具查一遍。
        # 自有图谱宏观锚点足、分子层常空（实测甲基化机器 DNMT/TET/5mC/CpG 全为 0），
        # 不检索的话模型只能凭记忆，输出 ``DN``/``OB`` 这类自造缩写甚至错误内容。
        self.mechanism_retrieval = bool(
            _reasoning_cfg("mechanism_retrieval.enabled", False)
            if mechanism_retrieval is None else mechanism_retrieval
        )
        self.retriever = None
        self.last_retrieval: Dict[str, Any] = {}
        if self.mechanism_retrieval:
            try:
                from .mechanism_retrieval import MechanismEvidenceRetriever

                self.retriever = MechanismEvidenceRetriever(
                    llm_factory=llm_factory,
                    sources=validation_sources,
                    entity_types=None,
                    # 内外两套工具都给它（我们自己图谱 + 外部库），
                    # 这样它能在图谱里先走、断掉的地方再去外部补。
                    kg=self.kg,
                    chunk_store=chunk_store or (self.internal_verifier._tools_owner.chunks
                                                if self.internal_verifier is not None else None),
                    enable_web_search=bool(
                        _reasoning_cfg("mechanism_retrieval.web_search", True)
                        if mechanism_retrieval_web_search is None
                        else mechanism_retrieval_web_search
                    ),
                    max_tool_calls=int(
                        _reasoning_cfg("mechanism_retrieval.tool_calls", 8)
                        if mechanism_retrieval_tool_calls is None
                        else mechanism_retrieval_tool_calls
                    ),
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
    ) -> Dict[str, Any]:
        """
        执行完整推理流程
        Args:
            query: 用户问题
            context: 上下文信息
            max_iterations: 最大迭代次数（覆盖默认）
        Returns:
            {
                "hypothesis": 最终假说,
                "execution_result": 执行结果,
                "history": 迭代历史,
                "summary": 总结,
                "nl": 自然语言描述,
            }
        """
        start_time = datetime.now()
        self._stats["total_queries"] += 1

        max_iter = max_iterations or self.max_iterations

        logger.info(f"[Reasoning] 开始处理: {query}")

        # 分段计时：一次假说生成要花几分钟，不区分段就只能凭感觉猜瓶颈在哪。
        # 结果随返回值一起回传，便于事后统计（而不是只能翻日志）。
        timings: Dict[str, float] = {}

        # Step 1: 意图识别
        _t = time.perf_counter()
        intent = await self.intent_agent.parse_intent(query, context)
        timings["意图识别"] = time.perf_counter() - _t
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

        # Step 2 前置：先用**内外两套工具**检索证据（我们自己图谱 + 外部库）。
        # 分子层不再靠模型记忆；检索失败就当没有（流程照常，只是退回纯推断）。
        retrieved_evidence = ""
        self.last_retrieval = {}
        if self.mechanism_retrieval and self.retriever is not None:
            # 观察实体在这一步才知道：内部工具的原文检索范围要靠它们预填
            self.retriever.observation_entities = list(observations or [])
            _t = time.perf_counter()
            self.last_retrieval = await self.retriever.retrieve(
                query, observations, anchors=self._anchors_brief(observations))
            retrieved_evidence = self.last_retrieval.get("evidence_text") or ""
            timings["机制检索"] = time.perf_counter() - _t
            if self.last_retrieval.get("ok"):
                logger.info("[Reasoning] 机制检索: %d 次工具调用（%s），注入 %d 字符证据，耗时 %.1fs",
                            self.last_retrieval.get("n_tool_calls", 0),
                            ",".join(self.last_retrieval.get("tools_used") or []) or "无",
                            len(retrieved_evidence), timings["机制检索"])
            else:
                logger.warning("[Reasoning] 机制检索无结果，分子层将依赖模型推断: %s",
                               self.last_retrieval.get("error"))

        # Step 2: 生成初始假说
        _t = time.perf_counter()
        hypothesis = await self.generator.generate_initial(
            query, observations, constraints=constraints,
            retrieved_evidence=retrieved_evidence,
        )
        timings["初始假说生成"] = time.perf_counter() - _t
        logger.info(f"[Reasoning] 初始假说: {len(hypothesis.binary_relations)} 二元关系, {len(hypothesis.hyperedges)} 超边")

        history = []
        iteration = 0
        # 保留历史上最优的一轮：始终返回它，而不是最后一轮精炼的产物。
        # 最后一轮精炼出来的假说没有经过 execute，若直接返回会给出未经评估的指标。
        best_hypothesis = hypothesis
        best_result: Optional[ExecutionResult] = None

        # Step 3: 迭代优化
        while iteration < max_iter:
            iteration += 1
            logger.info(f"[Reasoning] 迭代 {iteration}/{max_iter}")

            # 执行假说（布尔匹配层）
            _t = time.perf_counter()
            result = self.executor.execute(hypothesis)
            timings["图谱执行_布尔"] = timings.get("图谱执行_布尔", 0.0) + (
                time.perf_counter() - _t)

            # 智能体核验层：对模糊命中的断言与全部超边逐条复核
            if self.internal_verification and self.internal_verifier is not None:
                # 让核验者知道观察实体，便于用观察实体的来源文件预填原文检索范围
                try:
                    self.internal_verifier._tools_owner.observation_entities = list(
                        hypothesis.observations
                    )
                except Exception:
                    pass
                _t = time.perf_counter()
                result = await self.executor.evaluate_with_agent(
                    hypothesis, result, self.internal_verifier,
                    concurrency=self.internal_concurrency,
                )
                timings["内部核验智能体"] = timings.get("内部核验智能体", 0.0) + (
                    time.perf_counter() - _t)

            logger.info(
                "[Reasoning] 内部断言支持率: %.2f%% (%d/%d)%s",
                result.assertion_support_rate * 100,
                result.n_supported,
                result.n_assertions,
                "  [智能体核验]" if result.internal_verification.get("enabled") else "",
            )

            # 记录历史
            history.append({
                "iteration": iteration,
                "hypothesis": hypothesis.to_dict(),
                "assertion_support_rate": result.assertion_support_rate,
                "n_assertions": result.n_assertions,
                "n_supported": result.n_supported,
                "confidence": result.confidence,
                "internal_verification": result.internal_verification,
                "diagnoses": result.diagnoses,
            })

            improved = best_result is None or _outranks(
                result, best_result, threshold=self.assertion_threshold)
            if improved:
                best_hypothesis = hypothesis
                best_result = result

            # 检查是否达标（内部断言支持率）
            if result.assertion_support_rate >= self.assertion_threshold:
                logger.info(
                    "[Reasoning] 达标！内部断言支持率 %.2f%% >= %.2f%%",
                    result.assertion_support_rate * 100,
                    self.assertion_threshold * 100,
                )
                self._stats["successful_queries"] += 1
                break

            if iteration >= max_iter:
                break

            # 本轮没有超过历史最优 → 精炼无收益，提前停止
            if not improved:
                logger.warning(
                    "[Reasoning] 本轮未超过历史最优（内部断言支持率 %.2f%%），提前停止",
                    (best_result.assertion_support_rate if best_result else 0.0) * 100,
                )
                break

            # 根因分析
            # [FIX] 改用 analyze + format_feedback，把结构化修正一并取出并
            # 通过 structured_corrections 传给 refine，让精炼阶段定向修正，
            # 而不是仅凭诊断文本完全重新生成。
            _t = time.perf_counter()
            analysis = await self.rca_agent.analyze(hypothesis, result)
            feedback = self.rca_agent.format_feedback(analysis, result)
            timings["根因分析RCA"] = timings.get("根因分析RCA", 0.0) + (
                time.perf_counter() - _t)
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
                    structured_corrections=analysis,   # [FIX] 传入结构化修正
                    retrieved_evidence=retrieved_evidence,
                )
                timings["假说精炼"] = timings.get("假说精炼", 0.0) + (
                    time.perf_counter() - _t)
                logger.info(f"[Reasoning] 精炼后: {len(refined.binary_relations)} 二元关系, {len(refined.hyperedges)} 超边")
            except Exception as e:
                logger.error(f"[Reasoning] 精炼失败: {e}")
                break

            # 精炼什么都没产出 → 下一轮必定零覆盖，没必要再跑。
            # 注意这里判的是 is_complete（**含机制链条**）：只盯着二元/超边的话，
            # 一轮"锚点空了但机制链条很完整"的精炼会被误判成空结果直接掐断迭代 ——
            # 那正是把深度剪掉的另一处。
            if not refined.is_complete:
                logger.warning("[Reasoning] 精炼结果为空，停止迭代")
                break
            if not (refined.binary_relations or refined.hyperedges):
                logger.info("[Reasoning] 精炼只产出机制链条（无锚点），继续迭代")

            hypothesis = refined

        # 最终总结
        final_hypothesis = best_hypothesis
        if best_result is None:
            best_result = self.executor.execute(best_hypothesis)
        final_result = best_result

        # 生成自然语言描述 + 总结。
        # 两者**互不依赖**（都只读 final_hypothesis / final_result），原先却是串行两次
        # 完整生成：9B 约 30 tok/s，每段散文上千 token，光这一步就白等几十秒到一两分钟。
        # 改为并发发起；任一侧失败则回落到各自的规则文本（不抛异常、不阻断返回）。
        _t = time.perf_counter()

        async def _safe(coro, fallback_factory):
            try:
                return await coro
            except Exception as exc:  # noqa: BLE001 - 散文生成失败不该毁掉整个结果
                logger.warning("[Reasoning] 文本生成失败，改用规则文本: %s", exc)
                try:
                    return fallback_factory()
                except Exception:  # noqa: BLE001
                    return ""

        nl_description, summary = await asyncio.gather(
            _safe(hypothesis_to_nl(final_hypothesis, self.llm_factory),
                  lambda: final_hypothesis.to_nl()),
            _safe(summarize_execution(final_hypothesis, final_result, self.llm_factory),
                  lambda: rule_summary(final_hypothesis, final_result)),
        )
        timings["NL与总结（并发）"] = time.perf_counter() - _t

        # Step 4:（可选）外部断言核验 —— 给出独立于本 KG 的外部断言支持率
        validation_report: Dict[str, Any] = {"enabled": False}
        if self.external_validation:
            entity_types = self._entity_type_map(final_hypothesis)
            _t = time.perf_counter()
            validation_report = await self.validation_agent.validate(
                final_hypothesis,
                target=query[:60],
                entity_types=entity_types,
            )
            timings["外部断言核验"] = time.perf_counter() - _t
            if validation_report.get("enabled"):
                logger.info(
                    "[Reasoning] 外部断言核验: 外部断言支持率=%.1f%% (%d/%d)",
                    (validation_report.get("external_assertion_support_rate") or 0.0) * 100,
                    validation_report.get("n_supported", 0),
                    validation_report.get("n_assertions", 0),
                )

        # Step 5:（可选）贝叶斯惊奇度 —— 内部证据与外部证据各算一个
        surprise_report: Dict[str, Any] = {"enabled": False}
        if self.surprise:
            _t = time.perf_counter()
            surprise_report = await self._compute_surprise(
                final_hypothesis, final_result, validation_report, query
            )
            timings["贝叶斯惊奇度"] = time.perf_counter() - _t

        elapsed = (datetime.now() - start_time).total_seconds()
        self._stats["total_time"] += elapsed
        self._stats["avg_iterations"] = (
            (self._stats["avg_iterations"] * (self._stats["total_queries"] - 1) + iteration)
            / self._stats["total_queries"]
        )

        logger.info(f"[Reasoning] 完成，耗时 {elapsed:.1f}s，迭代 {iteration} 轮")
        # 分段耗时按从大到小打一行，瓶颈一眼可见（不必翻日志逐行算）
        if timings:
            logger.info("[Reasoning] 分段耗时: %s",
                        ", ".join(f"{k}={v:.1f}s" for k, v in
                                  sorted(timings.items(), key=lambda kv: -kv[1])))

        return {
            "hypothesis": final_hypothesis.to_dict(),
            # 意图识别的概念拆分结果：概念词 + 图谱里查无对应实体的概念。
            # 后者本身就是有价值的产出（"图谱缺这个分子/过程"），也解释了
            # 为什么某些问题锚点会偏少。
            "intent": {
                "concepts": list(intent.get("concepts") or []),
                "concept_gaps": list(intent.get("concept_gaps") or []),
                "observations": list(observations or []),
            },
            "execution_result": {
                "matched_entities": final_result.matched_entities,
                "matched_binary": final_result.matched_binary,
                "matched_hyperedges": final_result.matched_hyperedges,
                "confidence": final_result.confidence,
                "assertion_support_rate": final_result.assertion_support_rate,
                "n_assertions": final_result.n_assertions,
                "n_supported": final_result.n_supported,
                "supported_assertions": final_result.supported_assertions,
                "unsupported_assertions": final_result.unsupported_assertions,
                "internal_verification": final_result.internal_verification,
                "diagnoses": final_result.diagnoses,
                "evidence": final_result.evidence,
            },
            "history": history,
            "summary": summary,
            "nl": nl_description,
            "external_validation": validation_report,
            "surprise": surprise_report,
            "mechanism_retrieval": self._retrieval_brief(),
            # 生成侧的开卷程度：生成假说时是否真的看到过外部证据。
            # 必须随结果记录：开了机制检索（生成前先查外部）之后，
            # "外部断言支持率"就不再是对生成的**独立**检验 —— 核验者可能在复核
            # 生成时读过的同一批材料（框架已默认关闭预取，但生成侧的检索仍会
            # 把同一批来源带进假说）。表 6 必须按这个标志分开报或明确注明。
            "generation_external_access": bool(retrieved_evidence),
            "stats": {
                "iterations": iteration,
                "elapsed_seconds": elapsed,
                "timings": {k: round(v, 2) for k, v in
                            sorted(timings.items(), key=lambda kv: -kv[1])},
            },
        }

    # ------------------------------------------------------------------
    async def _compute_surprise(
        self,
        hypothesis: Hypothesis,
        final_result: ExecutionResult,
        validation_report: Dict[str, Any],
        query: str,
    ) -> Dict[str, Any]:
        """计算贝叶斯惊奇度（内部证据 / 外部证据各一个）。

        先验 = 只看断言的 LLM 信念采样；后验 = 看到核验者证据后的信念采样。
        主指标为按理论上界归一化的均值变化 Δμ，同时保留 KL 为对照。
        """
        try:
            from ..validation.bayesian_surprise import (
                BayesianSurpriseScorer, build_surprise_items, compute_surprise,
            )

            items = build_surprise_items(
                supported_assertions=final_result.supported_assertions,
                unsupported_assertions=final_result.unsupported_assertions,
                external_items=(validation_report.get("items") or []),
                query=query,
            )
            if not items["internal"] and not items["external"]:
                return {
                    "enabled": True,
                    "note": "没有可用于惊奇度计算的核验结果"
                            "（请先启用内部核验或外部核验）",
                    "internal_surprise": {"n": 0},
                    "external_surprise": {"n": 0},
                }

            # 逐轮采样（batch=False）。批处理会把 n 次判断压成同一条，
            # 使 k/n 退化成 0 或 1，分布失去意义。要省成本请调小 surprise_samples。
            scorer = BayesianSurpriseScorer(
                llm_factory=self.llm_factory, samples=self.surprise_samples,
                batch=False,
            )
            report = await compute_surprise(
                scorer, items, concurrency=self.surprise_concurrency
            )
            report["enabled"] = True
            report["samples"] = self.surprise_samples
            logger.info(
                "[Reasoning] 惊奇度: 内部 Δμ=%s, 外部 Δμ=%s",
                (report.get("internal_surprise") or {}).get("mean_normalized_surprise"),
                (report.get("external_surprise") or {}).get("mean_normalized_surprise"),
            )
            return report
        except Exception as exc:
            logger.warning("[Reasoning] 惊奇度计算失败，已跳过: %s", exc)
            return {"enabled": True, "error": str(exc)}

    def _anchors_brief(self, observations: List[str], limit: int = 18) -> str:
        """给检索提示词用的锚点摘要（哪些关系是自有图谱里确实存在的）。

        检索器拿它当"起点"：从确实存在的宏观锚点出发去找分子层的下文，
        比让模型凭空猜一个起点靠谱得多。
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

    def _retrieval_brief(self, excerpt: int = 1200) -> Dict[str, Any]:
        """把机制检索结果压成可回传前端的摘要。

        原始证据文本动辄上万字符，直接塞进 reason 结果会把任务存档和前端一起撑爆。
        这里只回传元信息 + 一节摘录（足以在界面上说明"检索确实做了、查到了什么"）。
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
            "evidence_excerpt": text[:excerpt],
            "error": self.last_retrieval.get("error"),
        }

    def _entity_type_map(self, hypothesis: Hypothesis) -> Dict[str, str]:
        """从 KG 中取假说涉及实体的类型，供外部数据源选择本体域。"""
        out: Dict[str, str] = {}
        for name in hypothesis.all_entities:
            ent = self.kg.get_entity(name)
            if ent and ent.get("type"):
                out[name] = ent["type"]
        return out