"""
bayesian_surprise.py — 贝叶斯惊奇度（Bayesian Surprise）

方法学来源
----------
Agarwal, Majumder, Adamson, et al. *AutoDiscovery: Open-ended Scientific
Discovery via Bayesian Surprise*. NeurIPS 2025（arXiv:2507.00310v3）。

论文的构造（v1.0 正文口径）
--------------------------
设 θ_H ∈ [0,1] 为"假说 H 成立"的信念概率，建模为 Beta 分布。向 LLM 采样
n 个布尔响应，得到"为真"的频次后：

    P_est(θ_H)       = Beta(1 + k_prior, 1 + n − k_prior)
    P_est(θ_H | V_D) = Beta(1 + k_prior + k_post, 1 + (n − k_prior) + (n − k_post))
    BS(H, V_D)       = D_KL( P(θ_H | V_D) ‖ P(θ_H) )
    BS_shift         = BS  若先验均值与后验均值落在 δ 两侧，否则 0
    S(H, V_D)        = 1[ BS_shift > 0 ]                    （主实验的 MCTS reward）

后验的 α/β 是在先验计数之上**再叠加一轮独立的 n 次证据采样**（总样本量 2 + 2n）。

论文自身的 v1.1 修订（本模块默认采用）
--------------------------------------
1. **5 档分类采样**替代布尔采样（布尔输出空间表达力不足，会系统性高估真信念）：
   definitely false / maybe false / uncertain / maybe true / definitely true
   → 0 / 0.25 / 0.5 / 0.75 / 1.0，作为 pseudo-Bernoulli 计数。
2. **允许弃权** "cannot comment"：区分"证据冲突导致的不确定"与"无知识导致的无知"。
3. **证据权重 w ≥ 0**：加大 w 提高对新证据的敏感度。
4. **用均值变化 Δμ 替代 KL**（论文原话："both sufficient and more interpretable
   to use the change in mean"），因为 Δμ 跨 run 不可比，需按**理论最大可变幅度**
   归一化。归一化上界（论文 §3.1 推导）：

       S := α + β ;  d := min(α, β) ;  c := max(α, β) ;  t := w·N
       Δ(u)        = t(u − d) / (u(u + t)),      u = S + n ∈ [S, S + N]
       u*          = d + sqrt(d(d + t))
       u_opt       = clip(u*, S, S + N)
       Δt_max      = t(u_opt − d) / (u_opt(u_opt + t))

   本模块实现 ``normalized_surprisal = Δμ / Δt_max``（论文只写了"用该上界归一化"，
   未给出显式除法式子，此处按最直接的理解实现）。

与本研究框架的对应关系
----------------------
AutoDiscovery 的 ``V_D`` 是"在数据集 D 上验证假说 H 的可执行程序"；本研究有两个
独立的验证者，正好可以各算一个惊奇度：

- **内部惊奇度**：V = 内部核验智能体（知识超图 + 原文分块）
- **外部惊奇度**：V = 外部核验智能体（BioPortal / Open Targets / … / 联网）

两者之差本身就很有信息量：外部证据带来的位移远大于内部证据，说明该断言主要靠
外部知识"扶正"；反之说明它主要靠本地文献（潜在新发现）。

重要提醒（论文自述的效度局限）
------------------------------
论文实测**惊奇度最高的方向是 supported → unsupported（证伪）**，且明确写道
"surprising the LLM is only a proxy for novelty to humans"（与人类标注相关性 67%）。
因此：
- 高惊奇度 ≈ **信息量大 / 值得关注**，**不等于**"高价值的新发现"；
- 若要找"潜在新发现"，应另用「内部支持 ∧ 外部不支持」这一象限（见
  :func:`novelty_quadrant`），两者互补而非互替。
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import HumanMessage

from ..llm_factory import LLMFactory

logger = logging.getLogger(__name__)

try:  # scipy 用于 Beta 函数与 digamma 的精确计算
    from scipy.special import betaln as _betaln, digamma as _digamma
except Exception:  # pragma: no cover - 兜底：退化为近似实现
    _betaln = None
    _digamma = None


DEFAULT_DELTA = 0.5
#: 先验/后验**各**采样多少次。30 对齐 AutoDiscovery 主实验
#: （原文："we sample n (set to 30 in our main experiments)"）。
#: 注意这是逐轮采样，每个断言的调用数是 2×30=60 次 —— 不是 2 次。
DEFAULT_SAMPLES = 30
DEFAULT_EVIDENCE_WEIGHT = 1.0

#: v1.1 的 5 档分类采样（分值与标签）
CATEGORY_SCORES: Dict[str, float] = {
    "definitely_false": 0.0,
    "maybe_false": 0.25,
    "uncertain": 0.5,
    "maybe_true": 0.75,
    "definitely_true": 1.0,
    "cannot_comment": 0.5,   # 弃权：按 0.5 计入，但单独统计
}

SURPRISE_ELICIT_PROMPT = """Judge whether the statement below is true, using only your own domain
knowledge. Do not retrieve anything and do not assume external evidence.

[statement]
{statement}

Pick the single best option:
- "definitely_false"
- "maybe_false"
- "uncertain"
- "maybe_true"
- "definitely_true"
- "cannot_comment"   the statement is outside your knowledge

Output JSON only: {{"judgment": "option"}}
"""

SURPRISE_UPDATE_PROMPT = """A verifier has judged the statement below on the basis of retrieved
evidence. Give your own updated judgment.

[statement]
{statement}

[evidence retrieved by the verifier]
{evidence}

[verifier judgment] {verdict}

You may keep your earlier judgment or change it because of the evidence. Use only the
evidence given above; do not bring in information that is not listed.

Pick the single best option:
- "definitely_false" / "maybe_false" / "uncertain" / "maybe_true" / "definitely_true" / "cannot_comment"

Output JSON only: {{"judgment": "option"}}
"""


# ======================================================================
# Beta 分布与惊奇度
# ======================================================================

@dataclass
class BetaBelief:
    """一个 Beta 信念分布。"""

    alpha: float = 1.0
    beta: float = 1.0
    n_samples: int = 0
    n_true: float = 0.0
    n_abstain: int = 0
    mode: str = "categorical"

    @property
    def mean(self) -> float:
        total = self.alpha + self.beta
        return self.alpha / total if total > 0 else 0.5

    @property
    def variance(self) -> float:
        total = self.alpha + self.beta
        if total <= 0:
            return 0.0
        return (self.alpha * self.beta) / (total ** 2 * (total + 1))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["mean"] = round(self.mean, 4)
        d["std"] = round(math.sqrt(self.variance), 4)
        return d


@dataclass
class SurpriseResult:
    """一条断言的惊奇度结果。"""

    statement: str = ""
    kind: str = ""
    evidence_source: str = ""          # internal | external
    prior: BetaBelief = field(default_factory=BetaBelief)
    posterior: BetaBelief = field(default_factory=BetaBelief)
    kl: float = 0.0                    # v1.0 口径（对照）
    delta_mean: float = 0.0            # |μ_post − μ_prior|
    delta_max: float = 0.0             # 理论最大可变幅度
    normalized_surprise: float = 0.0   # delta_mean / delta_max（v1.1 主口径）
    surprisal: bool = False            # 是否跨过 δ（v1.0 的二值 reward）
    shifted: bool = False              # 是否发生方向翻转
    direction: str = ""                # towards_support | towards_refute | none
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "statement": self.statement,
            "kind": self.kind,
            "evidence_source": self.evidence_source,
            "prior": self.prior.to_dict(),
            "posterior": self.posterior.to_dict(),
            "kl": round(self.kl, 6),
            "delta_mean": round(self.delta_mean, 6),
            "delta_max": round(self.delta_max, 6),
            "normalized_surprise": round(self.normalized_surprise, 6),
            "surprisal": self.surprisal,
            "shifted": self.shifted,
            "direction": self.direction,
            "error": self.error,
        }


def beta_kl(posterior: BetaBelief, prior: BetaBelief) -> float:
    """KL( posterior ‖ prior )，Beta 分布的闭式解。

    KL(Beta(a1,b1)‖Beta(a0,b0))
      = ln[B(a0,b0)/B(a1,b1)] + (a1−a0)ψ(a1) + (b1−b0)ψ(b1)
        + (a0−a1+b0−b1)ψ(a1+b1)
    """
    a1, b1 = float(posterior.alpha), float(posterior.beta)
    a0, b0 = float(prior.alpha), float(prior.beta)
    if a1 <= 0 or b1 <= 0 or a0 <= 0 or b0 <= 0:
        return 0.0
    if abs(a1 - a0) < 1e-12 and abs(b1 - b0) < 1e-12:
        return 0.0
    if _betaln is None or _digamma is None:  # pragma: no cover
        return 0.0
    try:
        return max(0.0, float(
            (_betaln(a0, b0) - _betaln(a1, b1))
            + (a1 - a0) * _digamma(a1)
            + (b1 - b0) * _digamma(b1)
            + (a0 - a1 + b0 - b1) * _digamma(a1 + b1)
        ))
    except Exception:
        return 0.0


def delta_max(N: int, w: float = DEFAULT_EVIDENCE_WEIGHT,
              alpha: float = 1.0, beta: float = 1.0) -> float:
    """理论上界 Δt_max（论文 §Bayesian Surprise）。

    Prior = Beta(α, β)；S = α+β；d = min(α,β)；c = max(α,β)；t = w·N。
    在可行域 u ∈ [S, S+N] 上最大化 Δ(u) = t(u−d)/(u(u+t))。

    ``N`` 是**单阶段采样次数**（不是两阶段之和）—— ``alpha``/``beta`` 传进来的
    已经是折进先验阶段抽样后的先验信念 ``Beta(1+k_prior, 1+n_prior−k_prior)``，
    再往 N 里加先验阶段的采样数就重复计算了。
    """
    if N <= 0 or w < 0:
        return 0.0
    S = alpha + beta
    d = min(alpha, beta)
    t = w * N
    if t <= 0:
        return 0.0
    u_star = d + math.sqrt(d * (d + t))
    u_opt = min(max(u_star, S), S + N)
    denom = u_opt * (u_opt + t)
    if denom <= 0:
        return 0.0
    return max(0.0, t * (u_opt - d) / denom)


def belief_from_samples(judgments: Sequence[str], prior_counts: Optional[Dict[str, float]] = None,
                        mode: str = "categorical") -> BetaBelief:
    """把一次采样的判定序列折算为 Beta 分布。

    ``prior_counts`` 提供先验阶段的计数（k_true, n），用于构造后验：
        α = 1 + k_prior + k_post
        β = 1 + (n_prior − k_prior) + (n_post − k_post)
    """
    n = len(judgments)
    k = 0.0
    n_abstain = 0
    for j in judgments:
        key = str(j or "").strip().lower()
        if key == "true":
            k += 1.0
        elif key == "false":
            k += 0.0
        elif key in CATEGORY_SCORES:
            k += CATEGORY_SCORES[key]
            if key == "cannot_comment":
                n_abstain += 1
        else:
            k += 0.5   # 无法解析时按"不确定"处理
            n_abstain += 1

    kp = float((prior_counts or {}).get("k", 0.0))
    np_ = int((prior_counts or {}).get("n", 0))
    return BetaBelief(
        alpha=1.0 + kp + k,
        beta=1.0 + (np_ - kp) + (n - k),
        n_samples=n,
        n_true=round(k, 3),
        n_abstain=n_abstain,
        mode=mode,
    )


# ======================================================================
# 采样器
# ======================================================================

class BayesianSurpriseScorer:
    """用一个 LLM 采样先验/后验信念，计算惊奇度。

    参数
    ----
    samples : int
        先验与后验各采样多少次（论文用 30 / 8；本地小模型建议 5）。
    delta : float
        判定阈值 δ，默认 0.5。
    evidence_weight : float
        证据权重 w，影响 Δt_max 的归一化上界，默认 1.0。
    temperature : float
        采样温度，论文用 0.7（温度 0 会让 n 次采样几乎相同，失去分布意义）。
    batch : bool
        True 时把 n 次采样合并成**一次** LLM 调用（要求模型一次给出 n 个独立判断）。

        **默认 False，因为实测批处理会篡改被测量的对象。** 同一断言、同一模型：

        ==============  ==================  ======================
        断言            批处理 n=6          逐次 n=6
        ==============  ==================  ======================
        无争议表述      1 种（全是 true）    1 种（全是 true）
        推测性表述      **1 种**（全 maybe） **2 种**（uncertain×2 + true×4）
        ==============  ==================  ======================

        推测性断言上批处理把分布压成一个点：k/n 直接退化成 0 或 1，
        Beta 分布没有任何采样方差，先验/后验的均值与浓度都被改变
        （上例批处理 α=5.5,β=2.5；逐次 α=6,β=2）。原论文用的是逐轮采样
        （"in each round of sampling …"），上界推导里的 N 也是逐轮样本数。

        真实成本是每个断言 2n 次调用（先验 n + 后验 n），要省钱应当**调小 n**
        或减少断言数，而不是合并调用 —— 后者省下的是钱，赔掉的是这个指标本身。
    """

    def __init__(
        self,
        llm_factory: Optional[LLMFactory] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        samples: int = DEFAULT_SAMPLES,
        delta: float = DEFAULT_DELTA,
        evidence_weight: float = DEFAULT_EVIDENCE_WEIGHT,
        temperature: float = 0.7,
        batch: bool = False,
        max_evidence_chars: int = 2500,
    ):
        self.llm_factory = llm_factory or LLMFactory(provider=provider)
        self.model = model
        self.samples = max(1, int(samples))
        self.delta = float(delta)
        self.evidence_weight = max(0.0, float(evidence_weight))
        self.temperature = float(temperature)
        self.batch = batch
        self.max_evidence_chars = int(max_evidence_chars)

    # ------------------------------------------------------------------
    def _build_llm(self, temperature: Optional[float] = None):
        return self.llm_factory.create(
            model=self.model,
            temperature=self.temperature if temperature is None else temperature,
            max_retries=1,
        )

    @staticmethod
    def _parse_judgment(text: str) -> str:
        """从模型输出里抽出判定词。"""
        raw = str(text or "").strip()
        try:
            from ..reasoning.json_utils import extract_json_object

            data = extract_json_object(raw)
            if isinstance(data, dict):
                for key in ("judgment", "verdict", "choice", "belief", "answer"):
                    if key in data:
                        return str(data[key])
        except Exception:
            pass
        low = raw.lower()
        for cat in ("definitely_false", "maybe_false", "uncertain",
                    "maybe_true", "definitely_true", "cannot_comment"):
            if cat in low:
                return cat
        if "true" in low:
            return "maybe_true"
        if "false" in low:
            return "maybe_false"
        return "uncertain"

    async def _sample_once(self, prompt: str) -> str:
        try:
            llm = self._build_llm()
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            return self._parse_judgment(getattr(resp, "content", resp))
        except Exception as exc:
            logger.debug("[Surprise] 采样失败: %s", exc)
            return "cannot_comment"

    async def _sample_many(self, prompt_template: str, **fmt) -> List[str]:
        """采样 n 次判定。``batch=True`` 时合并为一次调用。"""
        if not self.batch:
            prompt = prompt_template.format(**fmt)
            return list(await asyncio.gather(
                *[self._sample_once(prompt) for _ in range(self.samples)]
            ))

        # 合并调用：要求模型一次给出 n 个独立判断
        batched = (
            prompt_template.format(**fmt)
            + f"\n\nGive {self.samples} independent judgments (do not consult each other). "
              f'Output JSON only: {{"judgments": ["option 1", ..., "option {self.samples}"]}}'
        )
        try:
            llm = self._build_llm()
            resp = await llm.ainvoke([HumanMessage(content=batched)])
            text = str(getattr(resp, "content", resp) or "")
            from ..reasoning.json_utils import extract_json_object

            data = extract_json_object(text) or {}
            items = data.get("judgments") or data.get("samples") or []
            if isinstance(items, list) and len(items) >= self.samples:
                return [self._parse_judgment(i) for i in items][: self.samples]
            # 拿不满 n 条就退回逐次采样。
            # 这里**不能**用最后一条重复补齐：那等于凭空制造"模型反复给出同一判断"
            # 的假证据，会假性放大 Beta 分布的浓度（k/n 被凑成整票）。
            logger.debug(
                "[Surprise] 批量采样只返回 %d/%d 条，退回逐次采样",
                len(items) if isinstance(items, list) else 0, self.samples,
            )
        except Exception as exc:
            logger.debug("[Surprise] 批量采样失败，退回逐次采样: %s", exc)
        # 退化：逐次采样
        prompt = prompt_template.format(**fmt)
        return list(await asyncio.gather(
            *[self._sample_once(prompt) for _ in range(self.samples)]
        ))

    # ------------------------------------------------------------------
    async def score(
        self,
        statement: str,
        evidence_text: str = "",
        verdict: str = "",
        kind: str = "",
        evidence_source: str = "",
        context: str = "",
    ) -> SurpriseResult:
        """计算一条断言在给定证据下的惊奇度。

        Args:
            statement: 断言文本
            evidence_text: 验证者检索到的证据（作为后验阶段呈现的 V_D 结果）
            verdict: 验证者判定（supported / unsupported）
            kind: binary | hyperedge
            evidence_source: internal | external
            context: 可选的额外背景（例如用户问题），先验阶段一并给出
        """
        result = SurpriseResult(statement=statement, kind=kind,
                                evidence_source=evidence_source)
        if not (statement or "").strip():
            result.error = "断言为空"
            return result

        stmt = statement.strip()
        if context:
            stmt = f"{stmt}\n\n[background question] {context[:600]}"

        # 阶段 A：先验（不看证据）
        prior_judgments = await self._sample_many(SURPRISE_ELICIT_PROMPT, statement=stmt)
        prior = belief_from_samples(prior_judgments, mode="prior")

        # 阶段 B：后验（给出证据与判定）
        ev = (evidence_text or "(the verifier retrieved no evidence)")[: self.max_evidence_chars]
        post_judgments = await self._sample_many(
            SURPRISE_UPDATE_PROMPT,
            statement=stmt, evidence=ev, verdict=verdict or "(no judgment given)",
        )
        posterior = belief_from_samples(
            post_judgments,
            prior_counts={"k": prior.n_true, "n": prior.n_samples},
            mode="posterior",
        )

        result.prior = prior
        result.posterior = posterior
        result.kl = beta_kl(posterior, prior)
        result.delta_mean = abs(posterior.mean - prior.mean)
        # N 取**单阶段**采样次数（论文 §Bayesian Surprise：上界由"先验参数、
        # 单阶段采样次数与证据权重"共同决定）。
        #
        # 这里曾经传 prior.n_samples + posterior.n_samples，等于把先验阶段的采样
        # 数算了两遍：prior.alpha/beta 本身已经折进了先验阶段的抽样
        # （alpha = 1 + k_prior），再把它加进 N 会让可行域 u ∈ [S, S+N] 越界。
        # 实测该错误把归一化分母放大约 1.5–1.8 倍，使 normalized_surprise
        # 被系统性压低 24–42%。
        result.delta_max = delta_max(
            posterior.n_samples,
            self.evidence_weight, prior.alpha, prior.beta,
        )
        result.normalized_surprise = (
            min(1.0, result.delta_mean / result.delta_max)
            if result.delta_max > 0 else 0.0
        )

        # v1.0 的二值 surprisal：先验与后验均值落在 δ 两侧
        crossed = ((posterior.mean - self.delta) * (prior.mean - self.delta)) <= 0
        result.shifted = crossed and abs(posterior.mean - prior.mean) > 1e-9
        result.surprisal = bool(result.shifted)
        if posterior.mean > prior.mean + 1e-9:
            result.direction = "towards_support"
        elif posterior.mean < prior.mean - 1e-9:
            result.direction = "towards_refute"
        else:
            result.direction = "none"
        return result

    # ------------------------------------------------------------------
    async def score_verification(
        self,
        statement: str,
        verification: Any,
        kind: str = "",
        evidence_source: str = "internal",
        context: str = "",
    ) -> SurpriseResult:
        """便捷入口：直接用核验智能体的结果作为 V_D。"""
        evidence = getattr(verification, "evidence", None) or []
        lines = []
        for e in evidence[:6]:
            if isinstance(e, dict):
                src = e.get("source") or e.get("label") or ""
                detail = e.get("detail") or e.get("reasoning") or ""
                lines.append(f"· [{src}] {str(detail)[:400]}")
        reasoning = getattr(verification, "reasoning", "") or ""
        if reasoning:
            lines.append(f"- verifier rationale: {reasoning[:400]}")
        return await self.score(
            statement=statement,
            evidence_text="\n".join(lines),
            verdict=str(getattr(verification, "judgment", "") or ""),
            kind=kind or str(getattr(verification, "kind", "") or ""),
            evidence_source=evidence_source,
            context=context,
        )

    async def score_many(
        self,
        items: Sequence[Dict[str, Any]],
        concurrency: int = 2,
    ) -> List[SurpriseResult]:
        """并发计算多条断言的惊奇度。

        ``items`` 元素：``{"statement", "evidence_text", "verdict", "kind",
        "evidence_source", "context"}``
        """
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _one(it: Dict[str, Any]) -> SurpriseResult:
            async with sem:
                return await self.score(
                    statement=it.get("statement", ""),
                    evidence_text=it.get("evidence_text", ""),
                    verdict=it.get("verdict", ""),
                    kind=it.get("kind", ""),
                    evidence_source=it.get("evidence_source", ""),
                    context=it.get("context", ""),
                )

        return list(await asyncio.gather(*[_one(it) for it in items]))

    # ------------------------------------------------------------------
    @staticmethod
    def summarize(results: Sequence[SurpriseResult]) -> Dict[str, Any]:
        """汇总惊奇度（按证据来源分组）。"""
        def _agg(group: Sequence[SurpriseResult]) -> Dict[str, Any]:
            n = len(group)
            if not n:
                return {"n": 0, "mean_normalized_surprise": None,
                        "mean_kl": None, "surprisal_rate": None}
            surprises = [r.normalized_surprise for r in group]
            kls = [r.kl for r in group]
            dirs: Dict[str, int] = {}
            for r in group:
                dirs[r.direction] = dirs.get(r.direction, 0) + 1
            mean_s = sum(surprises) / n
            var = (sum((x - mean_s) ** 2 for x in surprises) / (n - 1)) if n > 1 else 0.0
            return {
                "n": n,
                "mean_normalized_surprise": round(mean_s, 4),
                "std_normalized_surprise": round(math.sqrt(var), 4),
                "max_normalized_surprise": round(max(surprises), 4),
                "mean_kl": round(sum(kls) / n, 4),
                "surprisal_rate": round(sum(1 for r in group if r.surprisal) / n, 4),
                "direction_distribution": dirs,
                "distribution": [round(s, 4) for s in surprises],
            }

        by_source: Dict[str, List[SurpriseResult]] = {}
        for r in results:
            by_source.setdefault(r.evidence_source or "unknown", []).append(r)
        out = {src: _agg(group) for src, group in by_source.items()}
        out["overall"] = _agg(list(results))
        return out


# ======================================================================
# 从核验结果构造惊奇度输入（供推理主流程与评测脚本共用）
# ======================================================================

def _evidence_lines(evidence: Any, reasoning: str = "", limit: int = 4) -> str:
    """把核验者给出的证据整理成一段可读文本（作为 V 的"结果"呈现给模型）。"""
    lines: List[str] = []
    for e in (evidence or [])[:limit]:
        if isinstance(e, dict):
            src = e.get("source") or e.get("label") or ""
            detail = e.get("detail") or e.get("reasoning") or ""
            lines.append(f"- [{src}] {str(detail)[:300]}")
        elif isinstance(e, str):
            lines.append(f"- {e[:300]}")
    if reasoning:
        lines.append(f"- verifier rationale: {str(reasoning)[:300]}")
    return "\n".join(lines)


def build_surprise_items(
    supported_assertions: Sequence[Dict[str, Any]] = (),
    unsupported_assertions: Sequence[Dict[str, Any]] = (),
    external_items: Sequence[Dict[str, Any]] = (),
    query: str = "",
    max_assertions: int = 6,
) -> Dict[str, List[Dict[str, Any]]]:
    """把内部/外部核验结果整理成 :meth:`BayesianSurpriseScorer.score_many` 的输入。

    - ``internal``：来自内部核验智能体（知识超图 + 原文分块）的逐条判定与证据
    - ``external``：来自外部核验智能体（外部知识库 + 联网）的逐条判定与证据

    两侧各取前 ``max_assertions`` 条，以控制 2n 次采样的成本。
    """
    internal: List[Dict[str, Any]] = []
    seen = 0
    for group in (supported_assertions, unsupported_assertions):
        for a in (group or []):
            if seen >= max_assertions:
                break
            agent = a.get("agent") or {}
            if not agent:
                continue
            internal.append({
                "statement": a.get("statement", ""),
                "evidence_text": _evidence_lines(agent.get("evidence"),
                                                 agent.get("reasoning", "")),
                "verdict": agent.get("judgment", ""),
                "kind": a.get("kind", ""),
                "evidence_source": "internal",
                "context": query,
            })
            seen += 1

    external: List[Dict[str, Any]] = []
    for it in (external_items or [])[:max_assertions]:
        if not isinstance(it, dict):
            continue
        external.append({
            "statement": it.get("statement", ""),
            "evidence_text": _evidence_lines(it.get("evidence"), it.get("reasoning", "")),
            "verdict": it.get("judgment", ""),
            "kind": it.get("kind", ""),
            "evidence_source": "external",
            "context": query,
        })
    return {"internal": internal, "external": external}


async def compute_surprise(
    scorer: "BayesianSurpriseScorer",
    items: Dict[str, List[Dict[str, Any]]],
    concurrency: int = 2,
) -> Dict[str, Any]:
    """对 :func:`build_surprise_items` 的输出逐组打分并汇总。"""
    out: Dict[str, Any] = {}
    for key, group in items.items():
        label = f"{key}_surprise"
        if not group:
            out[label] = {
                "n": 0,
                "mean_normalized_surprise": None,
                "note": f"没有可用的{key}核验结果（该侧核验未启用，或没有产生证据）",
            }
            continue
        results = await scorer.score_many(group, concurrency=concurrency)
        summary = dict(BayesianSurpriseScorer.summarize(results).get("overall") or {})
        summary["items"] = [r.to_dict() for r in results][:40]
        out[label] = summary
    return out


# ======================================================================
# 新颖性象限（与惊奇度互补）
# ======================================================================

def novelty_quadrant(internal_supported: bool, external_supported: bool) -> str:
    """把一条断言按内外支持情况分到四个象限。

    这是对"新颖性"的直接刻画，不需要额外的概率模型，与惊奇度互补：

    ==================  ==================  ====================================
    内部支持            外部支持            含义
    ==================  ==================  ====================================
    ✅                  ❌                  **potential_novel**：本地文献支持、
                                            外部知识库未见 —— 潜在新发现
    ✅                  ✅                  known：本地与外部一致认可
    ❌                  ✅                  externally_only：KG 漏了，外部有
    ❌                  ❌                  unsupported：两边都没有支持
    ==================  ==================  ====================================
    """
    if internal_supported and not external_supported:
        return "potential_novel"
    if internal_supported and external_supported:
        return "known"
    if external_supported and not internal_supported:
        return "externally_only"
    return "unsupported"


__all__ = [
    "BetaBelief",
    "SurpriseResult",
    "BayesianSurpriseScorer",
    "beta_kl",
    "delta_max",
    "belief_from_samples",
    "build_surprise_items",
    "compute_surprise",
    "novelty_quadrant",
    "CATEGORY_SCORES",
    "SURPRISE_ELICIT_PROMPT",
    "SURPRISE_UPDATE_PROMPT",
    "DEFAULT_DELTA",
    "DEFAULT_SAMPLES",
]
