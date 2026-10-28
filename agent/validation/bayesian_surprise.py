"""bayesian_surprise.py — 贝叶斯惊奇度（Bayesian Surprise）。

方法学：Agarwal et al., AutoDiscovery（NeurIPS 2025, arXiv:2507.00310v3）的 v1.1 口径：
5 档分类采样、允许 ``cannot_comment`` 弃权、证据权重 w ≥ 0；主指标为
``normalized_surprise = Δμ / Δt_max``（上界见 :func:`delta_max`），``kl`` 与 ``surprisal`` 是 v1.0 对照。

效度局限（论文自述）：高惊奇度只等于**信息量大**，不等于高价值发现。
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
#: 先验/后验**各**采样多少次，对齐 AutoDiscovery 主实验（原文 "n set to 30"）。
#: 逐轮采样，故每个断言 2×30=60 次调用。
DEFAULT_SAMPLES = 30
DEFAULT_EVIDENCE_WEIGHT = 1.0

#: v1.1 的 5 档分类采样（分值与标签）
CATEGORY_SCORES: Dict[str, float] = {
    "definitely_false": 0.0,
    "maybe_false": 0.25,
    "uncertain": 0.5,
    "maybe_true": 0.75,
    "definitely_true": 1.0,
    "cannot_comment": 0.5,  # 弃权：按 0.5 计入，但单独统计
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

SURPRISE_CONTEXT_PROMPT = """A generating agent answered the research question below. Before
answering it gathered the material shown. Judge whether the statement holds, now that you have
seen that material.

[statement]
{statement}

[material the generator had]
{evidence}

You may keep your earlier judgment or revise it in the light of the material. Use only the
material given above; do not bring in anything else.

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
        return (self.alpha * self.beta) / (total**2 * (total + 1))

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
    prior: BetaBelief = field(default_factory=BetaBelief)
    posterior: BetaBelief = field(default_factory=BetaBelief)
    kl: float = 0.0  # v1.0 口径（对照）
    delta_mean: float = 0.0  # |μ_post − μ_prior|
    delta_max: float = 0.0  # 理论最大可变幅度
    normalized_surprise: float = 0.0  # delta_mean / delta_max（v1.1 主口径）
    surprisal: bool = False  # 是否跨过 δ（v1.0 的二值 reward）
    shifted: bool = False  # 是否发生方向翻转
    direction: str = ""  # towards_support | towards_refute | none
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "statement": self.statement,
            "kind": self.kind,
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

    KL(Beta(a1,b1)‖Beta(a0,b0)) = ln[B(a0,b0)/B(a1,b1)] + (a1−a0)ψ(a1)
      + (b1−b0)ψ(b1) + (a0−a1+b0−b1)ψ(a1+b1)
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
        return max(
            0.0,
            float(
                (_betaln(a0, b0) - _betaln(a1, b1))
                + (a1 - a0) * _digamma(a1)
                + (b1 - b0) * _digamma(b1)
                + (a0 - a1 + b0 - b1) * _digamma(a1 + b1)
            ),
        )
    except Exception:
        return 0.0


def delta_max(
    N: int, w: float = DEFAULT_EVIDENCE_WEIGHT, alpha: float = 1.0, beta: float = 1.0
) -> float:
    """理论上界 Δt_max（论文 §Bayesian Surprise）。

    S = α+β；d = min(α,β)；t = w·N；在可行域 u ∈ [S, S+N] 上最大化
    Δ(u) = t(u−d)/(u(u+t))。

    ``N`` 是**单阶段采样次数**：``alpha``/``beta`` 已折进先验阶段抽样，再加就重复计算。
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


def belief_from_samples(
    judgments: Sequence[str],
    prior_counts: Optional[Dict[str, float]] = None,
    mode: str = "categorical",
) -> BetaBelief:
    """把一次采样的判定序列折算为 Beta 分布。

    ``prior_counts`` 是先验阶段的 (k, n)，用于构造后验：
    α = 1 + k_prior + k_post，β = 1 + (n_prior−k_prior) + (n_post−k_post)。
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
            k += 0.5  # 无法解析时按"不确定"处理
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
    """用 LLM 采样先验/后验信念计算惊奇度。``temperature`` 用论文的 0.7（温度 0 会让 n
    次采样几乎相同，失去分布意义）。

    ``batch=True`` 会**篡改被测量的对象**：同模型同断言下，推测性表述的批处理只产出 1 种
    判定（k/n 退化成 0 或 1，Beta 分布无采样方差），逐次采样才有 2 种。论文用逐轮采样，
    上界推导里的 N 也是逐轮样本数。真实成本是每个断言 2n 次调用，要省钱应调小 n 或减少
    断言数，而不是合并调用。
    """

    def __init__(
        self,
        llm_factory: Optional[LLMFactory] = None,
        endpoint: Optional[Any] = None,
        model: Optional[str] = None,
        samples: int = DEFAULT_SAMPLES,
        delta: float = DEFAULT_DELTA,
        evidence_weight: float = DEFAULT_EVIDENCE_WEIGHT,
        temperature: float = 0.7,
        batch: bool = False,
        max_evidence_chars: int = 2500,
        max_tokens: Optional[int] = None,
    ):
        self.llm_factory = llm_factory or LLMFactory(endpoint=endpoint)
        self.model = model
        self.samples = max(1, int(samples))
        self.delta = float(delta)
        self.evidence_weight = max(0.0, float(evidence_weight))
        self.temperature = float(temperature)
        self.batch = batch
        self.max_evidence_chars = int(max_evidence_chars)
        #: 完成 token 上限。**推理型模型必须给**：不给的话 token 会全部消耗在
        #: reasoning 上、content 返回空，判定被读成 "cannot_comment"，
        #: 惊奇度于是静默变成 0（不是"算出 0"，是"没算出来"）。
        self.max_tokens = max_tokens

    # ------------------------------------------------------------------
    def _build_llm(self, temperature: Optional[float] = None):
        return self.llm_factory.create(
            model=self.model,
            temperature=self.temperature if temperature is None else temperature,
            max_retries=1,
            max_tokens=self.max_tokens,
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
        for cat in (
            "definitely_false",
            "maybe_false",
            "uncertain",
            "maybe_true",
            "definitely_true",
            "cannot_comment",
        ):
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
            return list(
                await asyncio.gather(*[self._sample_once(prompt) for _ in range(self.samples)])
            )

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
            # 拿不满 n 条就退回逐次采样。**不能**用最后一条补齐：那等于凭空制造"模型
            # 反复给出同一判断"的假证据，会假性放大 Beta 分布的浓度。
            logger.debug(
                "[Surprise] 批量采样只返回 %d/%d 条，退回逐次采样",
                len(items) if isinstance(items, list) else 0,
                self.samples,
            )
        except Exception as exc:
            logger.debug("[Surprise] 批量采样失败，退回逐次采样: %s", exc)
        # 退化：逐次采样
        prompt = prompt_template.format(**fmt)
        return list(await asyncio.gather(*[self._sample_once(prompt) for _ in range(self.samples)]))

    # ------------------------------------------------------------------
    async def score(
        self,
        statement: str,
        evidence_text: str = "",
        kind: str = "",
        context: str = "",
        update_prompt: str = SURPRISE_CONTEXT_PROMPT,
    ) -> SurpriseResult:
        """计算一条断言在给定上下文下的惊奇度。``kind`` 为 binary | hyperedge。"""
        result = SurpriseResult(statement=statement, kind=kind)
        if not (statement or "").strip():
            result.error = "断言为空"
            return result

        stmt = statement.strip()
        if context:
            stmt = f"{stmt}\n\n[background question] {context[:600]}"

        # 阶段 A：先验（不看证据）
        prior_judgments = await self._sample_many(SURPRISE_ELICIT_PROMPT, statement=stmt)
        prior = belief_from_samples(prior_judgments, mode="prior")

        # 阶段 B：后验（给出生成阶段的完整材料）
        ev = (evidence_text or "(the generator had no material)")[: self.max_evidence_chars]
        post_judgments = await self._sample_many(
            update_prompt,
            statement=stmt,
            evidence=ev,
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
        # N 取**单阶段**采样次数：prior.alpha/beta 已折进先验阶段的抽样，再加会重复计算。
        result.delta_max = delta_max(
            posterior.n_samples,
            self.evidence_weight,
            prior.alpha,
            prior.beta,
        )
        result.normalized_surprise = (
            min(1.0, result.delta_mean / result.delta_max) if result.delta_max > 0 else 0.0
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
    @staticmethod
    def summarize(results: Sequence[SurpriseResult]) -> Dict[str, Any]:
        """汇总一组惊奇度结果。"""
        n = len(results)
        if not n:
            return {
                "n": 0,
                "mean_normalized_surprise": None,
                "mean_kl": None,
                "surprisal_rate": None,
            }
        surprises = [r.normalized_surprise for r in results]
        kls = [r.kl for r in results]
        dirs: Dict[str, int] = {}
        for r in results:
            dirs[r.direction] = dirs.get(r.direction, 0) + 1
        mean_s = sum(surprises) / n
        var = (sum((x - mean_s) ** 2 for x in surprises) / (n - 1)) if n > 1 else 0.0
        return {
            "n": n,
            "mean_normalized_surprise": round(mean_s, 4),
            "std_normalized_surprise": round(math.sqrt(var), 4),
            "max_normalized_surprise": round(max(surprises), 4),
            "mean_kl": round(sum(kls) / n, 4),
            "surprisal_rate": round(sum(1 for r in results if r.surprisal) / n, 4),
            "direction_distribution": dirs,
            "distribution": [round(s, 4) for s in surprises],
        }


# ======================================================================
# 单一惊奇度（供推理主流程与评测脚本共用）
# ======================================================================


async def compute_context_surprise(
    scorer: "BayesianSurpriseScorer",
    statements: Sequence[str],
    material: str,
    question: str = "",
    concurrency: int = 2,
    max_assertions: int = 6,
) -> Dict[str, Any]:
    """单一惊奇度：先验只看断言本身，后验看生成时的完整上下文。

    不区分材料来自内部还是外部。
    """
    items = [str(s).strip() for s in (statements or []) if str(s).strip()]
    items = items[:max_assertions]
    if not items:
        return {"n": 0, "mean_normalized_surprise": None, "items": [], "note": "没有可用的断言"}

    # 没有材料时这个指标**无定义**：后验与先验看到的是同一组信息，两者之间的差异
    # 只能来自提示框架与采样噪声，不是证据引起的信念更新。``score`` 里那句
    # "(the generator had no material)" 只是给模型一句可读的话，不能当成证据。
    # 所以这里直接判为不适用，让上游把该题记成空值（表里呈现为 N/A），
    # 而不是编出一个看起来像测量结果的数字。
    if not str(material or "").strip():
        return {
            "n": 0,
            "mean_normalized_surprise": None,
            "items": [],
            "note": "没有可供条件化的材料，贝叶斯惊奇度不适用",
        }

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _one(stmt: str):
        async with sem:
            try:
                return await scorer.score(
                    statement=stmt,
                    evidence_text=material,
                    context=question,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Surprise] 上下文惊奇度计算失败: %s", exc)
                return None

    results = [r for r in await asyncio.gather(*[_one(s) for s in items]) if r is not None]
    if not results:
        return {"n": 0, "mean_normalized_surprise": None, "items": [], "note": "全部断言计算失败"}
    summary = dict(BayesianSurpriseScorer.summarize(results))
    summary["items"] = [r.to_dict() for r in results][:40]
    return summary


__all__ = [
    "BetaBelief",
    "SurpriseResult",
    "BayesianSurpriseScorer",
    "beta_kl",
    "delta_max",
    "belief_from_samples",
    "compute_context_surprise",
    "CATEGORY_SCORES",
    "SURPRISE_ELICIT_PROMPT",
    "SURPRISE_CONTEXT_PROMPT",
    "DEFAULT_DELTA",
    "DEFAULT_SAMPLES",
]
