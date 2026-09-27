"""贝叶斯惊奇度：delta_max 的 N 必须是**单阶段**采样次数。

论文里写的是「该上界由先验参数、单阶段采样次数与证据权重共同决定」。代码曾经传
``prior.n_samples + posterior.n_samples``，等于把先验阶段的采样数算了两遍 ——
``prior.alpha/beta`` 本身已经折进了先验阶段的抽样（``alpha = 1 + k_prior``），
再把它加进 N 会让可行域 ``u ∈ [S, S+N]`` 越界。实测该错误把归一化分母放大约
1.5–1.8 倍，使 ``normalized_surprise`` 被系统性压低 24–42%。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.validation.bayesian_surprise import (  # noqa: E402
    BayesianSurpriseScorer,
    delta_max,
)
from tests.checker import Checker  # noqa: E402


def exact_max_shift(alpha: float, beta: float, n_stage: int, w: float = 1.0) -> float:
    """|后验均值 − 先验均值| 的精确上界：把全部证据押到同一侧。"""
    u0 = alpha + beta
    t = w * n_stage
    if u0 <= 0 or t <= 0:
        return 0.0
    return t * max(alpha, beta) / (u0 * (u0 + t))


def main() -> int:
    c = Checker("贝叶斯惊奇度 delta_max")

    # 1) delta_max 必须始终 ≥ 该先验下 |Δmean| 的精确上界，否则归一化会 clip
    priors = [(1.0, 1.0), (3.5, 3.5), (6.0, 1.0), (1.0, 6.0), (4.5, 2.5), (2.0, 2.0)]
    ok = True
    for alpha, beta in priors:
        exact = exact_max_shift(alpha, beta, 5)
        val = delta_max(5, 1.0, alpha, beta)
        if val < exact - 1e-9:
            ok = False
    c.check("delta_max(N=单阶段) 在所有测试先验下都是合法上界", ok)

    # 2) 传两阶段之和会把上界抬到**超过精确最大值**，这正是"惊奇度被压低"的机制
    over = []
    for alpha, beta in priors:
        exact = exact_max_shift(alpha, beta, 5)
        if exact > 0:
            over.append(delta_max(10, 1.0, alpha, beta) / exact)
    c.check("旧的 N=两阶段之和 会超过精确上界 1.4 倍以上（归一化被系统性放大）",
            min(over) > 1.4, f"最小 {min(over):.2f}×，落在 {[round(x, 2) for x in over]}")

    # 3) 单调性：N 越大上界越大（所以传错方向只会让惊奇度偏小，不会爆表）
    c.check("N 单调递增", delta_max(10, 1.0, 3.5, 3.5) > delta_max(5, 1.0, 3.5, 3.5))

    # 4) 边界
    c.check("N<=0 返回 0", delta_max(0, 1.0, 3.0, 3.0) == 0.0 and delta_max(-3) == 0.0)
    c.check("w=0 返回 0", delta_max(5, 0.0, 3.0, 3.0) == 0.0)
    c.check("结果恒非负", all(delta_max(5, 1.0, a, b) >= 0 for a, b in priors))

    # 5) 真正锁死调用点：把采样数固定成 5，看 score() 用的是几
    scorer = BayesianSurpriseScorer(samples=5, evidence_weight=1.0)
    calls = {"n": 0}

    async def fake_sample_many(prompt_template, **fmt):
        calls["n"] += 1
        # 注意键名必须与 CATEGORY_SCORES 一致（下划线），否则会落到"无法解析按 0.5"
        # 的分支，先验后验一模一样、位移为 0。
        # 先验：中立；后验：强烈支持。
        return (["uncertain"] * 5) if calls["n"] == 1 else (["definitely_true"] * 5)

    scorer._sample_many = fake_sample_many  # type: ignore[method-assign]
    res = asyncio.run(scorer.score("FAK activates PI3K", evidence_text="...",
                                   verdict="supported", kind="binary",
                                   evidence_source="external"))

    c.check("score() 两阶段各采样 5 次",
            calls["n"] == 2 and res.prior.n_samples == 5 and res.posterior.n_samples == 5,
            (calls["n"], res.prior.n_samples, res.posterior.n_samples))

    want = delta_max(5, 1.0, res.prior.alpha, res.prior.beta)
    wrong = delta_max(10, 1.0, res.prior.alpha, res.prior.beta)
    c.check("调用点传的是单阶段采样数", abs(res.delta_max - want) < 1e-9,
            f"实际 {res.delta_max} 应为 {want}（若为 {wrong} 就是又传了两阶段之和）")
    c.check("delta_max 未被两阶段之和放大",
            abs(res.delta_max - wrong) > 1e-6,
            f"{res.delta_max} vs 错误值 {wrong}")

    # 6) 归一化后的惊奇度必须落在 [0,1]
    c.check("normalized_surprise 落在 [0,1]",
            0.0 <= res.normalized_surprise <= 1.0, res.normalized_surprise)
    c.check("后验明显更偏向支持 → 方向正确",
            res.direction == "towards_support" and res.delta_mean > 0,
            (res.direction, res.delta_mean))

    # 7) 归一化上界确实约束住了实际位移
    c.check("delta_mean <= delta_max",
            res.delta_mean <= res.delta_max + 1e-9,
            (res.delta_mean, res.delta_max))

    # 8) 采样必须逐轮（batch 默认 False）
    #
    # 实测（本地 qwen3.5:9b，n=6）：无争议断言上批处理与逐次都是 1 种判断；
    # 但**推测性断言**上批处理退化成 1 种，逐次给出 2 种（uncertain×2 + true×4）。
    # 也就是批处理把 k/n 压成整票，Beta 分布失去采样方差 —— 指标本身被改变。
    import inspect as _inspect

    from agent.validation.bayesian_surprise import BayesianSurpriseScorer as _BSS

    sig = _inspect.signature(_BSS.__init__)
    c.check("BayesianSurpriseScorer 的 batch 默认 False",
            sig.parameters["batch"].default is False,
            sig.parameters["batch"].default)

    # 9) 批量返回不足 n 条时，不得用最后一条重复补齐（那是伪造样本）
    class _FakeMsg:
        content = '{"judgments": ["maybe_true"]}'      # 只给 1 条

    class _FakeLLM:
        async def ainvoke(self, *_a, **_k):
            return _FakeMsg()

    scorer2 = _BSS(samples=6, batch=True)
    scorer2._build_llm = lambda *_a, **_k: _FakeLLM()
    per_round_calls = []

    async def _fake_once(prompt):
        per_round_calls.append(prompt)
        return "definitely_true"

    scorer2._sample_once = _fake_once
    out = asyncio.run(scorer2._sample_many("stmt={statement}", statement="x"))

    c.check("不足 n 条时退回逐轮采样，而不是重复补齐",
            len(per_round_calls) == 6 and set(out) == {"definitely_true"},
            f"逐轮调用 {len(per_round_calls)} 次，结果 {out}")
    c.check("结果里没有出现被伪造重复的那一条",
            out != ["maybe_true"] * 6, out)

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
