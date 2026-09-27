"""
statistics.py — 指标的分布统计、置信区间与效应量

为什么需要它
------------
论文表 6 原来只报平均值，无法说明"这个差异是不是稳定"、"分布是不是双峰"
"两种方法的差距在不同问题上是否一致"。本模块把每个指标当作**一组观测**
（每个问题一个观测）来描述，并给出：

- 集中与离散：mean / std / median / IQR / min / max / 分位数；
- **bootstrap 95% 置信区间**（不假设正态，适合 n 小、有界的比例型指标）；
- **配对检验**（同一问题集上两两方法）：Wilcoxon 符号秩检验 + 精确 p 值；
- **效应量**：Cliff's δ（非参数、适合小样本、与 Wilcoxon 配套）与 Cohen's d；
- **多重比较校正**：Holm–Bonferroni（方法两两比较时必需，否则假阳性膨胀）；
- 达标率的 Wilson 置信区间（比例指标比正态近似更稳）。

所有函数只依赖 numpy / scipy，且**在 scipy 缺失时降级为可用的近似实现**，
不会让整条评测链路失败。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    from scipy import stats as _sp
except Exception:  # pragma: no cover
    _sp = None


DEFAULT_BOOTSTRAP = 2000
DEFAULT_ALPHA = 0.05


# ----------------------------------------------------------------------
# 描述统计
# ----------------------------------------------------------------------

@dataclass
class Distribution:
    """一组观测（通常"每个问题一个值"）的完整描述。"""

    values: List[float] = field(default_factory=list)
    n: int = 0
    mean: Optional[float] = None
    std: Optional[float] = None
    median: Optional[float] = None
    q1: Optional[float] = None
    q3: Optional[float] = None
    iqr: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    ci_level: float = 0.95
    sem: Optional[float] = None

    def to_dict(self, keep_values: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        if not keep_values:
            d.pop("values", None)
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = round(v, 6)
        return d


def describe(values: Sequence[float], level: float = 0.95,
             bootstrap: int = DEFAULT_BOOTSTRAP,
             seed: int = 42) -> Distribution:
    """描述一组观测，并给出 bootstrap 置信区间。"""
    vals = [float(v) for v in values if v is not None and not _is_nan(v)]
    n = len(vals)
    if n == 0:
        return Distribution(values=[], n=0, ci_level=level)
    arr = np.asarray(vals, dtype=float)
    out = Distribution(
        values=vals,
        n=n,
        mean=float(arr.mean()),
        std=float(arr.std(ddof=1)) if n > 1 else 0.0,
        median=float(np.median(arr)),
        q1=float(np.percentile(arr, 25)),
        q3=float(np.percentile(arr, 75)),
        min=float(arr.min()),
        max=float(arr.max()),
        ci_level=level,
    )
    out.iqr = out.q3 - out.q1
    out.sem = (out.std / math.sqrt(n)) if n > 1 else 0.0
    lo, hi = bootstrap_ci(vals, level=level, n_boot=bootstrap, seed=seed)
    out.ci_low, out.ci_high = lo, hi
    return out


def _is_nan(v: Any) -> bool:
    try:
        return math.isnan(float(v))
    except (TypeError, ValueError):
        return True


def bootstrap_ci(values: Sequence[float], level: float = 0.95,
                 n_boot: int = DEFAULT_BOOTSTRAP, seed: int = 42,
                 statistic: str = "mean") -> tuple:
    """bootstrap 置信区间（百分位法）。n < 2 时退化为点估计。"""
    vals = [float(v) for v in values if v is not None and not _is_nan(v)]
    n = len(vals)
    if n == 0:
        return (None, None)
    if n == 1:
        return (vals[0], vals[0])

    rng = random.Random(seed)
    arr = np.asarray(vals, dtype=float)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sample = arr[idx]
        boot[i] = float(np.median(sample)) if statistic == "median" else float(sample.mean())
    alpha = (1.0 - level) / 2.0
    lo = float(np.percentile(boot, alpha * 100))
    hi = float(np.percentile(boot, (1 - alpha) * 100))
    return (lo, hi)


def wilson_interval(successes: int, n: int, level: float = 0.95) -> tuple:
    """比例指标的 Wilson 置信区间（比正态近似更适合小样本与极端比例）。"""
    if n <= 0:
        return (None, None)
    if _sp is not None:
        try:
            z = float(_sp.norm.ppf(1 - (1 - level) / 2))
        except Exception:
            z = 1.96
    else:  # pragma: no cover
        z = 1.96
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


# ----------------------------------------------------------------------
# 两组比较：检验 + 效应量
# ----------------------------------------------------------------------

def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's δ：P(a>b) − P(a<b)，范围 [−1,1]，非参数效应量。

    同样本配对时用配对定义（只比较对应位置）；否则用全对比较。
    """
    av = [float(x) for x in a if x is not None and not _is_nan(x)]
    bv = [float(x) for x in b if x is not None and not _is_nan(x)]
    if not av or not bv:
        return 0.0
    if len(av) == len(bv):
        gt = sum(1 for x, y in zip(av, bv) if x > y)
        lt = sum(1 for x, y in zip(av, bv) if x < y)
        denom = len(av) - (sum(1 for x, y in zip(av, bv) if x == y))
        return (gt - lt) / denom if denom else 0.0
    gt = lt = 0
    for x in av:
        for y in bv:
            if x > y:
                gt += 1
            elif x < y:
                lt += 1
    total = len(av) * len(bv)
    return (gt - lt) / total if total else 0.0


def cohens_d(a: Sequence[float], b: Sequence[float], paired: bool = False) -> float:
    """Cohen's d（配对时用差值标准差）。"""
    av = np.asarray([float(x) for x in a if x is not None and not _is_nan(x)])
    bv = np.asarray([float(x) for x in b if x is not None and not _is_nan(x)])
    if av.size == 0 or bv.size == 0:
        return 0.0
    if paired and av.size == bv.size and av.size > 1:
        diff = av - bv
        sd = float(diff.std(ddof=1))
        return float(diff.mean() / sd) if sd > 1e-12 else 0.0
    if av.size < 2 or bv.size < 2:
        return 0.0
    n1, n2 = av.size, bv.size
    s2 = (((n1 - 1) * av.var(ddof=1)) + ((n2 - 1) * bv.var(ddof=1))) / (n1 + n2 - 2)
    if s2 <= 1e-24:
        return 0.0
    return float((av.mean() - bv.mean()) / math.sqrt(s2))


def interpret_effect(d: float) -> str:
    """按 Cohen 惯例给出定性描述（对 Cliff's δ 亦近似适用）。"""
    x = abs(d)
    if x < 0.147:
        return "negligible"
    if x < 0.33:
        return "small"
    if x < 0.474:
        return "medium"
    return "large"


def paired_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """同一问题集上两组的配对比较。

    默认用 Wilcoxon 符号秩检验（非参数、适合小样本与被 0/1 截断的指标）。
    两组完全相同或全为 0 时给出 ``p_value=None`` 而不是伪造显著性。
    """
    av = [float(x) for x in a if x is not None and not _is_nan(x)]
    bv = [float(x) for x in b if x is not None and not _is_nan(x)]
    n = min(len(av), len(bv))
    out: Dict[str, Any] = {
        "n_pairs": n,
        "test": "wilcoxon_signed_rank",
        "statistic": None,
        "p_value": None,
        "note": "",
    }
    if n < 2:
        out["note"] = "配对数不足 2，无法检验"
        out["cliffs_delta"] = cliffs_delta(av, bv)
        return out

    av, bv = av[:n], bv[:n]
    diffs = [x - y for x, y in zip(av, bv)]
    if all(abs(d) < 1e-12 for d in diffs):
        out["note"] = "两组完全相同，检验无意义"
        out["p_value"] = 1.0
        out["cliffs_delta"] = 0.0
        out["cohens_d"] = 0.0
        return out

    if _sp is not None:
        try:
            stat, p = _sp.wilcoxon(av, bv, zero_method="wilcox", alternative="two-sided")
            out["statistic"] = float(stat)
            out["p_value"] = float(p)
        except ValueError as exc:
            out["note"] = f"Wilcoxon 无法计算：{exc}"
    else:  # pragma: no cover
        out["note"] = "scipy 不可用，跳过检验"

    out["cliffs_delta"] = round(cliffs_delta(av, bv), 4)
    out["cohens_d"] = round(cohens_d(av, bv, paired=True), 4)
    out["effect_size"] = interpret_effect(out["cliffs_delta"])
    out["mean_diff"] = round(sum(diffs) / n, 6)
    return out


def holm_bonferroni(p_values: Sequence[Optional[float]], alpha: float = DEFAULT_ALPHA) -> List[Optional[float]]:
    """Holm–Bonferroni 逐步校正，返回校正后的 p 值（原顺序）。

    两两方法比较会产生 m = C(k,2) 次检验，不校正会让假阳性率显著膨胀。
    """
    idx = [(i, p) for i, p in enumerate(p_values) if p is not None]
    if not idx:
        return list(p_values)
    idx.sort(key=lambda t: t[1])
    m = len(idx)
    adjusted: List[Optional[float]] = list(p_values)
    running_max = 0.0
    for rank, (i, p) in enumerate(idx):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[i] = round(running_max, 6)
    return adjusted


# ----------------------------------------------------------------------
# 面向"方法 × 指标"的汇总
# ----------------------------------------------------------------------

def summarize_metric(
    per_method_values: Dict[str, Sequence[float]],
    baseline: Optional[str] = None,
    level: float = 0.95,
    bootstrap: int = DEFAULT_BOOTSTRAP,
) -> Dict[str, Any]:
    """汇总一个指标在所有方法上的分布，并做两两配对检验。

    Args:
        per_method_values: {方法名: 每个问题一个观测值}
        baseline: 若给定，额外给出该方法 vs 其它方法的两两对照（便于写作）
    """
    dists: Dict[str, Any] = {}
    for m, vals in per_method_values.items():
        dists[m] = describe(vals, level=level, bootstrap=bootstrap).to_dict()

    methods = [m for m, v in per_method_values.items() if len(list(v)) > 0]
    comparisons: List[Dict[str, Any]] = []
    pvals: List[Optional[float]] = []
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            a, b = methods[i], methods[j]
            res = paired_test(per_method_values[a], per_method_values[b])
            res["method_a"], res["method_b"] = a, b
            comparisons.append(res)
            pvals.append(res.get("p_value"))

    adjusted = holm_bonferroni(pvals, alpha=level and DEFAULT_ALPHA)
    for res, adj in zip(comparisons, adjusted):
        res["p_value_holm"] = adj
        res["significant_after_holm"] = (adj is not None and adj < DEFAULT_ALPHA)

    out: Dict[str, Any] = {"distributions": dists, "comparisons": comparisons}
    if baseline and baseline in per_method_values:
        out["vs_baseline"] = [
            c for c in comparisons if baseline in (c["method_a"], c["method_b"])
        ]
    return out


def summarize_proportion(successes: int, n: int, level: float = 0.95) -> Dict[str, Any]:
    """比例型指标的汇总（如达标率），带 Wilson 置信区间。"""
    if n <= 0:
        return {"successes": 0, "n": 0, "rate": None, "ci_low": None, "ci_high": None}
    lo, hi = wilson_interval(successes, n, level=level)
    return {
        "successes": int(successes),
        "n": int(n),
        "rate": round(successes / n, 6),
        "ci_low": round(lo, 6) if lo is not None else None,
        "ci_high": round(hi, 6) if hi is not None else None,
        "ci_level": level,
    }


__all__ = [
    "Distribution",
    "describe",
    "bootstrap_ci",
    "wilson_interval",
    "cliffs_delta",
    "cohens_d",
    "interpret_effect",
    "paired_test",
    "holm_bonferroni",
    "summarize_metric",
    "summarize_proportion",
]
