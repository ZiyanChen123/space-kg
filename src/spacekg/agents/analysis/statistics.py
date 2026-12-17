"""指标的分布统计、置信区间与效应量。"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    from scipy import stats as _sp
except Exception:
    _sp = None

DEFAULT_BOOTSTRAP = 2000
DEFAULT_ALPHA = 0.05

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

def describe(
    values: Sequence[float], level: float = 0.95, bootstrap: int = DEFAULT_BOOTSTRAP, seed: int = 42
) -> Distribution:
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

def bootstrap_ci(
    values: Sequence[float],
    level: float = 0.95,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 42,
    statistic: str = "mean",
) -> tuple:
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
    else:
        z = 1.96
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))

def fisher_two_sided(a: int, n1: int, b: int, n2: int) -> float:
    """2×2 列联表的 Fisher 精确检验（双侧，按 p ≤ p_obs 求和）。

    ``a/n1`` 与 ``b/n2`` 分别是两组的发生数 / 总数。
    """
    total, row1, col1 = n1 + n2, a + b, n1
    if total <= 0 or col1 <= 0 or row1 <= 0:
        return 1.0

    def pmf(x: int) -> float:
        return math.comb(col1, x) * math.comb(total - col1, row1 - x) / math.comb(total, row1)

    lo, hi = max(0, row1 - (total - col1)), min(row1, col1)
    p_obs = pmf(a)
    return sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p_obs * (1 + 1e-9))

def cohen_kappa(
    rater_a: Sequence[Any], rater_b: Sequence[Any]
) -> Dict[str, Any]:
    """两评判者、任意类别标签的 Cohen's κ。

    与准确率不同，κ 扣除了类别先验带来的偶然一致（``p_e``）。配对样本按位置
    对齐，缺失值（``None``/``NaN``）成对剔除。``p_e`` 退化到 1 时按完全一致
    记 κ=1，否则记 0，避免除零。
    """
    if len(rater_a) != len(rater_b):
        raise ValueError(f"两列长度不一致：{len(rater_a)} != {len(rater_b)}")

    pairs: List[tuple] = []
    for x, y in zip(rater_a, rater_b):
        if x is None or y is None:
            continue
        if isinstance(x, float) and math.isnan(x):
            continue
        if isinstance(y, float) and math.isnan(y):
            continue
        pairs.append((str(x), str(y)))
    n = len(pairs)
    if n == 0:
        return {"n": 0, "observed_agreement": None, "expected_agreement": None,
                "kappa": None}

    counts_a: Dict[str, int] = {}
    counts_b: Dict[str, int] = {}
    agree = 0
    for x, y in pairs:
        counts_a[x] = counts_a.get(x, 0) + 1
        counts_b[y] = counts_b.get(y, 0) + 1
        if x == y:
            agree += 1
    po = agree / n
    pe = sum(counts_a[k] * counts_b.get(k, 0) for k in counts_a) / (n * n)
    if 1.0 - pe <= 1e-12:
        kappa = 1.0 if po >= 1.0 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
    return {
        "n": n,
        "observed_agreement": round(po, 6),
        "expected_agreement": round(pe, 6),
        "kappa": round(kappa, 6),
    }

def kappa_ci(
    rater_a: Sequence[Any],
    rater_b: Sequence[Any],
    level: float = 0.95,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 42,
) -> tuple:
    """Cohen's κ 的 bootstrap 百分位置信区间（按问题重采样）。"""
    pairs = [
        (x, y)
        for x, y in zip(rater_a, rater_b)
        if x is not None and y is not None
        and not (isinstance(x, float) and math.isnan(x))
        and not (isinstance(y, float) and math.isnan(y))
    ]
    n = len(pairs)
    if n == 0:
        return (None, None)
    if n == 1:
        value = cohen_kappa([pairs[0][0]], [pairs[0][1]])["kappa"]
        return (value, value)

    rng = random.Random(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boot[i] = cohen_kappa(
            [pairs[j][0] for j in idx], [pairs[j][1] for j in idx]
        )["kappa"]
    alpha = (1.0 - level) / 2.0
    return (
        float(np.percentile(boot, alpha * 100)),
        float(np.percentile(boot, (1 - alpha) * 100)),
    )

def sign_test(wins: int, losses: int) -> float:
    """配对符号检验的精确双侧 p 值（H0：胜/负各半）。

    只使用不一致对（平局剔除），等价于 McNemar 精确检验；n 很小时也精确。
    """
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    k = min(int(wins), int(losses))
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * cdf))

def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's δ = P(a>b) − P(a<b)，**全对比较**，范围 [−1,1]。

    标准定义与是否配对无关：δ 对两组间所有有序对计数。配对数据要用
    :func:`rank_biserial_paired`，两者不是同一个量，不能互相替代。
    """
    av = [float(x) for x in a if x is not None and not _is_nan(x)]
    bv = [float(x) for x in b if x is not None and not _is_nan(x)]
    if not av or not bv:
        return 0.0
    gt = lt = 0
    for x in av:
        for y in bv:
            if x > y:
                gt += 1
            elif x < y:
                lt += 1
    total = len(av) * len(bv)
    return (gt - lt) / total if total else 0.0

def rank_biserial_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """配对秩双列相关（matched-pairs rank-biserial r）。

    对逐对差值绝对值取秩、按符号分配，r = (T+ − T−) / (T+ + T−)，去掉零差；
    范围 [−1,1]。这是配对数据的标准非参数效应量（Cureton 1956；Kerby 2014），
    与全对 Cliff's δ 不是同一个量。
    """
    pairs = [
        (float(x), float(y))
        for x, y in zip(a, b)
        if x is not None and y is not None and not _is_nan(x) and not _is_nan(y)
    ]
    diffs = [x - y for x, y in pairs if abs(x - y) > 1e-12]
    if not diffs:
        return 0.0
    absd = [abs(d) for d in diffs]
    order = sorted(range(len(absd)), key=lambda i: absd[i])
    ranks = [0.0] * len(absd)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(absd[order[j + 1]] - absd[order[i]]) < 1e-12:
            j += 1
        avg = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    t_pos = sum(ranks[i] for i, d in enumerate(diffs) if d > 0)
    t_neg = sum(ranks[i] for i, d in enumerate(diffs) if d < 0)
    denom = t_pos + t_neg
    return (t_pos - t_neg) / denom if denom else 0.0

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
    """按 Romano et al. (2006) 对 Cliff's δ 的惯例给出定性描述。

    阈值 0.147 / 0.33 / 0.474 是 δ 的基准，**不用于** Cohen's d 或配对秩双列相关。
    """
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

    默认 Wilcoxon 符号秩检验（非参数，适合小样本与被 0/1 截断的指标）。
    缺失值成对剔除：两边必须是同一批问题、同一顺序，任一侧缺值即整对丢弃。
    两组完全相同或全为 0 时返回 ``p_value=None``，不伪造显著性。
    """
    av: List[float] = []
    bv: List[float] = []
    n_skipped = 0
    for x, y in zip(a, b):
        if x is None or y is None or _is_nan(x) or _is_nan(y):
            n_skipped += 1
            continue
        av.append(float(x))
        bv.append(float(y))
    if len(a) != len(b):
        n_skipped += abs(len(a) - len(b))
    n = len(av)
    out: Dict[str, Any] = {
        "n_pairs": n,
        "n_skipped": n_skipped,
        "test": "wilcoxon_signed_rank",
        "statistic": None,
        "p_value": None,
        "note": "",
    }
    if n < 2:
        out["note"] = "配对数不足 2，无法检验"
        out["cliffs_delta"] = round(cliffs_delta(av, bv), 4)
        out["rank_biserial"] = round(rank_biserial_paired(av, bv), 4)
        return out

    diffs = [x - y for x, y in zip(av, bv)]
    if all(abs(d) < 1e-12 for d in diffs):
        out["note"] = "两组完全相同，检验无意义"
        out["p_value"] = 1.0
        out["cliffs_delta"] = 0.0
        out["rank_biserial"] = 0.0
        out["cohens_d"] = 0.0
        return out

    if _sp is not None:
        try:
            stat, p = _sp.wilcoxon(av, bv, zero_method="wilcox", alternative="two-sided")
            out["statistic"] = float(stat)
            out["p_value"] = float(p)
        except ValueError as exc:
            out["note"] = f"Wilcoxon 无法计算：{exc}"
    else:
        out["note"] = "scipy 不可用，跳过检验"

    delta = cliffs_delta(av, bv)
    out["cliffs_delta"] = round(delta, 4)
    out["rank_biserial"] = round(rank_biserial_paired(av, bv), 4)
    out["cohens_d"] = round(cohens_d(av, bv, paired=True), 4)
    out["effect_size"] = interpret_effect(delta)
    out["effect_size_metric"] = "cliffs_delta"
    out["mean_diff"] = round(sum(diffs) / n, 6)
    return out

def holm_bonferroni(
    p_values: Sequence[Optional[float]], alpha: float = DEFAULT_ALPHA
) -> List[Optional[float]]:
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

def summarize_metric(
    per_method_values: Dict[str, Sequence[float]],
    baseline: Optional[str] = None,
    level: float = 0.95,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    family: Optional[Sequence[Sequence[str]]] = None,
) -> Dict[str, Any]:
    """汇总一个指标在所有方法上的分布并做两两配对检验。

    ``family`` 是预先指定、允许作显著性声明的比较集合（元素为 ``(方法A, 方法B)``）。
    Holm 校正只在家族内进行；家族外的两两比较照常给出原始 p 值，但标
    ``exploratory=True`` 且 ``significant_after_holm=None``，不作显著性声明。
    ``family`` 未给时不做任何显著性声明（全部按探索性处理）。
    """
    dists: Dict[str, Any] = {}
    for m, vals in per_method_values.items():
        dists[m] = describe(vals, level=level, bootstrap=bootstrap).to_dict()

    methods = [m for m, v in per_method_values.items() if len(list(v)) > 0]
    comparisons: List[Dict[str, Any]] = []
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            a, b = methods[i], methods[j]
            res = paired_test(per_method_values[a], per_method_values[b])
            res["method_a"], res["method_b"] = a, b
            comparisons.append(res)

    fam = {frozenset(p) for p in family} if family else set()
    for c in comparisons:
        c["in_family"] = frozenset((c["method_a"], c["method_b"])) in fam

    fam_items = [c for c in comparisons if c["in_family"]]
    fam_adj = holm_bonferroni([c.get("p_value") for c in fam_items], alpha=DEFAULT_ALPHA)
    for c, adj in zip(fam_items, fam_adj):
        c["p_value_holm"] = adj
        c["significant_after_holm"] = adj is not None and adj < DEFAULT_ALPHA
    for c in comparisons:
        if not c["in_family"]:
            c["p_value_holm"] = None
            c["significant_after_holm"] = None
            c["exploratory"] = True

    out: Dict[str, Any] = {"distributions": dists, "comparisons": comparisons}
    if baseline and baseline in per_method_values:
        out["vs_baseline"] = [c for c in comparisons if baseline in (c["method_a"], c["method_b"])]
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
    "fisher_two_sided",
    "cliffs_delta",
    "rank_biserial_paired",
    "cohens_d",
    "interpret_effect",
    "paired_test",
    "holm_bonferroni",
    "summarize_metric",
    "summarize_proportion",
]
