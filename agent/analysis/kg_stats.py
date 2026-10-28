"""kg_stats.py — 知识图谱的**唯一**统计口径。

背景：置信度/清晰度/相关性这三组指标此前在四处各算一遍（``scripts/kg/stats_kg.py``、
``scripts/kg/stats_quality.py``、``scripts/kg/stats_pipeline.py``、``web/kg_service.py``），
分箱数、返回结构、四舍五入位数都不一样 —— 同一份 KG 在不同页面会给出不同的数字。
本模块把它们收敛成一套实现，其余位置一律 import 这里。

统一的取值规则：质量分优先取 ``item["quality"][metric]``（嵌套写法），
回落到 ``item[metric]``（平铺写法），两者都兼容。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

#: 三类条目的内部名 -> KG JSON 里的顶层数组名
ITEM_TYPES: Dict[str, str] = {
    "entity": "knowledge_nodes",
    "binary": "binary_relations",
    "hyperedge": "hyperedges",
}

#: 三个质量指标
QUALITY_METRICS: tuple = ("confidence", "clarity", "relevance")

#: 前端/图里用的英文标签
ITEM_LABELS_EN: Dict[str, str] = {
    "entity": "Entities",
    "binary": "Binary relations",
    "hyperedge": "Hyperedges",
}

METRIC_LABELS_EN: Dict[str, str] = {
    "confidence": "Confidence",
    "clarity": "Clarity",
    "relevance": "Relevance",
}


# ----------------------------------------------------------------------
# 读取
# ----------------------------------------------------------------------


def load_kg(path) -> Dict[str, Any]:
    """读知识图谱（``.db`` / ``.json`` 均可）。

    路径可以是绝对路径，也可以是相对仓库根目录的路径；不带后缀时优先找同名
    ``.db``，再找 ``.json``。统计脚本因此不需要关心底层存储格式。
    """
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent.parent.parent / p
    if not p.exists():
        for suffix in (".db", ".json"):
            alt = p.with_suffix(suffix)
            if alt.exists():
                p = alt
                break
    from src.kgstore import load_kg as _load_store

    return _load_store(p)


def iter_items(kg: Dict[str, Any], item_type: str) -> List[Dict[str, Any]]:
    """取某一类条目；顶层缺失或类型不对时返回空列表。"""
    key = ITEM_TYPES.get(item_type)
    if not key:
        return []
    items = kg.get(key) or []
    return [x for x in items if isinstance(x, dict)]


def structural_counts(kg: Dict[str, Any]) -> Dict[str, int]:
    """三类条目的数量 —— 全项目唯一的计数口径。"""
    return {t: len(iter_items(kg, t)) for t in ITEM_TYPES}


# ----------------------------------------------------------------------
# 质量指标
# ----------------------------------------------------------------------


def quality_value(item: Dict[str, Any], metric: str) -> Optional[float]:
    """取一个质量分：优先嵌套 ``quality``，回落平铺；非法值返回 None。"""
    val = None
    q = item.get("quality")
    if isinstance(q, dict) and metric in q:
        val = q.get(metric)
    elif metric in item:
        val = item.get(metric)
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def quality_values(kg: Dict[str, Any], item_type: str, metric: str) -> List[float]:
    out = []
    for item in iter_items(kg, item_type):
        v = quality_value(item, metric)
        if v is not None:
            out.append(v)
    return out


def _describe(values: Sequence[float]) -> Dict[str, Any]:
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "median": None,
            "p25": None,
            "p75": None,
        }
    xs = sorted(values)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / n if n > 1 else 0.0

    def _q(p: float) -> float:
        if n == 1:
            return xs[0]
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
        "min": round(xs[0], 4),
        "max": round(xs[-1], 4),
        "median": round(_q(0.5), 4),
        "p25": round(_q(0.25), 4),
        "p75": round(_q(0.75), 4),
    }


def quality_summary(kg: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{item_type: {metric: {n, mean, std, min, max, median, p25, p75}}}"""
    return {
        t: {m: _describe(quality_values(kg, t, m)) for m in QUALITY_METRICS} for t in ITEM_TYPES
    }


def quality_distributions(
    kg: Dict[str, Any], bins: int = 10
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """分箱直方图，固定 10 箱（[0,1] 上等宽）。"""
    bins = max(1, int(bins))
    width = 1.0 / bins
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for t in ITEM_TYPES:
        out[t] = {}
        for m in QUALITY_METRICS:
            values = quality_values(kg, t, m)
            counts = [0] * bins
            for v in values:
                idx = min(max(int(v / width), 0), bins - 1)
                counts[idx] += 1
            out[t][m] = {
                "bin_width": round(width, 6),
                "bins": [f"{i * width:.1f}-{(i + 1) * width:.1f}" for i in range(bins)],
                "counts": counts,
                "n": len(values),
            }
    return out


def quality_figure_input(kg: Dict[str, Any]) -> Dict[str, Dict[str, List[float]]]:
    """喂给 ``figures.violin_by_method`` 的结构：{指标: {条目类型: 数值列表}}。"""
    return {m: {t: quality_values(kg, t, m) for t in ITEM_TYPES} for m in QUALITY_METRICS}


def normalize_status(kg: Dict[str, Any]) -> Dict[str, int]:
    """归一化落图情况：有多少实体拿到了标准化 ID。

    字段名以数据模型为准 —— ``KGEntity`` 写出的就是 ``normalized_id``
    （``agent/data_types.py``），空值是字符串 ``"N/A"``。这里同时兼容
    ``canonical_name`` / ``normalized_name``，但**判定以 normalized_id 为主**。
    """
    mapped = unmapped = 0
    for item in iter_items(kg, "entity"):
        norm_id = item.get("normalized_id")
        if norm_id is None:
            norm_id = item.get("canonical_name") or item.get("normalized_name")
        norm_id = str(norm_id or "").strip()
        if norm_id and norm_id.lower() not in ("n/a", "none", "null"):
            mapped += 1
        else:
            unmapped += 1
    return {"mapped": mapped, "unmapped": unmapped}
