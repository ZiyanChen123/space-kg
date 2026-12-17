"""知识单元两维离散评分。把 judgement/clarity 等连续分数映射为离散档位。"""

from __future__ import annotations

from typing import Dict, Iterable, Literal

Judgement = Literal["correct", "uncertain", "incorrect"]
Clarity = Literal["clear", "so_so", "vague"]

JUDGEMENT_LEVELS: Dict[str, float] = {"correct": 1.0, "uncertain": 0.5, "incorrect": 0.0}
CLARITY_LEVELS: Dict[str, float] = {"clear": 1.0, "so_so": 0.5, "vague": 0.0}

def level_score(dimension: str, level: str) -> float:
    """把离散标签映射成 0 / 0.5 / 1；无法识别时取中间值。"""
    key = str(level or "").strip().lower()
    table = JUDGEMENT_LEVELS if dimension == "judgement" else CLARITY_LEVELS
    return table.get(key, 0.5)

def label_key(dimension: str, value: object) -> str:
    """把同义写法折进三档；空值或认不出的值返回空串。

    空串必须原样保留：把它折成 ``uncertain`` 会把"模型漏字段"伪装成
    "模型判了不确定"，这正是二元关系整批判错的原因。
    """
    key = str(value or "").strip().lower()
    table = JUDGEMENT_LEVELS if dimension == "judgement" else CLARITY_LEVELS
    if key in table:
        return key
    synonyms = _JUDGEMENT_SYNONYMS if dimension == "judgement" else _CLARITY_SYNONYMS
    return synonyms.get(key, "")

VERDICT_ALIASES = ("judgement", "judgment", "label", "support", "verdict_label")

def fold_verdict_alias(data: object) -> object:
    """把 ``judgement`` / ``judgment`` 等别名折进 ``verdict``。

    ``verdict`` 存在但认不出（例如 ``"N/A"``）时同样折叠：一个无效值
    不应该挡住同一响应里合法的 ``judgement``。
    """
    if not isinstance(data, dict):
        return data
    if label_key("judgement", data.get("verdict")):
        return data
    out = dict(data)
    for key in VERDICT_ALIASES:
        if label_key("judgement", out.get(key)):
            out["verdict"] = out[key]
            break
    return out

def labeled_mean(samples: Iterable[object], field: str, dimension: str):
    """只对**认得出的标签**取均值；全空/全认不出返回 ``None``。

    ``level_score("", ...)`` 会回退成 0.5，若把空标签也算进去，
    “模型漏字段”与“模型判 uncertain”就再也分不开（二元关系曾整批如此）。
    同义写法（``supported`` / ``so-so``）按同义词表折算；认不出的值同样不算数，
    否则一个乱码标签会被静默当成 0.5 分。
    """
    table = JUDGEMENT_LEVELS if dimension == "judgement" else CLARITY_LEVELS
    values = []
    for s in samples:
        canonical = label_key(dimension, getattr(s, field, ""))
        if canonical:
            values.append(table[canonical])
    return sum(values) / len(values) if values else None

_JUDGEMENT_SYNONYMS = {
    "correct": "correct",
    "supported": "correct",
    "true": "correct",
    "valid": "correct",
    "uncertain": "uncertain",
    "partial": "uncertain",
    "partially_correct": "uncertain",
    "unclear": "uncertain",
    "incorrect": "incorrect",
    "wrong": "incorrect",
    "unsupported": "incorrect",
    "false": "incorrect",
}

_CLARITY_SYNONYMS = {
    "clear": "clear",
    "specific": "clear",
    "precise": "clear",
    "so_so": "so_so",
    "so-so": "so_so",
    "moderate": "so_so",
    "broad": "so_so",
    "generic": "so_so",
    "vague": "vague",
    "ambiguous": "vague",
    "placeholder": "vague",
}

def tier_from_judgement(judgement: float, high: float = 0.75, low: float = 0.25) -> str:
    """按证据支持程度分档：两次采样一致为 correct → high；一致为 incorrect → low。

    阈值与 :func:`judgement_label` 完全一致（严格大于/小于）。0.75 表示两次
    采样各判一次，属于不一致，必须落在 medium 而不是被抬成 high。
    """
    if judgement > high:
        return "high"
    if judgement < low:
        return "low"
    return "medium"

def judgement_label(score: float) -> str:
    """把 judgement 的均值还原成标签（写回 properties 供审计）。

    The threshold is strict (>0.75): one correct plus one uncertain sample averages to 0.75 and maps to MEDIUM.
    """
    if score > 0.75:
        return "correct"
    if score < 0.25:
        return "incorrect"
    return "uncertain"

def clarity_label(score: float) -> str:
    """同 judgement 的严格阈值：0.75 是 clear/so_so 各一次，应记 so_so。"""
    if score > 0.75:
        return "clear"
    if score < 0.25:
        return "vague"
    return "so_so"

__all__ = [
    "Judgement",
    "Clarity",
    "JUDGEMENT_LEVELS",
    "CLARITY_LEVELS",
    "level_score",
    "label_key",
    "tier_from_judgement",
    "judgement_label",
    "clarity_label",
    "fold_verdict_alias",
    "labeled_mean",
]

