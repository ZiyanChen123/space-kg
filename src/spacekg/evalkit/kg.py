"""KG / 检索实验的小工具（不依赖具体 Retriever 类）。"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

def key_entities(
    question: str,
    aliases: Dict[str, Sequence[str]],
    generic: Iterable[str],
    limit: int = 8,
) -> List[str]:
    """问题里出现的关键实体：取最长匹配的别名，排除通用词。

    ``aliases`` 是 ``实体名 -> 别名列表``（大小写不敏感），由调用方从
    resolved DB 的 entities 表构造；这样本函数不绑定任何 Retriever 实现。
    """
    text = (question or "").lower()
    generic_set = set(generic)
    found = []
    for name, alias_list in aliases.items():
        best = 0
        for alias in [name] + list(alias_list):
            alias = str(alias).lower()
            if len(alias) >= 5 and alias not in generic_set and alias in text:
                best = max(best, len(alias))
        if best:
            found.append((best, name))
    found.sort(reverse=True)
    return [name for _, name in found[:limit]]
