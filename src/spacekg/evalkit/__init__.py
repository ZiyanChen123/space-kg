"""评测脚本共用的最小工具层。提供 JSONL、分词/RRF 与本地 LLM 调用，不承载检索策略。"""

from .io import load_jsonl, load_module, write_jsonl
from .text import TOKEN_RE, clean, dedup, rrf, rrf_keys, tok

__all__ = [
    "TOKEN_RE",
    "clean",
    "dedup",
    "load_jsonl",
    "load_module",
    "rrf",
    "rrf_keys",
    "tok",
    "write_jsonl",
]
