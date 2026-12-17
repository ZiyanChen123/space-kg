"""Entity records, blocking keys, name similarity and decision/embedding caches."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

from spacekg.kg import contracts as C
from spacekg.kg.storage import resolve_path

logger = logging.getLogger("spacekg.dedup.records")

#: 嵌入缓存文件名（相对 ``cache_dir``）。
EMBED_CACHE_FILE = "embeddings.jsonl"
#: 判同决策缓存文件名（相对 ``cache_dir``）。
DECISION_CACHE_FILE = "decisions.jsonl"

#: weak 阻塞键的最大 posting；超过则整键跳过（否则 O(n^2) 爆炸）。
MAX_BLOCK_POSTINGS = 400
#: strong 阻塞键的最大 posting；超过说明该键无区分度（如 "cell"），跳过。
MAX_STRONG_POSTINGS = 2000

CROSS_TYPE_MAX = 3

WEAK_LEXICAL_FLOOR = 0.75
LOW_ENTROPY_FLOOR = 0.85
RELATED_PENALTY = 0.10

_DEFINITIVE_KINDS = frozenset({"n", "o", "x"})

_STOP = {
    "the", "and", "for", "with", "from", "into", "that", "this",
    "these", "those", "are", "was", "were", "has", "have", "had",
    "not", "but", "its", "their", "his", "her", "our", "your",
    "may", "can", "could", "should", "would", "also", "more",
}

__all__ = [
    "EMBED_CACHE_FILE",
    "DECISION_CACHE_FILE",
    "MAX_BLOCK_POSTINGS",
    "MAX_STRONG_POSTINGS",
    "CROSS_TYPE_MAX",
    "WEAK_LEXICAL_FLOOR",
    "LOW_ENTROPY_FLOOR",
    "RELATED_PENALTY",
    "obs_rows",
    "raw_ids",
    "ontology_ids",
    "tokens",
    "acronym",
    "name_entropy",
    "is_low_entropy",
    "block_keys",
    "same_identifier",
    "acronym_expands",
    "name_contains",
    "token_prefix_similarity",
    "name_pair_similarity",
    "token_set_overlap",
    "build_record",
    "EmbeddingCache",
    "DecisionCache",
    "iter_jsonl",
    "iter_jsonl_rows",
]

# --------------------------------------------------------------------------- #
# 通用小工具
# --------------------------------------------------------------------------- #
def sha16(value: Any) -> str:
    return C.sha16(str(value))

def iter_jsonl_rows(path: Path) -> Iterator[Dict[str, Any]]:
    """**流式**逐行产出 JSONL 行（生成器），跳过空行与坏行。"""
    if not path.is_file():
        return
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError as exc:  # pragma: no cover - 权限/锁问题
        logger.warning("[dedup] cannot read cache %s: %s", path, exc)
        return

def iter_jsonl(path: Path) -> List[Dict[str, Any]]:
    """（兼容入口）把 JSONL 读成列表；大文件请用 :func:`iter_jsonl_rows`。

    保留这个函数是因为测试/诊断脚本需要"一次拿到全部行"；正式缓存读取路径
    全部改成流式，不要在新代码里用它读大文件。
    """
    return list(iter_jsonl_rows(path))

def obs_rows(unit: Dict[str, Any], obs_by_id: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [obs_by_id[oid] for oid in (unit.get("observations") or []) if oid in obs_by_id]

def raw_ids(unit: Dict[str, Any], obs_by_id: Dict[str, Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    seen = set()
    for obs in obs_rows(unit, obs_by_id):
        rid = str(obs.get("raw_id") or "")
        if rid and rid not in seen:
            seen.add(rid)
            out.append(rid)
    return out

def ontology_ids(unit: Dict[str, Any], obs_by_id: Dict[str, Dict[str, Any]]) -> Set[str]:
    out = set()
    for obs in obs_rows(unit, obs_by_id):
        value = str((obs.get("normalization") or {}).get("ontology_id") or "").strip()
        if value:
            out.add(value)
    return out

# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
def tokens(text: str) -> List[str]:
    """按词切分（而不是按 name_key 切），让多词名进入真正的词级阻塞。"""
    out: List[str] = []
    for word in re.split(r"[^A-Za-z0-9]+", str(text or "")):
        token = C.name_key(word)
        if len(token) >= 3 and token not in _STOP:
            out.append(token)
    return out

def acronym(name: str) -> str:
    """只从真实大写/含数字的词取首字母缩写。

    ``reduced proliferation`` 和 ``estrogen receptor`` 都会拼出 ``er``，但它们是
    普通短语而不是缩写；用大小写筛掉这类碰撞，避免跨类型误召回。
    """
    words = [w for w in re.findall(r"[A-Za-z0-9]+", str(name or "")) if w]
    initials = [w[0] for w in words if w[0].isupper() or any(c.isdigit() for c in w)]
    if len(initials) < 2 or len(initials) != len(words):
        return ""
    letters = "".join(initials).lower()
    return letters if 2 <= len(letters) <= 8 else ""

def name_entropy(text: str) -> float:
    """名字字符的香农熵，用来识别 ``cell``／``p53`` 这类低信息量名称。"""
    cleaned = re.sub(r"[^a-z0-9]", "", C.name_key(text or ""))
    if not cleaned:
        return 0.0
    total = len(cleaned)
    return -sum(
        (count / total) * math.log2(count / total)
        for count in Counter(cleaned).values()
    )

def is_low_entropy(name: str) -> bool:
    """短名或字符重复度高：字面相似不能当证据，需要更高的字面下限。"""
    key = C.name_key(name)
    if len(key) < 6 and len(key.split()) < 2:
        return True
    return name_entropy(name) < 1.5

def block_keys(
    record: Dict[str, Any],
) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]:
    """返回 ``(strong, weak)`` 两路阻塞键。

    strong：完整名/前 4 字符/缩写/本体 id，是可信身份证据，不做整桶丢弃；
    weak：token/字符 trigram，只用于补充召回，posting 过大时整键跳过。
    """
    strong: Set[Tuple[str, str]] = set()
    weak: Set[Tuple[str, str]] = set()
    for name in [record["name"], *list(record.get("aliases") or [])]:
        key = C.name_key(name)
        if not key:
            continue
        strong.add(("n", key))
        if len(key) >= 4:
            strong.add(("p", key[:4]))
        acr = acronym(name)
        if acr:
            strong.add(("a", acr))
        for token in tokens(name)[:5]:
            weak.add(("t", token))
        for i in range(max(0, len(key) - 2)):
            weak.add(("g", key[i : i + 3]))
    for ontology_id in record.get("ontology_ids") or []:
        strong.add(("o", str(ontology_id)))
    return strong, weak

_IDENTIFIER = re.compile(r"^(?P<letters>[A-Za-z][A-Za-z\-]*?)[\-\s]?(?P<number>\d+)$")

def _digits(text: str) -> str:
    return "".join(re.findall(r"\d+", str(text or "")))

def acronym_expands(short: str, long: str) -> bool:
    """``IL-6`` 是否是 ``Interleukin-6`` 的缩写。

    先要求编号完全一致（IL-6 不得命中 IL-15），再要求长名的每个词首字母
    按顺序出现在短名里，且短名不能比首字母串长太多（挡住 ``CTan`` 这类
    恰好是子序列的普通词）。
    """
    short_text = str(short or "").strip()
    long_text = str(long or "").strip()
    if not short_text or not long_text:
        return False
    if _digits(short_text) != _digits(long_text):
        return False
    if not (any(c.isupper() for c in short_text) or any(c.isdigit() for c in short_text)):
        return False
    short_letters = re.sub(r"[^a-z]", "", C.name_key(short_text))
    long_words = re.findall(r"[A-Za-z0-9]+", long_text)
    if not 2 <= len(short_letters) <= 10 or len(long_words) < 2:
        return False
    initials = "".join(word[0].lower() for word in long_words if word[0].isalpha())
    if not initials:
        return False
    if len(short_letters) > len(initials) + 3:
        return False
    iterator = iter(short_letters)
    return all(char in iterator for char in initials)

def same_identifier(left: str, right: str) -> bool:
    """``IL-6`` / ``IL6`` / ``interleukin-6``：编号一致且字母前缀互相包含。"""
    left_match = _IDENTIFIER.match(C.name_key(left))
    right_match = _IDENTIFIER.match(C.name_key(right))
    if not left_match or not right_match:
        return False
    if left_match.group("number") != right_match.group("number"):
        return False
    left_prefix = left_match.group("letters")
    right_prefix = right_match.group("letters")
    return left_prefix.startswith(right_prefix) or right_prefix.startswith(left_prefix)

def name_contains(short: str, long: str) -> bool:
    """短名是否作为**完整词**出现在长名的开头或结尾（p53 / p53 protein）。"""
    short_lower, long_lower = str(short or "").lower().strip(), str(long or "").lower().strip()
    if len(short_lower) < 3 or not long_lower or short_lower == long_lower:
        return False
    if long_lower.startswith(short_lower):
        neighbour = long_lower[len(short_lower) : len(short_lower) + 1]
        if neighbour and not neighbour.isalnum():
            return True
    if long_lower.endswith(short_lower):
        neighbour = long_lower[-len(short_lower) - 1 : -len(short_lower)]
        if neighbour and not neighbour.isalnum():
            return True
    return False

def token_prefix_similarity(left_tokens: Sequence[str], right_tokens: Sequence[str]) -> float:
    """词级公共前缀（muscular / muscle），补足纯字符相似度的盲区。"""
    best = 0.0
    for left in left_tokens:
        for right in right_tokens:
            if len(left) < 5 or len(right) < 5:
                continue
            prefix = 0
            for left_char, right_char in zip(left, right):
                if left_char != right_char:
                    break
                prefix += 1
            if prefix >= 4 and prefix < min(len(left), len(right)):
                ratio = prefix / min(len(left), len(right))
                if ratio > best:
                    best = ratio
    return 0.60 + 0.30 * best if best >= 0.60 else 0.0

def token_set_overlap(left_tokens: Sequence[str], right_tokens: Sequence[str]) -> float:
    ta, tb = set(left_tokens), set(right_tokens)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))

def name_pair_similarity(bucket: Dict[str, Any], cand: Dict[str, Any]) -> Tuple[float, bool]:
    """名字层面的相似度；返回 ``(score, 是否命中同一别名)``。"""
    if bucket["alias_keys"] & cand["alias_keys"]:
        return 1.0, True
    best = token_set_overlap(bucket["tokens"], cand["tokens"])
    best = max(best, token_prefix_similarity(bucket["tokens"], cand["tokens"]))
    a, b = bucket["name_lower"], cand["name_lower"]
    if a and b:
        shorter, longer = sorted((len(a), len(b)))
        if shorter / longer >= 0.5:
            best = max(best, SequenceMatcher(None, a, b, autojunk=False).ratio())
    key_a, key_b = C.name_key(bucket["name"]), C.name_key(cand["name"])
    if (
        name_contains(bucket["name"], cand["name"])
        or name_contains(cand["name"], bucket["name"])
    ):
        best = max(best, 0.90)
    if key_a and key_b and key_a != key_b:
        short_key, long_key = sorted((key_a, key_b), key=len)
        remainder = long_key.replace(short_key, "", 1)
        if (
            len(short_key) >= 3
            and short_key in long_key
            and len(short_key) / len(long_key) >= 0.5
            and re.search(r"[a-z]", remainder)
        ):
            best = max(best, 0.90)
    if bucket["acronyms"] & cand["alias_keys"] or cand["acronyms"] & bucket["alias_keys"]:
        best = max(best, 0.95)
    if (
        acronym_expands(bucket["name"], cand["name"])
        or acronym_expands(cand["name"], bucket["name"])
        or same_identifier(bucket["name"], cand["name"])
    ):
        best = max(best, 0.95)
    if best < 0.85:
        for left in bucket["alias_lowers"][:3]:
            for right in cand["alias_lowers"][:3]:
                if left == right:
                    return 1.0, True
                shorter, longer = sorted((len(left), len(right)))
                if longer and shorter / longer >= 0.5:
                    best = max(best, SequenceMatcher(None, left, right, autojunk=False).ratio())
    digits_a = "".join(re.findall(r"\d+", key_a))
    digits_b = "".join(re.findall(r"\d+", key_b))
    if digits_a and digits_b and digits_a != digits_b:
        best = min(best, 0.60)
    return best, False

def build_record(unit: Dict[str, Any], obs_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    identity = unit.get("identity") or {}
    canonical = unit.get("canonical") or {}
    name = str(canonical.get("name") or identity.get("name_key") or "")
    etype = C.canonical_type(identity.get("type") or canonical.get("type"))
    rows = obs_rows(unit, obs_by_id)
    aliases = list(identity.get("aliases") or [])
    for obs in rows:
        value = str(obs.get("name") or "").strip()
        if value and value not in aliases:
            aliases.append(value)
    if name and name not in aliases:
        aliases.insert(0, name)
    description = str(canonical.get("description") or "")
    if not description:
        description = next(
            (str(o.get("description") or "") for o in rows if o.get("description")),
            "",
        )
    alias_keys = {C.name_key(value) for value in aliases if C.name_key(value)}
    return {
        "id": str(unit["id"]),
        "name": name,
        "type": etype,
        "description": description,
        "aliases": aliases,
        "alias_keys": alias_keys,
        "alias_lowers": [str(value).lower() for value in aliases[:8] if value],
        "acronyms": {acr for value in aliases if (acr := acronym(value))},
        "name_lower": name.lower(),
        "tokens": tuple(dict.fromkeys(tokens(name))),
        "digits": _digits(name),
        "low_entropy": is_low_entropy(name),
        "obs_ids": [str(o.get("observation_id") or "") for o in rows],
        "ontology_ids": sorted(ontology_ids(unit, obs_by_id)),
    }

# --------------------------------------------------------------------------- #
# 缓存
# --------------------------------------------------------------------------- #
class EmbeddingCache:
    """嵌入缓存：JSONL（``k``=sha16(model|text)，``v``=float 列表）。"""

    def __init__(self, path: str | Path, *, model: str, refresh: bool = False):
        self.path = resolve_path(path)
        self.model = str(model or "")
        self._vectors: Dict[str, np.ndarray] = {}
        self._fh: Any = None
        #: 未落盘的条数；攒到 FLUSH_EVERY 才 flush 一次。全量缺 10 万条向量时，
        #: 每条都 flush 会让每次写都落到共享网络盘上，单这一项就能把

        self._dirty = 0
        self.flush_every = int(os.getenv("SPACEKG_EMBED_FLUSH_EVERY", "512") or 512)
        if refresh:
            return
        #: 流式读：只保留 float32 向量本身（全量 6 万实体约 250 MB），
        #: Avoid materialising the whole file as a dict list.
        for row in iter_jsonl_rows(self.path):
            key = str(row.get("k") or "")
            values = row.get("v")
            if not key or not isinstance(values, list) or not values:
                continue
            try:
                self._vectors[key] = np.asarray(values, dtype=np.float32)
            except (TypeError, ValueError):
                continue

    def key_of(self, text: str) -> str:
        return sha16(f"dedup-embed|{self.model}|{text}")

    def get(self, text: str) -> Optional[np.ndarray]:
        return self._vectors.get(self.key_of(text))

    def get_by_key(self, key: str) -> Optional[np.ndarray]:
        return self._vectors.get(key)

    def put(self, text: str, vector: np.ndarray) -> None:
        key = self.key_of(text)
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        self._vectors[key] = arr
        if self._fh is None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = self.path.open("a", encoding="utf-8", newline="\n")
            except OSError as exc:  # pragma: no cover - 只读盘/权限问题
                logger.warning("[dedup] embedding cache open failed: %s", exc)
                return
        try:
            self._fh.write(
                json.dumps({"k": key, "v": [round(float(x), 6) for x in arr]}, ensure_ascii=False) + "\n"
            )
            self._dirty += 1
            if self._dirty >= max(1, self.flush_every):
                self._fh.flush()
                self._dirty = 0
        except OSError as exc:  # pragma: no cover
            logger.warning("[dedup] embedding cache write failed: %s", exc)

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
            except OSError:  # pragma: no cover
                pass
            try:
                self._fh.close()
            except OSError:  # pragma: no cover
                pass
            self._fh = None

class DecisionCache:
    """判同决策缓存：JSONL（``k`` = judge 层生成的复合 key，``v`` = 决策）。"""

    _VALID = frozenset({"A", "B", "C", "D"})

    def __init__(self, path: str | Path, *, refresh: bool = False):
        self.path = resolve_path(path)
        self._data: Dict[str, Dict[str, Any]] = {}
        self._fh: Any = None
        if refresh:
            return
        for row in iter_jsonl_rows(self.path):
            key = str(row.get("k") or "")
            value = row.get("v") or {}
            if key and isinstance(value, dict) and str(value.get("decision") or "") in self._VALID:
                self._data[key] = value

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        value = self._data.get(key)
        if value is None or str(value.get("decision") or "") not in self._VALID:
            return None
        return value

    def put(self, key: str, value: Dict[str, Any]) -> None:
        if str(value.get("decision") or "") not in self._VALID or value.get("error"):
            return
        self._data[key] = value
        if self._fh is None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = self.path.open("a", encoding="utf-8", newline="\n")
            except OSError as exc:  # pragma: no cover
                logger.warning("[dedup] decision cache open failed: %s", exc)
                return
        try:
            self._fh.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")
            self._fh.flush()
        except OSError as exc:  # pragma: no cover
            logger.warning("[dedup] decision cache write failed: %s", exc)

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:  # pragma: no cover
                pass
            self._fh = None