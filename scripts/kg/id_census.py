#!/usr/bin/env python
"""本体标识符核验的判据与统计（论文表 7 的「覆盖率 / 可解析率 / 正确率」三行）。

背景
----
这三行的数来自 ``data/reports/ours_id_check.json`` 与 ``karma_id_check.json``。生成它们的
脚本当初写在 ``/tmp`` 里，没进仓库，已经丢了 —— 也就是说 KARMA 只要重跑换图，这三行就
再也算不出来。本模块把**判据与统计**固化下来，让这三行可复算。

判据（逐字转录自核验明细里的 ``name_consistency_rule``）
--------------------------------------------------------
把实体名与本体 prefLabel 都转成小写 token 集合（去停用词、去标点）后：

1. 两者 ``strip().lower()`` 完全相等 → ``exact``；
2. 一方是另一方的子串 → ``substring``；
3. 否则算 Jaccard = |A∩B| / |A∪B|，``>= 0.34`` → ``partial``，否则 ``mismatch``。

一个标识符可能对应多个实体名，取最强的一档（``exact > substring > partial > mismatch``）。

统计口径
--------
- 分母 = ``resolved + not_found``（``unsupported`` 是命名空间没有公开校验接口，不计入）；
- ``correct_mapping`` = resolved 里 name_consistency 属于 ``exact/substring/partial`` 的；
- 「严格」口径把 ``substring`` 排除（只认 ``exact/partial``）。

与丢失的原实现差多少
--------------------
在冻结明细的 2375 行 resolved 记录上逐行回验（``--recheck-rule``）：**25 行（1.05%）不一致**。
已排除的原因：分词方式、停用词表、Jaccard 阈值、substring 规则开关 —— 网格搜索过一遍，
本模块用的组合就是最优（去掉 substring 规则会从 1% 掉到 20%，说明它在原实现里确实是规则之一）。
剩下的 25 行无法用 ``resolved_name`` 复现，例如 ``human`` vs ``Human`` 存盘判 ``mismatch``、
``pathway overlaps`` vs ``Pathway`` 也判 ``mismatch`` —— 在任何大小写不敏感的字符串规则下
这两条都该是 ``exact`` / ``substring``。可见原脚本对这约 1% 的行**比对的是另一个标签**，
而那个标签没有落盘。

因此：**本模块是一份口径明确的重新实现，不是逐位复刻。** 用它重算的绝对数会与原脚本
相差约 1 个百分点，两个系统（本系统 / KARMA）必须用同一个实现各算一遍再比较。

端到端验证（2026-10-15，在 ``data/final/kg_global_Q8.db`` 上跑全量 2887 个标识符）
----------------------------------------------------------------------------------------
与冻结明细 ``ours_id_check.json`` 相比：

- ``unsupported`` 桶**完全一致**（494 = 494）；
- 逐标识符 verdict 一致 **2856/2887 = 98.93%**，标签一致 2855/2887；
- 表 7 那三行的差别：可解析率 99.71% vs 99.66%、正确率 **92.58% vs 92.53%**（差 0.05 pp）。

差异集中在 BioPortal 的 search 回落那批前缀（BSA / COVIDO / CST / ID / IEV / IMR / CSP）——
原脚本是先 class 端点、再按本体 search、再 EBI OLS4，并在稍后做过一次"search 复核"
（明细里的 ``search_index_confirmation``，只复核了 260 行）；本模块只做一遍
class → 全局 search → OLS4，比它略宽松，因此多认出 5 个标识符。这个差别不影响论文那句
「92.5% vs 4.2%」的结论。

用法::

    # 复盘：读一份核验明细，重算 census 并与存盘值逐字段比对（不联网）
    python scripts/kg/id_census.py --replay data/reports/ours_id_check.json

    # 只重算判据：对每一行重跑 name_consistency，与存盘值比对（不联网）
    python scripts/kg/id_census.py --recheck-rule data/reports/ours_id_check.json

    # 核验一张新图（联网；BioPortal / NLM MeSH / NCBI Eutils 都免费）
    python scripts/kg/id_census.py --kg data/final/kg_global_Q8.db \
        --out data/reports/id_census_Q8.json --concurrency 4 --sleep 0.15

    # 小规模试跑：只验几个前缀，跑完与冻结明细逐条比对
    python scripts/kg/id_census.py --kg data/final/kg_global_Q8.db --only-prefix NCIT LNC MESH \
        --limit 3 --out /tmp/smoke.json --compare-with data/reports/ours_id_check.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kgstore import existing_kg_path, load_kg  # noqa: E402

#: 判据里说的「去停用词」。原脚本的词表没落盘，这里用同项目 BM25 分词器当年用的那份，
#: 并用 ``--recheck-rule`` 在存盘明细上逐行回验（不一致率 0 才算对）。
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "to",
        "for",
        "with",
        "and",
        "or",
        "by",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "is",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "not",
        "but",
        "its",
        "their",
        "which",
        "than",
        "into",
        "such",
        "can",
        "may",
        "also",
        "these",
        "those",
        "using",
        "as",
        "at",
    }
)

#: Jaccard 阈值（判据原文）
JACCARD_PARTIAL = 0.34

#: name_consistency 到「算不算正确映射」的映射（判据原文）
OK_MATCH = ("exact", "substring", "partial")
STRICT_MATCH = ("exact", "partial")

_RANK = {"exact": 3, "substring": 2, "partial": 1, "mismatch": 0, "n/a": -1}

_SPLIT_RE = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff]+")


def tokens(text: str) -> set:
    """小写、去标点、去停用词的 token 集合。"""
    out = set()
    for t in _SPLIT_RE.split(str(text or "").lower()):
        if t and t not in STOPWORDS:
            out.add(t)
    return out


def consistency_of(entity_name: str, label: str) -> str:
    """单个「实体名 vs 本体标签」的判定。"""
    a = str(entity_name or "").strip().lower()
    b = str(label or "").strip().lower()
    if not a or not b:
        return "mismatch"
    if a == b:
        return "exact"
    if a in b or b in a:
        return "substring"
    ta, tb = tokens(a), tokens(b)
    union = ta | tb
    if not union:
        return "mismatch"
    jac = len(ta & tb) / len(union)
    return "partial" if jac >= JACCARD_PARTIAL else "mismatch"


def name_consistency(entity_names: Sequence[str], label: str) -> str:
    """一个标识符可能对应多个实体名，取最强的一档。"""
    best = "n/a"
    for name in entity_names or []:
        got = consistency_of(name, label)
        if _RANK[got] > _RANK[best]:
            best = got
    return best


def summarize(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """把逐标识符记录汇总成表 7 那三行用到的计数与比例。"""
    rows = list(rows)
    verdict = {"resolved": 0, "not_found": 0, "error": 0, "unsupported": 0}
    for r in rows:
        v = str(r.get("verdict") or "")
        if v in verdict:
            verdict[v] += 1

    resolved = [r for r in rows if str(r.get("verdict")) == "resolved"]
    correct = sum(1 for r in resolved if r.get("name_consistency") in OK_MATCH)
    strict = sum(1 for r in resolved if r.get("name_consistency") in STRICT_MATCH)
    denom = verdict["resolved"] + verdict["not_found"]

    def pct(n: int) -> Optional[float]:
        return round(100.0 * n / denom, 2) if denom else None

    return {
        "total": len(rows),
        "exists": verdict["resolved"],
        "not_found": verdict["not_found"],
        "error": verdict["error"],
        "unsupported": verdict["unsupported"],
        "denominator": denom,
        "exists_rate_pct": pct(verdict["resolved"]),
        "not_found_rate_pct": pct(verdict["not_found"]),
        "correct_mapping": correct,
        "exists_but_wrong_entity": len(resolved) - correct,
        "correct_mapping_rate_pct": pct(correct),
        "effective_fabrication_rate_pct": (round(100.0 - pct(correct), 2) if denom else None),
        "correct_mapping_strict": strict,
        "strict_rate_pct": pct(strict),
        "strict_fabrication_pct": round(100.0 - pct(strict), 2) if denom else None,
    }


def load_rows(path: Path) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8")).get("rows") or []


# ---------------------------------------------------------------- ID 抽取

#: 命名空间没有公开校验接口的前缀（照录 frozen 明细里判 unsupported 的那批）。
#: ``<NO_PREFIX>`` = 既不是 IRI 也没带命名空间前缀的裸标识符（KARMA 的图里有这种）；
#: ``MIRDB`` = miRDB 没有公开机器接口。
PREFIX_UNSUPPORTED = frozenset(
    {"<OTHER_IRI>", "<URN>", "<FILE>", "<NO_PREFIX>", "gpc", "rgo", "MIRDB"}
)

#: 前缀 -> BioPortal 的 ontology acronym（大小写对不上时用）
BIOPORTAL_ALIAS = {"UniProt": "UNIPROT"}

#: 走 ``purl.obolibrary.org/obo/<PREFIX>_<LOCAL>`` 这套 IRI 形式的本体
OBO_PREFIXES = frozenset(
    {
        "GO",
        "CHEBI",
        "UBERON",
        "CL",
        "DOID",
        "PR",
        "SO",
        "ENVO",
        "MONDO",
        "HP",
        "NCBITaxon",
        "NCBIGene",
    }
)

_BP_ONT = "http://purl.bioontology.org/ontology/"
_OBO = "http://purl.obolibrary.org/obo/"


def split_id(raw: str) -> Tuple[str, str]:
    """把 IRI 拆成 ``(本体前缀, 裸标识符)``，与冻结明细里的 prefix/bare 一致。"""
    raw = str(raw or "").strip()
    # ``purl.bioontology.org/ontology/<ACR>/<bare>``：ACR 后面必须跟 "/"。
    # ``.../ontology/npo#NPO_1548``、``.../ontology/PMR.owl#Posturography`` 这种
    # 片段式 IRI 在原实现里落进 ``<OTHER_IRI>``。
    if raw.startswith(_BP_ONT):
        acr, sep, bare = raw[len(_BP_ONT) :].partition("/")
        if sep and "#" not in acr:
            return acr, bare
        return "<OTHER_IRI>", raw
    # ``purl.obolibrary.org/obo/<MOD>_<bare>``：MOD 后面必须跟 "_"；
    # ``.../obo/TEMP#251020000159`` 同样落 ``<OTHER_IRI>``。
    if raw.startswith(_OBO):
        mod, sep, bare = raw[len(_OBO) :].partition("_")
        if sep and "#" not in mod:
            return mod, bare
        return "<OTHER_IRI>", raw
    if raw.startswith("http://ncicb.nci.nih.gov/"):
        return "NCIT", raw.rsplit("#", 1)[-1]
    # 注意：``http://id.nlm.nih.gov/mesh/D001370`` 这种形式在原实现里落进 ``<OTHER_IRI>``
    # （判 unsupported）——只有 ``purl.bioontology.org/ontology/MESH/..`` 才当 MESH。
    # 这里照抄，别"顺手修好"（2887 行里有 11 行是这种）。
    if raw.startswith("urn:"):
        return "<URN>", raw
    if raw.startswith("file:"):
        return "<FILE>", raw
    if raw.startswith(("rgo:", "gpc:")):
        p, _, b = raw.partition(":")
        return p, b
    # 含 "://" 但形态不认识：整条落 ``<OTHER_IRI>``（本系统图里的 bhi.washington.edu、
    # data.loterre.fr 等）。必须在 CURIE 规则**之前**判掉，否则会被冒号切成两段。
    if "://" in raw:
        return "<OTHER_IRI>", raw
    # CURIE 形式 ``PREFIX:LOCAL``：KARMA 的 normalized_id 就是这种
    # （``MESH:D013265``、``NCBI:10785``、``GO:0042589``、``CHEBI:38760``）。
    if ":" in raw:
        p, _, b = raw.partition(":")
        if p and b:
            return p, b
    # 既不是 IRI 也没带命名空间：原实现记为 ``<NO_PREFIX>``（KARMA 里有 7 条这种）。
    return "<NO_PREFIX>", raw


def expand_curie(prefix: str, bare: str, raw: str) -> str:
    """给本体端点用的 IRI：已经是 IRI 就原样返回，是 CURIE 就展开成 IRI。

    本体端点（BioPortal class / EBI OLS4）要的是完整 IRI，而 KARMA 的图里存的是
    ``CHEBI:38760`` 这种 CURIE。OBO 系的本体走 ``purl.obolibrary.org/obo``，
    其余按 BioPortal 的 IRI 形式拼。
    """
    raw = str(raw or "").strip()
    if "://" in raw:
        return raw
    if prefix in OBO_PREFIXES:
        return f"http://purl.obolibrary.org/obo/{prefix}_{bare}"
    return f"http://purl.bioontology.org/ontology/{prefix}/{bare}"


# ---------------------------------------------------------------- 联网解析

BIOPORTAL = "https://data.bioontology.org"
MESH_API = "https://id.nlm.nih.gov/mesh"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
OLS4_API = "https://www.ebi.ac.uk/ols4/api/ontologies"

#: 前缀 -> EBI OLS4 的 ontology id（BioPortal 的 class 端点对这些本体不可用时兜底）
OLS4_ONTOLOGY = {
    "LNC": "loinc",
    "BSA": "bsa",
    "CHEBI": "chebi",
    "COVIDO": "covido",
    "ID": "id",
    "IEV": "iev",
    "IMR": "imr",
    "OGG": "ogg",
    "dinto": "dinto",
    "UPa": "upa",
    "WBPhenotype": "wbphenotype",
    "WBbt": "wbbt",
}

_UA = {"User-Agent": "space_kg-id-census/1.0"}

#: NCBI Eutils 的频率上限：不带 key 是 3 请求/秒，带 key 是 10 请求/秒。
#: 实测并发 4 + 0.15s 休眠（约 6.7 请求/秒）会让 KARMA 那 519 个 NCBI 标识符里
#: **389 个直接吃 429**，其中一部分被判成 error。这里全局串行限速（跨线程生效）。
EUTILS_MIN_INTERVAL_NO_KEY = 0.35
EUTILS_MIN_INTERVAL_KEY = 0.11
_eutils_lock = threading.Lock()
_eutils_last = [0.0]


def eutils_throttle(api_key: Optional[str] = None) -> None:
    """在跨线程的全局锁里保证 Eutils 的请求间隔不低于频率上限。"""
    interval = EUTILS_MIN_INTERVAL_KEY if api_key else EUTILS_MIN_INTERVAL_NO_KEY
    with _eutils_lock:
        gap = time.monotonic() - _eutils_last[0]
        if gap < interval:
            time.sleep(interval - gap)
        _eutils_last[0] = time.monotonic()


def _label_text(v: Any) -> str:
    """JSON-LD 的 label 可能是字符串，也可能是 ``{"@value": ...}``。"""
    if isinstance(v, dict):
        return str(v.get("@value") or "")
    return str(v or "")


def resolve_one(
    session,
    prefix: str,
    bare: str,
    raw: str,
    names: Sequence[str],
    bp_key: Optional[str],
    timeout: int = 25,
) -> Dict[str, Any]:
    """按前缀选接口解析一个标识符，返回一行记录（与冻结明细同形）。"""
    row: Dict[str, Any] = {
        "prefix": prefix,
        "raw": raw,
        "bare": bare,
        "verdict": "error",
        "resolved_name": "",
        "via": None,
        "route": None,
        "detail": {},
    }

    if prefix in PREFIX_UNSUPPORTED:
        row.update(
            verdict="unsupported",
            route="unsupported",
            detail={
                "ok": None,
                "unsupported": True,
                "note": f"命名空间 {prefix} 无可用公开校验接口",
            },
        )
        return row

    # ---- NLM MeSH ----
    if prefix == "MESH":
        try:
            r = session.get(f"{MESH_API}/{bare}.json", headers=_UA, timeout=timeout)
            if r.status_code == 404:
                return {**row, "verdict": "not_found", "route": "mesh", "via": "NLM-MeSH"}
            r.raise_for_status()
            j = r.json()
            return {
                **row,
                "verdict": "resolved",
                "route": "mesh",
                "via": "NLM-MeSH",
                "resolved_name": _label_text(j.get("label")),
                "detail": {
                    "ok": True,
                    "mesh_type": j.get("@type"),
                    "tree": j.get("treeNumber") or [],
                },
            }
        except Exception as e:  # noqa: BLE001
            return {
                **row,
                "route": "mesh",
                "via": "NLM-MeSH",
                "detail": {"ok": None, "err": f"{type(e).__name__}: {e}"[:200]},
            }

    # ---- NCBI Eutils ----
    if prefix.lower() in ("ncbitaxon", "ncbi"):
        db = "taxonomy" if prefix.lower() == "ncbitaxon" else "gene"
        ncbi_key = _ncbi_api_key()
        try:
            params = {"db": db, "id": bare, "retmode": "json"}
            if ncbi_key:
                params["api_key"] = ncbi_key
            r = None
            for attempt in range(3):
                eutils_throttle(ncbi_key)
                r = session.get(EUTILS, params=params, headers=_UA, timeout=timeout)
                if r.status_code != 429:
                    break
                time.sleep(1.0 * (attempt + 1))  # 429 退避重试，别直接判 error
            r.raise_for_status()
            res = (r.json().get("result") or {}).get(str(bare)) or {}
            if not res:
                return {
                    **row,
                    "verdict": "not_found",
                    "route": "ncbi_tax" if db == "taxonomy" else "ncbi",
                    "via": f"NCBI-Eutils({db})",
                }
            if db == "taxonomy":
                name = res.get("scientificname") or ""
                return {
                    **row,
                    "verdict": "resolved",
                    "route": "ncbi_tax",
                    "via": "NCBI-Eutils(taxonomy)",
                    "resolved_name": name,
                    "detail": {
                        "ok": True,
                        "db": db,
                        "taxonomy_name": name,
                        "taxonomy_ok": bool(res.get("status") == "active"),
                    },
                }
            return {
                **row,
                "verdict": "resolved",
                "route": "ncbi",
                "via": "NCBI-Eutils(esummary)",
                "resolved_name": res.get("name") or "",
                "detail": {
                    "ok": True,
                    "db": db,
                    "desc": res.get("description"),
                    "discontinued": bool(res.get("discontinued")),
                },
            }
        except Exception as e:  # noqa: BLE001
            return {
                **row,
                "route": "ncbi_tax" if db == "taxonomy" else "ncbi",
                "via": f"NCBI-Eutils({db})",
                "detail": {"ok": None, "err": f"{type(e).__name__}: {e}"[:200]},
            }

    # ---- EBI OLS4 -> BioPortal class 端点 -> 全局 search ----
    #
    # 次序有讲究：OLS4 在先，因为 BioPortal 的 CHEBI 镜像把 ``prefLabel`` 存成了 ID
    # 本身（实测 ``CHEBI:38760`` 的 prefLabel 就是字符串 "CHEBI_38760"），拿它去和实体名
    # 比对必定判 mismatch —— 这会凭空抬高「标识符错误率」。OLS4 给的是真名
    # （同一个条目 OLS4 返回 "mellein"）。BioPortal 只对 OLS4 没覆盖的本体兜底。
    iri = expand_curie(prefix, bare, raw)
    ols = OLS4_ONTOLOGY.get(prefix)
    errs: List[str] = []

    if ols:
        try:
            r = session.get(
                f"{OLS4_API}/{ols}/terms", params={"iri": iri}, headers=_UA, timeout=timeout
            )
            if r.status_code == 200:
                terms = (r.json().get("_embedded") or {}).get("terms") or []
                if terms:
                    return {
                        **row,
                        "verdict": "resolved",
                        "route": "bioportal",
                        "via": f"EBI-OLS4:{ols}",
                        "resolved_name": terms[0].get("label") or "",
                        "detail": {"ok": True},
                    }
            errs.append(f"ols4 {r.status_code}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"ols4 {type(e).__name__}")

    if bp_key:
        bp_acr = BIOPORTAL_ALIAS.get(prefix, prefix)
        try:
            r = session.get(
                f"{BIOPORTAL}/ontologies/{bp_acr}/classes/" + urllib.parse.quote(iri, safe=""),
                params={"apikey": bp_key},
                headers=_UA,
                timeout=timeout,
            )
            if r.status_code == 200:
                j = r.json()
                return {
                    **row,
                    "verdict": "resolved",
                    "route": "bioportal",
                    "via": f"BioPortal:{prefix}",
                    "resolved_name": j.get("prefLabel") or "",
                    "detail": {"ok": True, "obsolete": bool(j.get("obsolete"))},
                }
            errs.append(f"class {r.status_code}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"class {type(e).__name__}")

        # 录下的回落方法：全局 search（不带 ontologies），按 @id 完全相等命中
        try:
            q = (names[0] if names else "") or bare
            r = session.get(
                f"{BIOPORTAL}/search",
                params={"q": q, "pagesize": 50, "apikey": bp_key},
                headers=_UA,
                timeout=timeout,
            )
            if r.status_code == 200:
                hit = next(
                    (
                        it
                        for it in (r.json().get("collection") or [])
                        if str(it.get("@id") or "") in (raw, iri)
                    ),
                    None,
                )
                if hit:
                    return {
                        **row,
                        "verdict": "resolved",
                        "route": "bioportal",
                        "via": f"BioPortal-SEARCH:{prefix}",
                        "resolved_name": hit.get("prefLabel") or "",
                        "detail": {"ok": True, "search_confirmed": True},
                    }
            errs.append(f"search {r.status_code}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"search {type(e).__name__}")

    # 三条路都没命中：BioPortal 返回 404 视为不存在，其余算 error
    if any(e.endswith("404") for e in errs):
        return {
            **row,
            "verdict": "not_found",
            "route": "bioportal",
            "via": f"BioPortal:{prefix}",
            "detail": {"ok": False, "errs": errs},
        }
    return {
        **row,
        "route": "bioportal",
        "via": f"BioPortal:{prefix}",
        "detail": {"ok": None, "errs": errs or ["没有可用端点"]},
    }


def collect_ids(kg: Dict[str, Any]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """从 KG 里收出唯一标识符及其对应的实体名。"""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def add(raw: Any, name: Any, source: Any) -> None:
        raw = str(raw or "").strip()
        if not raw or raw.upper() in ("N/A", "UNMAPPED", "NONE"):
            return
        prefix, bare = split_id(raw)
        e = out.setdefault(
            (prefix, bare),
            {"raw": raw, "bare": bare, "prefix": prefix, "names": [], "occ": 0, "sources": {}},
        )
        e["occ"] += 1
        n = str(name or "").strip()
        if n and n not in e["names"]:
            e["names"].append(n)
        s = str(source or "").strip()
        if s:
            e["sources"][s] = e["sources"].get(s, 0) + 1

    for node in kg.get("knowledge_nodes") or []:
        props = node.get("properties") or {}
        add(node.get("normalized_id"), node.get("name"), props.get("normalization_source"))
    return out


def build_corpus(kg: Dict[str, Any], ids: Dict[Tuple[str, str], Dict[str, Any]]) -> Dict[str, Any]:
    nodes = kg.get("knowledge_nodes") or []
    na = sum(
        1
        for n in nodes
        if not str(n.get("normalized_id") or "").strip()
        or str(n.get("normalized_id") or "").strip().upper() in ("N/A", "UNMAPPED")
    )
    nodes_by_prefix: Dict[str, int] = {}
    uniq_by_prefix: Dict[str, int] = {}
    for (prefix, _bare), e in ids.items():
        nodes_by_prefix[prefix] = nodes_by_prefix.get(prefix, 0) + e["occ"]
        uniq_by_prefix[prefix] = uniq_by_prefix.get(prefix, 0) + 1
    non_na = len(nodes) - na
    return {
        "files": 1,
        "total_nodes": len(nodes),
        "na_nodes": na,
        "empty_nodes": 0,
        "non_na_nodes": non_na,
        "coverage_non_na_pct": round(100.0 * non_na / len(nodes), 4) if nodes else None,
        "unique_raw": len(ids),
        "prefix_dist_nodes": dict(sorted(nodes_by_prefix.items(), key=lambda x: -x[1])),
        "prefix_dist_unique": dict(sorted(uniq_by_prefix.items(), key=lambda x: -x[1])),
    }


def replay(rows: List[Dict[str, Any]], stored: Dict[str, Any]) -> Tuple[int, List[str]]:
    """用 summarize() 重算并与存盘 census 比对，返回 (不一致数, 明细行)。"""
    got = summarize(rows)
    bad: List[str] = []
    for k, v in got.items():
        if k == "denominator":
            continue
        if k in stored and stored[k] != v:
            bad.append(f"{k}: 重算={v} 存盘={stored[k]}")
    return len(bad), bad


def recheck_rule(rows: List[Dict[str, Any]]) -> Tuple[int, int, List[str]]:
    """对每行重跑 name_consistency，与存盘值比对。返回 (比对行数, 不一致数, 样例)。"""
    checked = mismatched = 0
    samples: List[str] = []
    for r in rows:
        if str(r.get("verdict")) != "resolved":
            continue
        label = r.get("resolved_name") or ""
        names = r.get("node_names") or []
        want = r.get("name_consistency")
        if want in (None, "n/a"):
            continue
        checked += 1
        got = name_consistency(names, label)
        if got != want:
            mismatched += 1
            if len(samples) < 10:
                samples.append(f"{names[:2]} vs {label!r}: 重算={got} 存盘={want}")
    return checked, mismatched, samples


def validate_split(rows: List[Dict[str, Any]]) -> Tuple[int, int, List[str]]:
    """用 split_id 重拆 frozen 明细里的 raw，与存盘的 prefix/bare 比对。"""
    bad = 0
    samples: List[str] = []
    for r in rows:
        p, b = split_id(r.get("raw"))
        if p != r.get("prefix") or b != r.get("bare"):
            bad += 1
            if len(samples) < 8:
                samples.append(
                    f"{str(r.get('raw'))[:70]} -> 重拆=({p},{b}) "
                    f"存盘=({r.get('prefix')},{r.get('bare')})"
                )
    return len(rows), bad, samples


def _load_bp_key(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    return _env_value("BIOPORTAL_API_KEY")


def _ncbi_api_key() -> Optional[str]:
    """NCBI Eutils 的 API Key（可选）。有 key 时限速放宽到 10 请求/秒。"""
    return _env_value("NCBI_API_KEY")


def _env_value(name: str) -> Optional[str]:
    env_file = ROOT / "config" / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith(name):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    import os

    return os.environ.get(name)


def run_live(args) -> int:
    import requests

    key = _load_bp_key(args.bp_key)
    if not key:
        print("警告：没有 BIOPORTAL_API_KEY，BioPortal 那条路会全部算 error")

    kg_path = Path(args.kg)
    if not kg_path.is_absolute():
        kg_path = ROOT / kg_path
    found = existing_kg_path(kg_path)
    if found is None:
        print(f"[ERR] KG 不存在: {kg_path}")
        return 2
    kg = load_kg(found)
    ids = collect_ids(kg)
    if args.only_prefix:
        want = set(args.only_prefix)
        ids = {k: v for k, v in ids.items() if k[0] in want}
    items = sorted(ids.items(), key=lambda kv: kv[0])
    if args.limit:
        items = items[: args.limit]
    print(f"待核验 {len(items)} 个唯一标识符（并发 {args.concurrency}）")

    session = requests.Session()
    state = {"done": 0}

    def work(item):
        (prefix, bare), e = item
        row = resolve_one(session, prefix, bare, e["raw"], e["names"], key, timeout=args.timeout)
        row.update(
            {
                "node_occurrences": e["occ"],
                "node_names": e["names"],
                "normalized_names": e["names"],
                "declared_source": e["sources"],
            }
        )
        row["name_consistency"] = (
            "n/a"
            if row["verdict"] != "resolved"
            else name_consistency(e["names"], row["resolved_name"])
        )
        row["strict_verdict"] = row["verdict"]
        state["done"] += 1
        if state["done"] % 50 == 0:
            print(f"  {state['done']}/{len(items)}")
        if args.sleep:
            time.sleep(args.sleep)
        return row

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        rows = list(ex.map(work, items))

    out = {
        "mode": "live",
        "id_field": "knowledge_nodes[].normalized_id  (IRI) ; 由 properties.normalization_source 声明本体",
        "corpus": build_corpus(kg, ids),
        "name_consistency_rule": {
            "rule": "小写 token 集合（去停用词、去标点）后：完全相等 exact；一方是另一方子串 substring；"
            "否则 Jaccard >= 0.34 partial，否则 mismatch；一个 ID 取最强的一档。",
            "ok_match_for_correct_mapping": list(OK_MATCH),
            "strict_match": list(STRICT_MATCH),
            "note": "本实现是对丢失原脚本的重新实现，绝对数会差约 1 个百分点；"
            "两个系统须用同一实现各算一遍再比较。",
        },
        "rows": rows,
        "headline": {"census": summarize(rows)},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    s = out["headline"]["census"]
    print(f"已写 {args.out}")
    print(
        f"  resolved={s['exists']} not_found={s['not_found']} error={s['error']} "
        f"unsupported={s['unsupported']}"
    )
    print(f"  可解析率={s['exists_rate_pct']}%  正确率={s['correct_mapping_rate_pct']}%")
    return 0


def compare_with_frozen(rows: List[Dict[str, Any]], frozen_path: Path) -> int:
    """小规模试跑后：把新解析的行与冻结明细逐标识符比对。"""
    frozen = {(r["prefix"], r["bare"]): r for r in load_rows(frozen_path)}
    same_v = same_n = same_c = miss = 0
    diffs: List[str] = []
    for r in rows:
        f = frozen.get((r["prefix"], r["bare"]))
        if not f:
            miss += 1
            continue
        if r["verdict"] == f["verdict"]:
            same_v += 1
        if (r["resolved_name"] or "").strip() == (f["resolved_name"] or "").strip():
            same_n += 1
        if r["name_consistency"] == f["name_consistency"]:
            same_c += 1
        if r["verdict"] != f["verdict"] or (r["resolved_name"] or "") != (f["resolved_name"] or ""):
            if len(diffs) < 15:
                diffs.append(
                    f"({r['prefix']},{r['bare']}) "
                    f"新={r['verdict']}/{r['resolved_name']!r} "
                    f"冻结={f['verdict']}/{f['resolved_name']!r} via={r['via']}"
                )
    n = max(len(rows), 1)
    print(f"\n与冻结明细比对 {len(rows)} 行（冻结里没有 {miss} 行）")
    print(f"  verdict 一致 {same_v}/{n}   标签一致 {same_n}/{n}   判据一致 {same_c}/{n}")
    for d in diffs:
        print("   ", d)
    return 0 if same_v == len(rows) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="本体标识符核验的判据、统计与联网解析")
    ap.add_argument(
        "--replay",
        metavar="CHECK_JSON",
        help="读核验明细，重算 census 并与存盘 headline.census 逐字段比对（不联网）",
    )
    ap.add_argument(
        "--recheck-rule",
        dest="recheck",
        metavar="CHECK_JSON",
        help="对每行重跑 name_consistency，与存盘值比对（不联网）",
    )
    ap.add_argument(
        "--validate-split",
        dest="validate_split",
        metavar="CHECK_JSON",
        help="用 split_id 重拆 raw，与存盘 prefix/bare 比对（不联网）",
    )
    ap.add_argument("--kg", help="要核验的全局 KG（联网解析）")
    ap.add_argument("--out", default="data/reports/id_census.json", help="输出明细路径")
    ap.add_argument("--limit", type=int, default=0, help="只核验前 N 个（小规模试跑用）")
    ap.add_argument("--only-prefix", nargs="+", default=None, help="只核验这些本体前缀")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=25, help="单个 HTTP 请求超时（秒）")
    ap.add_argument("--sleep", type=float, default=0.0, help="每个请求后的休眠（限流用）")
    ap.add_argument("--bp-key", default=None, help="BioPortal API Key（默认读 config/.env）")
    ap.add_argument(
        "--compare-with", default=None, metavar="CHECK_JSON", help="试跑后与冻结明细逐标识符比对"
    )
    args = ap.parse_args()

    if not any([args.replay, args.recheck, args.validate_split, args.kg]):
        ap.error("至少给一个 --replay / --recheck-rule / --validate-split / --kg")

    rc = 0
    if args.recheck:
        blob = json.loads(Path(args.recheck).read_text(encoding="utf-8"))
        checked, bad, samples = recheck_rule(blob.get("rows") or [])
        print(
            f"判据回验：比对 {checked} 行，不一致 {bad} 行 （{100.0 * bad / max(checked, 1):.2f}%）"
        )
        for s in samples:
            print("   ", s)
        if bad:
            rc = 1

    if args.validate_split:
        rows = load_rows(Path(args.validate_split))
        total, bad, samples = validate_split(rows)
        print(f"ID 拆分回验：{total} 行，不一致 {bad} 行（{100.0 * bad / max(total, 1):.2f}%）")
        for s in samples:
            print("   ", s)
        if bad:
            rc = 1

    if args.replay:
        blob = json.loads(Path(args.replay).read_text(encoding="utf-8"))
        rows = blob.get("rows") or []
        stored = ((blob.get("headline") or {}).get("census")) or {}
        n, bad = replay(rows, stored)
        print(f"census 复盘：{len(rows)} 行，比对字段不一致 {n} 处")
        for b in bad:
            print("   ", b)
        if not stored:
            print("   （明细里没有 headline.census，跳过比对）")
        elif n:
            rc = 1

    if args.kg:
        rc = max(rc, run_live(args))
        if args.compare_with:
            out = json.loads(Path(args.out).read_text(encoding="utf-8"))
            rc = max(rc, compare_with_frozen(out["rows"], Path(args.compare_with)))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
