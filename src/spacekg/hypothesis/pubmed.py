"""PubMed E-utilities 的最小封装：esearch + efetch。

只做三件事：拼查询、取 PMID、取标题/摘要/年份/期刊。去重按 PMID，顺序保持检索顺序
（esearch 的 relevance 排序），不在这里重排——截断策略由调用方决定。
"""
from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import httpx

ENV_PATH = Path(__file__).resolve().parents[3] / "config" / ".env"
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _env() -> dict[str, str]:
    out: dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


_ENV = _env()
API_KEY = os.getenv("PUBMED_API_KEY") or _ENV.get("PUBMED_API_KEY", "")
EMAIL = os.getenv("PUBMED_EMAIL") or _ENV.get("PUBMED_EMAIL", "")


@dataclass
class Article:
    pmid: str
    title: str
    abstract: str
    year: str
    journal: str

    def as_dict(self) -> dict:
        return {"pmid": self.pmid, "title": self.title, "abstract": self.abstract,
                "year": self.year, "journal": self.journal}


def build_query(groups: Iterable[Iterable[str]], logic: str = "AND",
                start: str = "", end: str = "", mesh: bool = False) -> str:
    """把若干组词拼成 PubMed 查询：组内 OR，组间由 ``logic`` 连接，末尾加日期与文章类型。

    每个词加 ``[TIAB]``（标题/摘要），默认不扩展到 MeSH——MeSH 覆盖不到新词。
    ``mesh=True`` 时每个词同时检索 ``[MeSH Terms]`` 与 ``[TIAB]``（核对“是否已有人做过”时
    需要它，因为老文献主要靠 MeSH 索引才能被召回）。
    """
    joiner = "OR" if str(logic).strip().upper() == "OR" else "AND"
    clauses = []
    for terms in groups:
        inner = []
        for term in ((t or "").strip() for t in terms):
            if not term:
                continue
            inner.append(f"{term}[TIAB]")
            if mesh:
                inner.append(f"{term}[MeSH Terms]")
        if inner:
            clauses.append("(" + " OR ".join(inner) + ")")
    query = f" {joiner} ".join(clauses)
    if start or end:
        query += f' AND ("{start or "1900/01/01"}"[PDAT] : "{end or "3000/12/31"}"[PDAT])'
    query += ' AND "journal article"[pt]'
    return query.strip()


def _params(extra: dict) -> dict:
    params = dict(extra)
    if API_KEY:
        params["api_key"] = API_KEY
    if EMAIL:
        params["email"] = EMAIL
    return params


def esearch_ids(query: str, retmax: int = 20, sort: str = "relevance") -> tuple[list[str], int]:
    """返回 (idlist, 命中总数)。命中总数用来判断这条查询本身是不是太窄。"""
    resp = httpx.get(BASE + "/esearch.fcgi",
                     params=_params({"db": "pubmed", "term": query, "retmax": retmax,
                                     "retmode": "json", "sort": sort}), timeout=60)
    resp.raise_for_status()
    payload = resp.json().get("esearchresult", {})
    return list(payload.get("idlist", [])), int(payload.get("count") or 0)


def esearch(query: str, retmax: int = 20, sort: str = "relevance") -> list[str]:
    return esearch_ids(query, retmax, sort)[0]


def efetch(pmids: list[str], *, attempts: int = 3) -> list[Article]:
    """取标题/摘要。NCBI 偶尔返回被截断的 XML，解析失败就重发（最多 attempts 次）。"""
    if not pmids:
        return []
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            resp = httpx.get(BASE + "/efetch.fcgi",
                             params=_params({"db": "pubmed", "id": ",".join(pmids),
                                             "retmode": "xml"}), timeout=180)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            break
        except (ET.ParseError, httpx.HTTPError) as exc:
            last = exc
            if attempt == attempts:
                raise
            time.sleep(1.5 * attempt)
    else:                                   # pragma: no cover - 上面的 raise 已覆盖
        raise last or RuntimeError("efetch 失败")

    out: list[Article] = []
    for art in root.findall("PubmedArticle"):
        med = art.find("MedlineCitation")
        if med is None:
            continue
        el = med.find("Article")
        if el is None:
            continue
        title = "".join(el.findtext("ArticleTitle") or "").strip()
        abs_el = el.find("Abstract")
        abstract = " ".join(t.text.strip() for t in abs_el.findall("AbstractText") if t.text) \
            if abs_el is not None else ""
        out.append(Article(
            pmid=med.findtext("PMID") or "",
            title=title,
            abstract=abstract,
            year=_year(el),
            journal=el.findtext("Journal/Title") or "",
        ))
    return out


def _year(article_el) -> str:
    y = article_el.findtext("Journal/JournalIssue/PubDate/Year")
    if y:
        return y
    medline = article_el.findtext("Journal/JournalIssue/PubDate/MedlineDate") or ""
    m = re.match(r"(\d{4})", medline)
    if m:
        return m.group(1)
    return article_el.findtext("ArticleDate/Year") or ""


def within_years(articles: list["Article"], end: str) -> tuple[list["Article"], list["Article"]]:
    """按 ``end``（YYYY/MM/DD）里的年份再筛一次，返回 (留下, 剔除)。

    PubMed 的 PDAT 过滤用的是出版日期，而 ``Article.year`` 取的是刊期年——一篇 2024 年
    电子预发表、刊期在 2025 年的论文会通过 PDAT 却显示 2025。冻结到 T0 时这个差异会让
    材料里混进 T0 之后的年份，所以按显示的年份再筛一遍，剔除的条目由调用方记账。
    """
    match = re.match(r"(\d{4})", (end or "").strip())
    if not match:
        return list(articles), []
    limit = int(match.group(1))
    kept, dropped = [], []
    for article in articles:
        year = str(article.year or "")
        if year.isdigit() and int(year) > limit:
            dropped.append(article)
        else:
            kept.append(article)
    return kept, dropped


def search_groups(groups: list[list[str]], *, logic: str = "AND", start: str = "",
                  end: str = "", retmax: int = 20, min_results: int = 3,
                  keep: int = 5) -> tuple[list["Article"], dict]:
    """Search one group of terms following BioDisco-style adaptive search:

    1. 先按 ``logic``（实际总是 AND）查 ``retmax`` 条；
    2. 命中不足 ``min_results`` 且组数 > 1 时，**把每个组拆开各自单查再合并**；
    3. 去重后**按年份从新到旧**排，留前 ``keep`` 篇。

    The final truncation keeps the most recent records.
    """
    term = build_query(groups, logic, start=start, end=end)
    ids, count = esearch_ids(term, retmax=retmax)
    articles = efetch(ids)
    widened = False
    if len(articles) < min_results and len(groups) > 1:
        widened = True
        extra: list[str] = []
        for group in groups:
            sub_ids, _ = esearch_ids(build_query([group], "OR", start=start, end=end),
                                     retmax=retmax)
            extra.extend(sub_ids)
        if extra:
            articles += efetch(extra)

    seen: set[str] = set()
    unique: list[Article] = []
    for article in articles:
        if article.pmid and article.pmid not in seen:
            seen.add(article.pmid)
            unique.append(article)
    unique.sort(key=lambda a: int(a.year) if str(a.year).isdigit() else 0, reverse=True)
    kept = unique[:keep]
    return kept, {"query": term, "count": count, "fetched": len(ids),
                  "widened": widened, "kept": len(kept)}


def collect(queries: list[str], *, exclude: Iterable[str] = (), per_query: int = 20,
            cap: int | None = None) -> list[Article]:
    """按查询依次取 PMID（每查询 ``per_query`` 篇），去重后统一 efetch；保持检索顺序。

    ``exclude`` filters PMIDs already shown to the model; ranks shift accordingly, so each call
    返回的都是新条目而不是重复条目。
    """
    skip = set(exclude)
    seen: list[str] = []
    for q in queries:
        for pmid in esearch(q, retmax=per_query + len(skip)):
            if pmid in skip or pmid in seen:
                continue
            seen.append(pmid)
            if cap is not None and len(seen) >= cap:
                return efetch(seen)
    return efetch(seen)