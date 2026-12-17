"""Automated PubMed screening of post-cutoff literature for novel hypotheses."""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "pubmed_screen"
WORK = OUT / "work"
sys.path.insert(0, str(ROOT / "src"))

from spacekg.hypothesis import pubmed  # noqa: E402
from spacekg.hypothesis.llm import LLM  # noqa: E402

BRANCHES = ["sans", "immune", "bone", "cardio", "hematology", "microbiome", "muscle", "radiation"]
EXCLUDE = {("bone", 2), ("cardio", 1)}  # 1-based hypothesis index within branch
START, END = "2024/01/01", "2026/12/31"
TOP_K = 5
RETMAX = 20

QUERY_SYSTEM = """You are a biomedical information specialist building PubMed search queries to screen whether a candidate hypothesis has been tested or discussed in literature published in 2024–2026.

You are given one mechanistic hypothesis (statement, mechanism, prediction).

Task: produce 2 to 3 complementary PubMed queries that together cover the core entities and mechanism terms of the hypothesis. Each query is a list of term groups; terms inside a group are synonyms (OR); groups are joined with AND. A matching paper must contain at least one term from every group.

Rules:
- 2 to 4 groups per query; 1 to 4 short English terms per group (as they appear in titles and abstracts).
- Use core biomedical entities and mechanism terms from the hypothesis (genes, proteins, pathways, phenotypes, interventions, model systems).
- If the hypothesis is space-specific, include one group for the model/context (e.g. "spaceflight", "microgravity", "hindlimb unloading", "simulated microgravity") unless the hypothesis is explicitly about a ground analog.
- Keep abbreviations and compound names intact (e.g. Piezo1, SOST, RANKL, NHEJ, SANS, IJV).
- Do not use field tags, MeSH syntax, dates, or Boolean operators inside terms.
- Queries should be broad enough to retrieve related work but specific enough to avoid generic hits.

Return JSON only:
{"queries": [{"focus": "which link or aspect this query targets", "groups": [["term", "synonym"], ["term2"]]}]}"""

SCREEN_SYSTEM = """You are screening PubMed records retrieved for a candidate biomedical hypothesis. For each record, judge how relevant it is to the hypothesis as a test or discussion of its mechanism.

Labels:
- direct: directly tests or reports the core causal link / mechanism of the hypothesis (e.g. perturbation, intervention, or direct measurement of the predicted relationship).
- partial: addresses a substantial part of the mechanism or a closely related component, but not the full core claim.
- indirect: related context or background (review, tangential pathway, different model) without directly testing the hypothesis.
- unrelated: does not address the hypothesis.

Judge only from the title and abstract provided. Do not assume a paper supports the hypothesis just because it is on-topic; a paper can be relevant yet contradict or refine the hypothesis.

Return JSON only:
{"hits": [{"pmid": "...", "label": "direct|partial|indirect|unrelated", "rationale": "one short sentence"}]}"""

def _load_hypotheses() -> list[dict]:
    items = []
    for branch in BRANCHES:
        files = sorted((ROOT / "runs" / "temporal" / branch).glob("*.hypotheses.json"))
        if not files:
            raise RuntimeError(f"no hypotheses json for {branch}")
        d = json.loads(files[0].read_text(encoding="utf-8"))
        for i, h in enumerate(d["hypotheses"], 1):
            if (branch, i) in EXCLUDE:
                continue
            items.append({
                "hypothesis_id": f"{branch}_H{i}",
                "branch": branch,
                "index": i,
                "direction": d.get("direction", ""),
                "statement": h.get("statement", ""),
                "mechanism": h.get("mechanism", ""),
                "prediction": h.get("prediction", ""),
                "units_used": h.get("units_used") or [],
            })
    return items

def _hyp_text(h: dict) -> str:
    return (f"Statement: {h['statement']}\n\nMechanism: {h['mechanism']}\n\n"
            f"Prediction: {h['prediction']}")

class RetryLLM(LLM):
    def chat_raw(self, messages, *, tools=None, tool_choice="auto", max_tokens=4000):
        import time as _time
        last = None
        for attempt in range(5):
            try:
                return super().chat_raw(messages, tools=tools, tool_choice=tool_choice,
                                        max_tokens=max_tokens)
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < 4:
                    _time.sleep(2 * (attempt + 1))
        raise last  # type: ignore[misc]

def llm() -> LLM:
    return RetryLLM(seed=42)

def _chat_json_retry(system: str, user: str, *, max_tokens: int = 2500, attempts: int = 4) -> dict:
    last = None
    for k in range(attempts):
        try:
            return llm().chat_json(system, user, max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (k + 1))
    raise last  # type: ignore[misc]

def _clean_groups(raw_groups) -> list[list[str]]:
    groups = []
    for grp in raw_groups or []:
        if not isinstance(grp, (list, tuple)):
            continue
        terms = []
        for t in grp:
            t = str(t).strip().strip('"').strip("'")
            t = re.sub(r"\[(TIAB|MeSH Terms|tiab|mesh terms)\]", "", t).strip()
            if t and t.lower() not in {x.lower() for x in terms}:
                terms.append(t)
        if terms:
            groups.append(terms)
    return groups

def stage_queries(items: list[dict]) -> dict:
    WORK.mkdir(parents=True, exist_ok=True)
    cache_p = WORK / "queries.json"
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    for h in items:
        hid = h["hypothesis_id"]
        if hid in cache and cache[hid].get("queries"):
            continue
        user = _hyp_text(h) + "\n\nProduce 2 to 3 queries.\n\nJSON:"
        raw = _chat_json_retry(QUERY_SYSTEM, user, max_tokens=2500)
        queries = []
        for q in raw.get("queries") or []:
            groups = _clean_groups(q.get("groups"))
            if groups:
                queries.append({"focus": str(q.get("focus") or "").strip(),
                                "groups": groups})
        queries = queries[:3]
        if not queries:
            raise RuntimeError(f"no valid queries for {hid}: {raw}")
        cache[hid] = {"queries": queries}
        cache_p.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{hid}] {len(queries)} queries", flush=True)
    return cache

def build_query(groups: list[list[str]], start: str = START, end: str = END) -> str:
    clauses = []
    for terms in groups:
        inner = [f'"{t}"[TIAB]' if (" " in t or "-" in t) else f"{t}[TIAB]" for t in terms]
        clauses.append("(" + " OR ".join(inner) + ")")
    return f"({' AND '.join(clauses)}) AND (\"{start}\"[PDAT] : \"{end}\"[PDAT])"

def build_query_any(groups: list[list[str]], start: str = START, end: str = END) -> str:
    """Widened fallback: OR across groups (same date window)."""
    clauses = []
    for terms in groups:
        inner = [f'"{t}"[TIAB]' if (" " in t or "-" in t) else f"{t}[TIAB]" for t in terms]
        clauses.append("(" + " OR ".join(inner) + ")")
    return f"({' OR '.join(clauses)}) AND (\"{start}\"[PDAT] : \"{end}\"[PDAT])"

def _text(el) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""

def _esearch(term: str, retmax: int = RETMAX) -> tuple[list[str], int]:
    last = None
    for k in range(5):
        try:
            return pubmed.esearch_ids(term, retmax=retmax, sort="relevance")
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (k + 1))
    raise last  # type: ignore[misc]

def efetch_full(pmids: list[str], *, attempts: int = 3) -> list[dict]:
    if not pmids:
        return []
    last = None
    root = None
    for k in range(1, attempts + 1):
        try:
            resp = httpx.get(pubmed.BASE + "/efetch.fcgi",
                             params=pubmed._params({"db": "pubmed", "id": ",".join(pmids),
                                                    "retmode": "xml"}), timeout=120)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * k)
    if root is None:
        raise last  # type: ignore[misc]

    out = []
    for art in root.findall("PubmedArticle"):
        med = art.find("MedlineCitation")
        if med is None:
            continue
        el = med.find("Article")
        if el is None:
            continue
        pmid = _text(med.find("PMID"))
        title = _text(el.find("ArticleTitle"))
        journal = _text(el.find("Journal/Title")) or _text(el.find("Journal/ISOAbbreviation"))
        pubdate = ""
        pd_el = el.find("Journal/JournalIssue/PubDate")
        if pd_el is not None:
            year = _text(pd_el.find("Year"))
            month = _text(pd_el.find("Month"))
            day = _text(pd_el.find("Day"))
            medline = _text(pd_el.find("MedlineDate"))
            if year:
                pubdate = "-".join(x for x in (year, month, day) if x)
            elif medline:
                pubdate = medline
        if not pubdate:
            ad = el.find("ArticleDate")
            if ad is not None:
                pubdate = "-".join(x for x in (_text(ad.find("Year")), _text(ad.find("Month")),
                                               _text(ad.find("Day"))) if x)
        doi = ""
        for aid in art.findall("PubmedData/ArticleIdList/ArticleId"):
            if (aid.get("IdType") or "").lower() == "doi":
                doi = _text(aid)
                break
        abs_el = el.find("Abstract")
        abstract_parts = []
        if abs_el is not None:
            for t in abs_el.findall("AbstractText"):
                label = t.get("Label")
                txt = _text(t)
                if txt:
                    abstract_parts.append(f"{label}: {txt}" if label else txt)
        abstract = " ".join(abstract_parts)
        ptypes = [_text(p) for p in el.findall("PublicationTypeList/PublicationType")]
        out.append({"pmid": pmid, "title": title, "journal": journal, "pubdate": pubdate,
                    "doi": doi, "abstract": abstract, "publication_types": ptypes})
    # keep requested order
    by_id = {r["pmid"]: r for r in out}
    return [by_id[p] for p in pmids if p in by_id]

def stage_search(items: list[dict], qcache: dict) -> dict:
    WORK.mkdir(parents=True, exist_ok=True)
    cache_p = WORK / "hits.json"
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    for h in items:
        hid = h["hypothesis_id"]
        if hid in cache and cache[hid].get("hits") is not None:
            continue
        queries = qcache[hid]["queries"]
        per_query = []
        seen: list[str] = []
        for q in queries:
            term = build_query(q["groups"])
            ids, count = _esearch(term)
            time.sleep(0.4)
            rec = {"focus": q["focus"], "groups": q["groups"], "query": term,
                   "count": count, "retrieved": len(ids), "widened": False,
                   "widened_query": "", "widened_count": 0}
            if count < 3 and len(q["groups"]) > 1:
                # adaptive widening (same as verify.search_groups): OR across groups, same date range
                wterm = build_query_any(q["groups"])
                wids, wcount = _esearch(wterm)
                time.sleep(0.4)
                rec.update({"widened": True, "widened_query": wterm, "widened_count": wcount})
                ids = ids + [x for x in wids if x not in ids]
            per_query.append(rec)
            for pid in ids:
                if pid not in seen:
                    seen.append(pid)
        top_ids = seen[:TOP_K]
        articles = efetch_full(top_ids)
        time.sleep(0.4)
        cache[hid] = {"per_query": per_query, "n_unique_total": len(seen),
                      "top_pmids": top_ids, "hits": articles}
        cache_p.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{hid}] counts={[q['count'] for q in per_query]} unique={len(seen)} "
              f"top={len(articles)}", flush=True)
    return cache

def stage_screen(items: list[dict], hcache: dict) -> dict:
    WORK.mkdir(parents=True, exist_ok=True)
    cache_p = WORK / "screen.json"
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    for h in items:
        hid = h["hypothesis_id"]
        hits = hcache[hid]["hits"]
        if not hits:
            cache[hid] = {"labels": {}, "note": "no_hits"}
            continue
        if hid in cache and cache[hid].get("labels") and len(cache[hid]["labels"]) == len(hits):
            continue
        recs = []
        for a in hits:
            recs.append(f"PMID {a['pmid']} | {a['title']} | {a['journal']} | {a['pubdate']}\n"
                        f"Abstract: {(a['abstract'] or '(no abstract)')[:1200]}")
        user = (_hyp_text(h) + "\n\nRetrieved 2024–2026 records:\n\n" + "\n\n".join(recs)
                + "\n\nLabel every record.\n\nJSON:")
        raw = _chat_json_retry(SCREEN_SYSTEM, user, max_tokens=1500)
        labels = {}
        for r in raw.get("hits") or []:
            pmid = str(r.get("pmid") or "").strip()
            if pmid:
                labels[pmid] = {"label": str(r.get("label") or "").strip().lower(),
                                "rationale": str(r.get("rationale") or "").strip()}
        for a in hits:
            labels.setdefault(a["pmid"], {"label": "unlabeled", "rationale": ""})
        cache[hid] = {"labels": labels}
        cache_p.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{hid}] screened {len(hits)} hits: "
              f"{ {p: v['label'] for p, v in labels.items()} }", flush=True)
    return cache

def _flag(hcache_rec: dict, screen_rec: dict) -> tuple[str, str]:
    hits = hcache_rec["hits"]
    if not hits:
        return ("no_hits",
                "No 2024–2026 record was retrieved by the predefined query set; "
                "this is NOT evidence that the hypothesis is falsified.")
    labels = [screen_rec.get("labels", {}).get(a["pmid"], {}).get("label", "unlabeled")
              for a in hits]
    if any(l in ("direct", "partial") for l in labels):
        return ("highly_relevant_candidate",
                "At least one retrieved record was screened as direct/partial support or test.")
    if any(l == "indirect" for l in labels):
        return ("indirect_only", "Only indirect/background records were screened.")
    return ("no_relevant_hit", "Retrieved records were screened as unrelated.")

def stage_export(items: list[dict], qcache: dict, hcache: dict, scache: dict) -> None:
    rows = []
    nested = []
    for h in items:
        hid = h["hypothesis_id"]
        hc = hcache[hid]
        sc = scache.get(hid, {"labels": {}})
        flag, note = _flag(hc, sc)
        rec = {
            "hypothesis_id": hid, "branch": h["branch"], "index": h["index"],
            "statement": h["statement"], "mechanism": h["mechanism"],
            "prediction": h["prediction"], "direction": h["direction"],
            "queries": hc["per_query"], "query_hit_counts": [q["count"] for q in hc["per_query"]],
            "n_unique_hits": hc["n_unique_total"], "top_pmids": hc["top_pmids"],
            "screen_flag": flag, "screen_note": note,
            "hits": [{**a, "screen_label": sc.get("labels", {}).get(a["pmid"], {}).get("label", "unlabeled"),
                      "screen_rationale": sc.get("labels", {}).get(a["pmid"], {}).get("rationale", "")}
                     for a in hc["hits"]],
        }
        nested.append(rec)
        queries_text = " || ".join(
            q["query"] + (f" [widened->{q['widened_count']}: {q['widened_query']}]"
                          if q.get("widened") else "")
            for q in hc["per_query"])
        widened_counts = ";".join(str(q.get("widened_count", 0)) for q in hc["per_query"])
        if not rec["hits"]:
            rows.append({
                "hypothesis_id": hid, "branch": h["branch"], "hypothesis_index": h["index"],
                "statement": h["statement"], "queries": queries_text,
                "query_hit_counts": ";".join(str(q["count"]) for q in hc["per_query"]),
                "widened_hit_counts": widened_counts,
                "n_unique_hits": hc["n_unique_total"], "hit_rank": "",
                "pmid": "", "title": "", "journal": "", "pubdate": "", "doi": "",
                "abstract": "", "screen_label": "", "screen_rationale": "",
                "screen_flag": flag, "screen_note": note,
            })
        for rank, a in enumerate(rec["hits"], 1):
            rows.append({
                "hypothesis_id": hid, "branch": h["branch"], "hypothesis_index": h["index"],
                "statement": h["statement"], "queries": queries_text,
                "query_hit_counts": ";".join(str(q["count"]) for q in hc["per_query"]),
                "widened_hit_counts": widened_counts,
                "n_unique_hits": hc["n_unique_total"], "hit_rank": rank,
                "pmid": a["pmid"], "title": a["title"], "journal": a["journal"],
                "pubdate": a["pubdate"], "doi": a["doi"], "abstract": a["abstract"],
                "screen_label": a["screen_label"], "screen_rationale": a["screen_rationale"],
                "screen_flag": flag, "screen_note": note,
            })
    cols = list(rows[0])
    with open(OUT / "22_hypotheses_pubmed_screen.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    meta = {
        "date_range": {"start": START, "end": END},
        "excluded_pre_cutoff_reported": ["bone_H2", "cardio_H1"],
        "n_hypotheses": len(nested),
        "n_hypotheses_zero_hits": sum(1 for r in nested if r["screen_flag"] == "no_hits"),
        "n_hypotheses_with_highly_relevant_candidate": sum(
            1 for r in nested if r["screen_flag"] == "highly_relevant_candidate"),
        "screen_flag_counts": {f: sum(1 for r in nested if r["screen_flag"] == f)
                               for f in ("no_hits", "highly_relevant_candidate", "indirect_only",
                                         "no_relevant_hit")},
        "caveat": ("Automated screening only. 'no_hits' means the predefined query set returned "
                   "no 2024–2026 PubMed record; it is NOT evidence of falsification. "
                   "'highly_relevant_candidate' means an LLM screen judged a retrieved record as "
                   "direct/partial; all labels require human verification."),
        "hypotheses": nested,
    }
    (OUT / "22_hypotheses_pubmed_screen.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} CSV rows / {len(nested)} hypotheses; flags={meta['screen_flag_counts']}")

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items = _load_hypotheses()
    print(f"hypotheses to screen: {len(items)}", flush=True)
    qcache = stage_queries(items)
    hcache = stage_search(items, qcache)
    scache = stage_screen(items, hcache)
    stage_export(items, qcache, hcache, scache)

if __name__ == "__main__":
    main()
