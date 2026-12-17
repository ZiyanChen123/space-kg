"""Literature-grounded critique, material supplementation and hypothesis refinement."""
from __future__ import annotations

from ..common import slug

import json
import re
from datetime import date
from pathlib import Path

from .. import prompts, pubmed
from ..llm import LLM

METRICS = ("novelty", "relevance", "significance", "verifiability")
T0 = "2024/12/31"
_PMID_RE = re.compile(r"\b(\d{7,8})\b")

def _text_pmids(crit: dict) -> list[str]:
    """从批评正文里机械抽出被提到的 PMID。

    模型常常把 PMID 写在理由里、却把 `published_pmids` 字段留空；这里不依赖它守格式，
    正文里出现的 7–8 位数字都当作候选，再拿去和本次召回集核对。
    """
    text = " ".join([str(crit.get("published_note") or "")]
                    + [str(crit.get(m, {}).get("rationale") or "") for m in METRICS])
    out: list[str] = []
    for m in _PMID_RE.finditer(text):
        pmid = m.group(1)
        if pmid not in out:
            out.append(pmid)
    return out

def _format_articles(articles: list[pubmed.Article]) -> str:
    if not articles:
        return "(no article found)"
    return "\n\n".join(f"[PMID {a.pmid} · {a.year}] {a.title} :: {a.abstract}" for a in articles)

def _queries(llm: LLM, hypothesis: str, weaknesses: str, n_queries: int) -> list[dict]:
    """把「假说 + 弱项」变成成对连接的查询词组（组间由调用方按 AND 拼）。"""
    plan = llm.chat_json(
        prompts.VERIFY_QUERY_SYSTEM,
        prompts.verify_query_user(hypothesis, weaknesses, n_queries))
    out = []
    for q in plan.get("queries") or []:
        groups = [[str(t).strip() for t in grp if str(t).strip()]
                  for grp in (q.get("groups") or [])]
        groups = [g for g in groups if g]
        if groups:
            out.append({"groups": groups, "notes": str(q.get("notes") or "").strip()})
    return out

def _search(llm: LLM, hypothesis: str, weaknesses: str, seen: set[str], *,
            n_queries: int, per_query: int, max_articles: int,
            start: str, end: str) -> tuple[list[dict], list[pubmed.Article]]:
    """每条查询各自走 :func:`pubmed.search_groups`；合并后去重、按总预算截断。"""
    queries = _queries(llm, hypothesis, weaknesses, n_queries)
    records: list[dict] = []
    picked: list[pubmed.Article] = []
    for q in queries:
        articles, meta = pubmed.search_groups(q["groups"], logic="AND", start=start, end=end,
                                              keep=per_query)
        meta["notes"] = q["notes"]
        records.append(meta)
        picked.extend(articles)

    fresh: list[pubmed.Article] = []
    got: set[str] = set()
    for article in picked:
        if article.pmid in seen or article.pmid in got:
            continue
        got.add(article.pmid)
        fresh.append(article)
    fresh.sort(key=lambda a: int(a.year) if str(a.year).isdigit() else 0, reverse=True)
    kept, dropped = pubmed.within_years(fresh, end)
    for q in records:
        q["dropped_by_year"] = len(dropped)
    return records, kept[:max_articles]

def _clamp(value: object) -> int:
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        return 0
    return max(0, min(5, n))

def critique(llm: LLM, direction: str, background: str, literature: str,
             hypothesis: str, known_pmids: set[str] | None = None) -> dict:
    raw = llm.chat_json(
        prompts.CRITIC_SYSTEM,
        prompts.critique_user(direction, background, literature, hypothesis))
    out = {}
    for metric in METRICS:
        rec = raw.get(metric) or {}
        out[metric] = {"score": _clamp(rec.get("score")),
                       "rationale": str(rec.get("rationale") or "").strip()}
    total = sum(out[m]["score"] for m in METRICS)
    out["overall"] = total
    out["already_published"] = bool(raw.get("already_published"))
    out["published_note"] = str(raw.get("published_note") or "").strip()
    known = known_pmids or set()
    cited = _text_pmids(out)
    out["published_pmids"] = cited
    out["pmid_in_retrieved"] = [p for p in cited if p in known]
    out["pmid_not_retrieved"] = [p for p in cited if p not in known]
    out["weak"] = [m for m in METRICS if out[m]["score"] <= 3]
    return out

def _query_line(q: dict, prefix: str = "查询") -> str:
    notes = f"  — {q['notes']}" if q.get("notes") else ""
    mark = "，已降级逐组查" if q.get("widened") else ""
    hit = f"（命中 {q.get('count', 0)} 篇 / 留 {q.get('kept', 0)} 篇{mark}）"
    return f"{prefix}：`{q.get('query', '')}`{hit}{notes}"

def critique_text(crit: dict) -> str:
    lines = [f"- {m}: {crit[m]['score']}/5 — {crit[m]['rationale']}" for m in METRICS]
    if crit.get("already_published"):
        lines.append(f"- already published: {crit.get('published_note', '')}")
    lines.append(f"- overall: {crit['overall']}/20 ({'weak: ' + ', '.join(crit['weak']) if crit['weak'] else 'no weak metric'})")
    return "\n".join(lines)

def refine(llm: LLM, hypothesis: str, critique_block: str, material: str) -> dict:
    raw = llm.chat_json(
        prompts.REFINE_SYSTEM,
        prompts.refine_user(hypothesis, critique_block, material))
    return {"statement": str(raw.get("statement") or "").strip() or hypothesis,
            "mechanism": str(raw.get("mechanism") or "").strip(),
            "prediction": str(raw.get("prediction") or "").strip(),
            "changed": bool(raw.get("changed")),
            "reason": str(raw.get("reason") or "").strip()}

def review(llm: LLM, hypothesis: str, critique_block: str, background: str) -> dict:
    """Critic 之后的决策层：诊断 + 决定补哪一路（graph / pubmed / background）。

    照 BioDisco 的 Reviewer，只搬可落地的部分：它的 DEPTH_OVERRIDE / RELS_OVERRIDE 需要
    “几跳”和“关系类型过滤”两种能力，我们的图没有，所以不输出。
    """
    raw = llm.chat_json(
        prompts.REVIEW_SYSTEM,
        prompts.review_user(hypothesis, critique_block, background))
    allowed = ("graph", "pubmed", "background")
    actions = [a for a in (str(x).strip().lower() for x in raw.get("actions") or [])
               if a in allowed]
    if not actions:
        actions = ["pubmed"]
    return {"diagnosis": str(raw.get("diagnosis") or "").strip(), "actions": actions}

def _entity_names(llm: LLM, text: str, limit: int = 12) -> list[str]:
    raw = llm.chat_json(prompts.ENTITY_SYSTEM, prompts.entity_user(text))
    out: list[str] = []
    for name in raw.get("entities") or []:
        name = str(name).strip()
        if name and name.lower() not in {x.lower() for x in out}:
            out.append(name)
    return out[:limit]

def graph_material(llm: LLM, record: dict, statement: str, mechanism: str,
                   show_new: int = 30, db=None,
                   include_hyperedges: bool = True) -> tuple[str, list[dict]]:
    """graph 动作：从假说里抽实体，接到原种子上一并重跑 PPR，只给没展示过的单元。"""
    from ..graph.linking import EntityIndex
    from ..graph.subgraph import render_units, run_subgraph

    sub = record.get("subgraph") or {}
    seeds = list(sub.get("seeds") or [])
    shown = {u["unit_id"] for u in sub.get("units") or []}
    if not seeds:
        return "", []

    names = _entity_names(llm, f"{statement} {mechanism}")
    if not names:
        return "", []
    linked = (EntityIndex(db=db) if db else EntityIndex()).link(names, top_k=len(names))
    extra_seeds = [n["entity_id"] for n in linked["nodes"]]
    new_seeds = seeds + [s for s in extra_seeds if s not in seeds]
    if len(new_seeds) == len(seeds):
        return "", []

    out = run_subgraph(new_seeds, top_units=len(shown) + show_new,
                       include_hyperedges=include_hyperedges,
                       **({"db": db} if db else {}))
    fresh = [u for u in out["units"] if u["unit_id"] not in shown][:show_new]
    if not fresh:
        return "", []
    return "New units from the knowledge graph:\n" + render_units(fresh), fresh

def run_verify(record: dict, *, rounds: int = 3, n_queries: int = 2, per_query: int = 10,
           max_articles: int = 20, start: str = "2015/01/01", end: str = T0,
           llm: LLM | None = None, db=None, include_hyperedges: bool = True) -> dict:
    """对每条假说做「检索 → 批评 → 补材料 → 改写 → 复评」，可迭代多轮。

    每轮的循环条件是还有弱项、且改写确实换了文本、且分数还在涨；涨不动就停（照 BioDisco
    的 Decision 语义，但不设绝对阈值——我们的分数区间在 8–15，阈值早停没有触发空间）。
    """
    llm = llm or LLM()
    direction = record.get("direction", "")
    background = record.get("background", "")

    results = []
    for i, hypo in enumerate(record.get("hypotheses") or [], 1):
        # 每条假说独立维护"已给过的 PMID"：前一条假说的检索不该让后一条只剩残羹。
        seen: set[str] = set()
        statement = hypo.get("statement", "")
        mechanism = hypo.get("mechanism", "")
        current = f"{statement} {mechanism}".strip()

        queries, articles = _search(llm, current, "", seen, n_queries=n_queries,
                                    per_query=per_query, max_articles=max_articles,
                                    start=start, end=end)
        seen |= {a.pmid for a in articles}
        lit_articles = list(articles)
        crit = critique(llm, direction, background, _format_articles(lit_articles),
                        current, {a.pmid for a in lit_articles})

        entry = {
            "index": i,
            "original": statement,
            "mechanism": mechanism,
            "prediction": hypo.get("prediction", ""),
            "units_used": hypo.get("units_used") or [],
            "queries": queries,
            "literature": [{"pmid": a.pmid, "year": a.year, "title": a.title}
                           for a in articles],
            "critique": crit,
            "rounds": [],
            "best": statement,
            "best_mechanism": mechanism,
            "best_prediction": hypo.get("prediction", ""),
            "best_score": crit["overall"],
            "best_version": "original",
        }

        for rnd in range(1, max(0, rounds) + 1):
            if not crit["weak"]:
                break
            plan = review(llm, current, critique_text(crit), background)
            weak_text = "\n".join(f"- {m}: {crit[m]['score']}/5 — {crit[m]['rationale']}"
                                  for m in crit["weak"])

            parts: list[str] = []
            new_queries, new_pmids, graph_ids = None, [], []
            if "pubmed" in plan["actions"]:
                new_queries, extra = _search(llm, current, weak_text, seen,
                                             n_queries=n_queries, per_query=per_query,
                                             max_articles=max_articles, start=start, end=end)
                seen |= {a.pmid for a in extra}
                new_pmids = [a.pmid for a in extra]
                have = {a.pmid for a in lit_articles}
                lit_articles += [a for a in extra if a.pmid not in have]
                parts.append("New literature:\n" + _format_articles(extra))
            if "graph" in plan["actions"]:
                graph_text, fresh_units = graph_material(
                    llm, record, current, mechanism, db=db,
                    include_hyperedges=include_hyperedges)
                if graph_text:
                    graph_ids = [u["unit_id"] for u in fresh_units]
                    parts.append(graph_text)
            if "background" in plan["actions"]:
                parts.append("Background (re-anchor):\n" + background)
            material = "\n\n".join(parts) if parts else "(no new material)"

            out = refine(llm, current, critique_text(crit), material)
            step = {"round": rnd, "review": plan, "supplement_queries": new_queries,
                    "refined_sources": new_pmids, "graph_units_added": graph_ids,
                    "refined": out["statement"], "refined_mechanism": out["mechanism"],
                    "refined_prediction": out["prediction"],
                    "changed": out["changed"], "reason": out["reason"]}
            if not out["changed"]:
                entry["rounds"].append(step)
                break

            new_text = f"{out['statement']} {out['mechanism']}".strip()
            recrit = critique(llm, direction, background, _format_articles(lit_articles),
                              new_text, {a.pmid for a in lit_articles})
            step["critique"] = recrit
            step["literature_size"] = len(lit_articles)
            entry["rounds"].append(step)

            if recrit["overall"] > entry["best_score"]:
                entry["best"] = out["statement"]
                entry["best_mechanism"] = out["mechanism"]
                entry["best_prediction"] = out["prediction"]
                entry["best_score"] = recrit["overall"]
                entry["best_version"] = f"round{rnd}"

            improved = recrit["overall"] > crit["overall"]
            current, crit = new_text, recrit
            mechanism = out["mechanism"] or mechanism
            if not improved:
                break

        results.append(entry)

    return {
        "direction": direction,
        "background": background,
        "rounds": rounds,
        "seed": llm.seed,
        "window": {"start": start, "end": end or "unbounded"},
        "n_hypotheses": len(results),
        "n_articles": len(seen),
        "hypotheses": results,
    }

def save(record: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{date.today():%Y%m%d}_{slug(record['direction'])}.verify"
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = [
        f"# 核验：{record['direction']}",
        "",
        f"- 文献窗口：{record['window']['start']} → {record['window']['end']}",
        f"- 假说 {record['n_hypotheses']} 条，检索到文献 {record['n_articles']} 篇",
        "",
    ]
    for h in record["hypotheses"]:
        crit = h["critique"]
        lines += [
            f"## {h['index']}. {crit['overall']}/20"
            + ("  ⚠ 已发表" if crit.get("already_published") else ""),
            "",
            f"**原始假说**：{h['original']}",
            "",
            critique_text(crit),
            "",
        ]
        if crit.get("published_note"):
            lines += [f"已发表说明：{crit['published_note']}", ""]
        if crit.get("published_pmids"):
            bad = crit.get("pmid_not_retrieved") or []
            note = f"引用 PMID：{', '.join(crit['published_pmids'])}"
            if bad:
                note += f"；其中 {len(bad)} 个不在本次召回里：{', '.join(bad)}"
            lines += [note, ""]
        for step in h.get("rounds") or []:
            rv = step.get("review") or {}
            lines += [f"### 第 {step['round']} 轮  路线：{', '.join(rv.get('actions') or [])}", ""]
            if rv.get("diagnosis"):
                lines += [f"诊断：{rv['diagnosis']}", ""]
            got = []
            if step.get("refined_sources"):
                got.append(f"新文献 {len(step['refined_sources'])} 篇")
            if step.get("graph_units_added"):
                got.append(f"图谱新单元 {len(step['graph_units_added'])} 个")
            if got:
                lines += ["补入：" + "，".join(got), ""]
            lines += [f"改写：{step.get('refined', '')}", ""]
            if step.get("reason"):
                lines += [f"理由：{step['reason']}", ""]
            rc = step.get("critique")
            if rc:
                lines += [f"复评 {rc['overall']}/20"
                          + ("  ⚠ 已发表" if rc.get("already_published") else ""), "",
                          critique_text(rc), ""]
        lines += [f"**采用：{h['best_version']}（{h['best_score']}/20）**", "",
                  h["best"], ""]
        if h.get("best_mechanism"):
            lines += [f"机制：{h['best_mechanism']}", ""]
        if h.get("best_prediction"):
            lines += [f"预测：{h['best_prediction']}", ""]
        if h["literature"]:
            lines += ["初检文献：" + "、".join(f"{a['pmid']}({a['year']})" for a in h["literature"]), ""]
        for q in h.get("queries") or []:
            lines += [_query_line(q)]
        lines += [""]

    md_path = out_dir / f"{stem}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path