"""Intake stage: research direction and literature to background, entities and frontier directions."""
from __future__ import annotations

from ..common import slug, unique

import json
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

from spacekg.paths import ROOT

from .. import prompts, pubmed
from ..graph.linking import EntityIndex
from ..llm import LLM

_TOOLS = [
    {"type": "function", "function": {
        "name": "search_graph",
        "description": "Ask the knowledge graph about entity names. Returns nodes not yet "
                       "shown, continuing from below the previous cut.",
        "parameters": {"type": "object", "properties": {
            "entities": {"type": "array", "items": {"type": "string"},
                         "description": "Entity names to look up in the graph."}},
            "required": ["entities"]}}},
    {"type": "function", "function": {
        "name": "search_pubmed",
        "description": "Pull new abstracts for an area the entity list does not cover. "
                       "Already-sent PMIDs are skipped.",
        "parameters": {"type": "object", "properties": {
            "queries": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "groups": {"type": "array", "items": {
                        "type": "array", "items": {"type": "string"}}},
                    "logic": {"type": "string", "enum": ["AND", "OR"]}},
                "required": ["groups"]}}},
            "required": ["queries"]}}},
    {"type": "function", "function": {
        "name": "deliver",
        "description": "End the search and submit the retained nodes.",
        "parameters": {"type": "object", "properties": {
            "keep": {"type": "array", "items": {"type": "integer"},
                     "description": "Node numbers (#N) you retain, not names."},
            "background": {"type": "string",
                           "description": "The full background paragraph, self-contained."},
            "directions": {"type": "array", "items": {
                "type": "object",
                "properties": {"name": {"type": "string"},
                               "description": {"type": "string"},
                               "weight": {"type": "number"}}}}},
            "required": ["keep", "background"]}}},
]

@dataclass
class IntakeConfig:
    direction: str
    n_queries: int = 4
    max_abstracts: int = 40                  # 每轮 PubMed 取多少篇
    max_entities: int = 30                   # 实体清单上限，也是图节点预算上限
    max_directions: int = 4
    max_rounds: int = 6                      # 总请求轮数；3..max_rounds-1 为工具轮
    start_date: str = "2015/01/01"
    end_date: str = "2024/12/31"             # T0：假说生成侧的文献必须冻结在这里
    out_dir: Path = field(default_factory=lambda: ROOT / "runs" / "hypothesis_intake")

# ---------------------------------------------------------------- 小工具

def _format_abstracts(articles: list[pubmed.Article]) -> str:
    """给模型看的摘要文本：不带 PMID——去重是代码按 PMID 做的，模型用不到它。"""
    return "\n\n".join(f"[{a.year}] {a.title} :: {a.abstract}" for a in articles)

def _node_text(nodes: list[dict], offset: int = 0) -> str:
    """节点列表文本；行首 ``#N`` 是全局稳定编号（shown 的 1-based 位置）。

    不带 entity_id、不带分数：模型只按编号指认节点，分数它无法校准。
    """
    if not nodes:
        return "(no node)"
    lines = []
    for i, n in enumerate(nodes, 1 + offset):
        src = "、".join(n.get("from_inputs") or [])
        lines.append(f"#{i} {n['name']} ({n['type']})  from: {src}")
    return "\n".join(lines)

def _resolve_numbers(raw: list, shown: list[dict]) -> tuple[list[int], list[str], list]:
    """把模型给的下标换成节点名；返回 (保留的下标, 节点名, 无效项)。"""
    idxs: list[int] = []
    names: list[str] = []
    bad: list = []
    for value in raw or []:
        try:
            i = int(value)
        except (TypeError, ValueError):
            bad.append(value)
            continue
        if 1 <= i <= len(shown):
            if i not in idxs:
                idxs.append(i)
                names.append(shown[i - 1]["name"])
        else:
            bad.append(value)
    return idxs, names, bad

def _normalise(directions: list[dict]) -> list[dict]:
    """把模型给的权重归一化到合计为 1；权重缺失或非正时按条数均分。"""
    weights = []
    for rec in directions:
        try:
            w = float(rec.get("weight", 0))
        except (TypeError, ValueError):
            w = 0.0
        weights.append(w if w > 0 else 0.0)
    total = sum(weights)
    if total <= 0:
        weights = [1.0] * len(directions)
        total = float(len(directions))
    for rec, w in zip(directions, weights):
        rec["weight"] = round(w / total, 4)
    return directions

def _merge_directions(old: list[dict], new: list[dict]) -> list[dict]:
    """以新的一版为准；新版为空则保留旧的。"""
    if not new:
        return old
    return _normalise([dict(d) for d in new])

def _make_logger(path: Path | None) -> Callable[[dict], None]:
    if path is None:
        return lambda event: None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")          # 每次运行重写，不追加历史

    def write(event: dict) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    return write

def _queries_from(payload: list[dict], cfg: IntakeConfig) -> list[str]:
    out = []
    for q in payload or []:
        groups = [[str(t).strip() for t in grp if str(t).strip()]
                  for grp in (q.get("groups") or [])]
        groups = [g for g in groups if g]
        if groups:
            out.append(pubmed.build_query(groups, q.get("logic", "AND"),
                                          start=cfg.start_date, end=cfg.end_date))
    return out

# ---------------------------------------------------------------- 主流程

def run_intake(cfg: IntakeConfig, llm: LLM | None = None,
               trace_path: Path | None = None) -> dict:
    llm = llm or LLM()
    if trace_path is None:
        trace_path = cfg.out_dir / f"{date.today():%Y%m%d}_{slug(cfg.direction)}.trace.jsonl"
    log = _make_logger(trace_path)

    # --- 轮 1：出查询并检索 ------------------------------------------------
    plan = llm.chat_json(prompts.PLAN_SYSTEM, prompts.plan_user(cfg.direction, cfg.n_queries))
    queries = _queries_from(plan.get("queries") or [], cfg)
    if not queries:
        raise RuntimeError("轮 1 没有得到可用的 PubMed 查询")
    articles = pubmed.collect(queries, cap=cfg.max_abstracts)
    articles, dropped = pubmed.within_years(articles, cfg.end_date)
    if dropped:
        print(f"按刊期年剔除 T0 之后的条目 {len(dropped)} 篇", file=sys.stderr)
    if not articles:
        raise RuntimeError("PubMed 未返回任何摘要，检查查询或日期范围")
    seen_pmids = {a.pmid for a in articles}
    all_queries = list(queries)
    log({"turn": 1, "phase": "plan", "queries": queries, "pmids": sorted(seen_pmids)})

    # --- 轮 2：读摘要 ------------------------------------------------------
    read = llm.chat_json(
        prompts.READ_SYSTEM,
        prompts.read_user(cfg.direction, _format_abstracts(articles),
                          cfg.max_entities, cfg.max_directions),
    )
    background = (read.get("background") or "").strip()
    directions = _normalise([dict(d) for d in (read.get("directions") or [])])
    entities = unique(read.get("entities") or [])[: cfg.max_entities]
    try:
        budget = int(read.get("n_entities") or cfg.max_entities)
    except (TypeError, ValueError):
        budget = cfg.max_entities
    budget = max(1, min(budget, cfg.max_entities))
    log({"turn": 2, "phase": "read", "background": background,
         "entities": entities, "directions": directions, "n_entities": budget})

    # --- 图谱侧（不占轮次）------------------------------------------------
    index = EntityIndex()
    graph = index.link(entities, top_k=budget)
    shown = list(graph["nodes"])
    shown_ids = {n["entity_id"] for n in shown}
    asked: set[str] = set(entities)
    matched: set[str] = set(graph["inputs_matched"])
    log({"turn": 2, "phase": "graph", "n_candidates": graph["n_candidates"],
         "shown": [n["name"] for n in shown],
         "unmatched": [e for e in entities if e not in matched]})

    # --- 轮 3..max_rounds-1：工具模式 -------------------------------------
    kept_idx: list[int] = []
    kept_names: list[str] = []
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": prompts.ROAM_SYSTEM},
        {"role": "user", "content": prompts.roam_user(
            cfg.direction, background, directions, _node_text(shown), kept_idx)},
    ]
    delivered = False
    turn = 2
    for turn in range(3, cfg.max_rounds):
        msg = llm.chat_raw(messages, tools=_TOOLS)
        calls = msg.get("tool_calls") or []
        if not calls:
            log({"turn": turn, "phase": "roam", "event": "no_tool_call",
                 "content": msg.get("content") or ""})
            break
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         "tool_calls": calls})

        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name") or ""
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            result = ""

            if name == "search_graph":
                names = unique(args.get("entities") or [])
                if not names:
                    result = "No entity names given."
                else:
                    res = index.link(names, top_k=len(shown_ids) + budget)
                    fresh = [n for n in res["nodes"] if n["entity_id"] not in shown_ids][:budget]
                    start = len(shown)
                    shown.extend(fresh)
                    shown_ids |= {n["entity_id"] for n in fresh}
                    asked |= set(names)
                    matched |= set(res["inputs_matched"])
                    result = (_node_text(fresh, offset=start) if fresh else
                              "No new node above the cut for those names.")
                    log({"turn": turn, "phase": "roam", "tool": "search_graph",
                         "asked": names,
                         "new": [{"num": start + i, "name": n["name"]}
                                 for i, n in enumerate(fresh, 1)],
                         "unmatched": res["inputs_dropped"]})

            elif name == "search_pubmed":
                new_q = _queries_from(args.get("queries") or [], cfg)
                new_articles = (pubmed.collect(new_q, exclude=seen_pmids, cap=cfg.max_abstracts)
                                if new_q else [])
                new_articles, _ = pubmed.within_years(new_articles, cfg.end_date)
                seen_pmids |= {a.pmid for a in new_articles}
                all_queries.extend(new_q)
                result = (_format_abstracts(new_articles) if new_articles
                          else "No new abstract for those queries.")
                log({"turn": turn, "phase": "roam", "tool": "search_pubmed",
                     "queries": new_q, "pmids": [a.pmid for a in new_articles]})

            elif name == "deliver":
                kept_idx, kept_names, bad = _resolve_numbers(args.get("keep"), shown)
                background = (args.get("background") or background).strip()
                directions = _merge_directions(directions, args.get("directions") or [])
                delivered = True
                result = "Delivered."
                log({"turn": turn, "phase": "roam", "tool": "deliver",
                     "keep": kept_idx, "keep_names": kept_names,
                     "invalid": bad, "directions": directions})
            else:
                result = f"Unknown tool: {name}"

            messages.append({"role": "tool", "tool_call_id": call.get("id") or name,
                             "content": result})

        if delivered:
            break

    # --- 最后一轮：定稿（总是执行，保证输出形状固定）----------------------
    final = llm.chat_json(
        prompts.FINAL_SYSTEM,
        prompts.final_user(cfg.direction, background, directions, _node_text(shown),
                           kept_idx, cfg.max_entities),
    )
    final_idx, final_entities, rejected = _resolve_numbers(final.get("entities"), shown)
    final_idx = final_idx[: cfg.max_entities]
    final_entities = final_entities[: cfg.max_entities]
    final_background = (final.get("background") or background).strip()
    final_directions = _merge_directions(directions, final.get("directions") or [])
    log({"turn": cfg.max_rounds, "phase": "final", "numbers": final_idx,
         "entities": final_entities, "invalid": rejected,
         "background": final_background})

    return {
        "direction": cfg.direction,
        "window": {"start": cfg.start_date, "end": cfg.end_date or "unbounded"},
        "pubmed": {
            "n_queries": len(all_queries),
            "queries": all_queries,
            "n_fetched": len(seen_pmids),
            "n_used": len(seen_pmids),
            "pmids": sorted(seen_pmids),
        },
        "background": final_background,
        "entities": final_entities,
        "entity_numbers": final_idx,
        "directions": final_directions,
        "graph": {
            "n_shown": len(shown),
            "shown": [{"num": i, "entity_id": n["entity_id"], "name": n["name"], "type": n["type"]}
                      for i, n in enumerate(shown, 1)],
            "kept_by_reader": kept_idx,
            "rejected_numbers": rejected,
            "unmatched_inputs": sorted(asked - matched),
            "delivered_early": delivered,
        },
        "trace": str(trace_path),
    }

def save(record: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{date.today():%Y%m%d}_{slug(record['direction'])}"
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")

    g = record.get("graph") or {}
    kept_n = len(g.get("kept_by_reader") or [])
    keep_line = (f"- 图：给模型看过 {g.get('n_shown', 0)} 个节点；"
                 + (f"它中途交付，保留了 {kept_n} 个" if g.get("delivered_early")
                    else "轮次用完后由最后一轮定稿"))
    reject = g.get("rejected_numbers") or []
    if reject:
        keep_line += f"；{len(reject)} 个编号不在列表里，已剔除"
    lines = [
        f"# {record['direction']}",
        "",
        f"- 窗口：{record['window']['start']} → {record['window']['end']}",
        f"- PubMed：{record['pubmed']['n_queries']} 条查询，取到 {record['pubmed']['n_fetched']} 篇",
        keep_line,
        "",
        "## 背景",
        "",
        record["background"],
        "",
        "## 实体（定稿，均为图节点）",
        "",
        "、".join(record["entities"]),
        "",
        "## 关键方向",
        "",
        "| 方向 | 权重 | 说明 |",
        "| --- | ---: | --- |",
    ]
    for d in record["directions"]:
        lines.append(f"| {d.get('name', '')} | {d.get('weight', 0):.3f} | {d.get('description', '')} |")
    if g.get("unmatched_inputs"):
        lines += ["", "## 未被图认下的输入实体", "",
                  "、".join(g["unmatched_inputs"])]
    md_path = out_dir / f"{stem}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path