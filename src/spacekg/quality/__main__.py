#!/usr/bin/env python
"""图谱质量工具统一入口。"""

from __future__ import annotations
from spacekg.paths import ROOT  # noqa: E402

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from .data import ChunkStore, Graph, load_graph, stats
from .probes import BinaryProbe, HyperProbe, aggregate, covered, norm, probe_metrics

def sample_units(g: Graph, n: int = 50) -> List[Dict[str, Any]]:
    out = []
    for e in g.edges:
        if e.source_files:
            out.append({"kind": "binary", "id": e.id, "evidence": e.evidence,
                        "source_files": e.source_files})
    for h in g.hyperedges:
        if h.source_files:
            out.append({"kind": "hyper", "id": h.id, "evidence": h.evidence,
                        "source_files": h.source_files})
    step = max(1, len(out) // n) if out else 1
    return out[::step][:n]

def run_inventory(args: argparse.Namespace) -> int:
    chunks = ChunkStore(Path(args.processed_chunks), Path(args.eval_chunks))
    rows = []
    for spec in [x.strip() for x in args.graphs.split(",") if x.strip()]:
        try:
            g = load_graph(spec)
        except FileNotFoundError as exc:
            rows.append({"method": spec.split("=")[0], "status": "missing", "error": str(exc)})
            continue
        st = stats(g)
        units = sample_units(g)
        hit = aligned = with_evidence = 0
        unaligned = 0
        for u in units:
            ps, pst = chunks.resolve(u["source_files"], method=g.name, limit=2)
            if pst.get("entries", 0) and pst.get("resolved", 0):
                hit += 1
            if ps and any(p.source.startswith("eval:") for p in ps):
                unaligned += 1
            text = " ".join(p.text for p in ps)
            if u["evidence"]:
                with_evidence += 1
                if text and covered(text, u["evidence"]):
                    aligned += 1
        rows.append({
            "method": g.name, "status": "ok",
            "nodes": st["nodes"], "edges": st["edges"], "hyperedges": st["hyperedges"],
            "hyperedge_mean_arity": st["hyperedge_mean_arity"],
            "typed_node_rate": st["typed_node_rate"],
            "edge_provenance_rate": st["edge_provenance_rate"],
            "hyper_provenance_rate": st["hyper_provenance_rate"],
            "cross_doc_edges": st["cross_doc_edges"],
            "cross_doc_hyperedges": st["cross_doc_hyperedges"],
            "sampled_units": len(units),
            "chunk_hit_rate": round(hit / len(units), 3) if units else None,
            "evidence_available_rate": round(with_evidence / len(units), 3) if units else None,
            "evidence_alignment_rate": round(aligned / with_evidence, 3) if with_evidence else None,
            "eval_fallback_units": unaligned,
        })
    payload = {"graphs": rows,
               "processed_chunks_dir": str(args.processed_chunks),
               "processed_chunks_exists": Path(args.processed_chunks).is_dir(),
               "eval_chunks_exists": Path(args.eval_chunks).is_file()}
    (ROOT / args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'method':10s} {'status':7s} {'nodes':>7s} {'edges':>7s} {'hyper':>6s} "
          f"{'prov':>6s} {'chunk':>6s} {'align':>6s} {'xdoc':>5s}")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['method']:10s} {r['status']:7s} {r.get('error','')}")
            continue
        print(f"{r['method']:10s} {'ok':7s} {r['nodes']:7d} {r['edges']:7d} {r['hyperedges']:6d} "
              f"{r['edge_provenance_rate']:6.2f} {r['chunk_hit_rate'] or 0:6.2f} "
              f"{r['evidence_alignment_rate'] or 0:6.2f} {r['cross_doc_edges']:5d}")
    print(f"wrote {ROOT / args.out}")
    return 0

def load_questions(args: argparse.Namespace) -> List[Dict[str, Any]]:
    out = []
    if args.gold_crossdoc:
        base = ROOT / "data/eval_local"
        for name in ("crossdoc20_final.jsonl", "crossdoc_subagent_clean.jsonl"):
            p = base / name
            if not p.is_file():
                continue
            for line in p.open(encoding="utf-8"):
                if not line.strip():
                    continue
                x = json.loads(line)
                docs = x.get("docs") or []
                if isinstance(docs, str):
                    docs = json.loads(docs)
                obligations = []
                if x.get("fact_a_quote"):
                    obligations.append({"id": "a", "quote": x["fact_a_quote"],
                                        "chunk_id": x.get("fact_a_chunk_id") or ""})
                if x.get("fact_b_quote"):
                    obligations.append({"id": "b", "quote": x["fact_b_quote"],
                                        "chunk_id": x.get("fact_b_chunk_id") or ""})
                out.append({"qid": x.get("id"), "question": x.get("question"),
                            "docs": docs, "obligations": obligations,
                            "set": "crossdoc" if name.startswith("crossdoc20") else "hard"})
    if args.questions:
        p = Path(args.questions)
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            x = json.loads(line)
            out.append({"qid": x.get("id") or x.get("qid"), "question": x["question"],
                        "docs": x.get("docs") or [], "obligations": x.get("obligations") or [],
                        "set": x.get("set", "custom")})
    return out

def run_audit(args: argparse.Namespace) -> int:
    from .token_count import load_calibration

    graphs: List[Graph] = []
    for spec in [x.strip() for x in args.graphs.split(",") if x.strip()]:
        try:
            graphs.append(load_graph(spec))
        except FileNotFoundError as exc:
            print(f"[skip] graph not found: {exc}", flush=True)
    if not graphs:
        print("[fail] no graphs loaded")
        return 1
    questions = load_questions(args)
    if not questions:
        print("[warn] no questions; graph stats only")
    chunks = ChunkStore(Path(args.processed_chunks), Path(args.eval_chunks))
    calibration = load_calibration(args.token_calibration)
    probes = [x.strip() for x in args.probes.split(",") if x.strip()]

    graph_rows = [stats(g) for g in graphs]
    probe_rows = []
    for g in graphs:
        for probe_name in probes:
            P = BinaryProbe if probe_name == "binary" else HyperProbe
            probe = P(g, chunks, max_units=args.max_units,
                      max_passages=args.max_passages, max_chars=args.max_chars,
                      calibration=calibration)
            for q in questions:
                res = probe.probe(q["question"])
                res.trace["qid"] = q["qid"]
                row = probe_metrics(res, q["obligations"], q.get("docs"))
                row["set"] = q.get("set", "")
                row["question"] = q["question"]
                row["seeds"] = res.seeds
                row["unit_ids"] = [u.id for u in res.units]
                row["passage_ids"] = [p.chunk_id for p in res.passages]
                probe_rows.append(row)
                print(f"{g.name:10s} {probe_name:6s} {q['qid']:8s} "
                      f"any={row['fact_recall_any']} src={row['fact_recall_source']} "
                      f"tok={row['tokens_est']} u={row['n_units']} p={row['n_passages']}", flush=True)

    agg = aggregate(probe_rows)
    payload = {"graph_stats": graph_rows, "probe_aggregate": agg,
               "n_questions": len(questions), "n_probe_rows": len(probe_rows)}
    (ROOT / args.out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    with (ROOT / args.out_json.replace(".json", "_rows.jsonl")).open("w", encoding="utf-8") as f:
        for r in probe_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lines = ["# Graph quality and common-probe results", "",
             "## Graph statistics", "",
             "| method | nodes | edges | hyperedges | hyper rate | mean arity | n-ary rate | unary | binary | typed nodes | edge prov | hyper prov | cross-doc edges | cross-doc hyper | dup hyper | rel vocab |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in graph_rows:
        lines.append(
            f"| {r['method']} | {r['nodes']} | {r['edges']} | {r['hyperedges']} | "
            f"{r['hyperedge_rate']} | {r['hyperedge_mean_arity']} | {r['nary_hyperedge_rate']} | "
            f"{r['unary_hyperedges']} | {r['binary_hyperedges']} | {r['typed_node_rate']} | "
            f"{r['edge_provenance_rate']} | {r['hyper_provenance_rate']} | {r['cross_doc_edges']} | "
            f"{r['cross_doc_hyperedges']} | {r['duplicate_hyper_rate']} | {r['relation_vocab']} |")
    lines += ["", "## Common probes", "",
              "| method/probe | n | fact recall (any) | fact recall (source) | doc recall | unit provenance | tokens (calibrated) | units | hyperedges |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in sorted(agg.items()):
        lines.append(
            f"| {k} | {v['n']} | {v['fact_recall_any']} | {v['fact_recall_source']} | "
            f"{v['doc_recall']} | {v['unit_provenance_rate']} | {v['tokens_est']} | "
            f"{v['n_units']} | {v['n_hyperedges']} |")
    (ROOT / args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {ROOT / args.out_json}, {ROOT / args.out_json.replace('.json', '_rows.jsonl')}, {ROOT / args.out_md}")
    return 0

SKIP = {"build_summary.json", "manifest.json"}

def _records(raw_dir: Path) -> List[Dict[str, Any]]:
    rows = []
    for path in sorted(raw_dir.glob("*.json")):
        if path.name in SKIP or path.name.endswith(".error.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        st = data.get("statistics") or {}
        rows.append({
            "paper": path.stem,
            "prompt": int(st.get("prompt_tokens") or 0),
            "completion": int(st.get("completion_tokens") or 0),
            "total": int(st.get("total_tokens") or 0),
            "calls": int(st.get("llm_calls") or 0),
            "seconds": float(st.get("processing_time_seconds") or 0.0),
            "partial": bool(st.get("partial")),
        })
    return rows

def _summary(label: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    totals = {key: sum(r[key] for r in rows)
              for key in ("prompt", "completion", "total", "calls", "seconds")}
    totals["papers"] = n
    totals["partial"] = sum(1 for r in rows if r["partial"])
    totals["tokens_per_paper"] = round(totals["total"] / n, 1) if n else 0.0
    totals["seconds_per_paper"] = round(totals["seconds"] / n, 1) if n else 0.0
    if rows:
        totals["tokens_median"] = statistics.median(r["total"] for r in rows)
        totals["tokens_p90"] = sorted(r["total"] for r in rows)[
            min(n - 1, int(round(0.9 * (n - 1))))
        ]
    return {"raw_dir": label, **totals}

def run_build_tokens(args: argparse.Namespace) -> int:
    report = []
    for spec in args.raw:
        raw = Path(spec)
        if not raw.is_dir():
            print(f"[fail] raw dir missing: {raw}", file=sys.stderr)
            return 2
        rows = _records(raw)
        if not rows:
            print(f"[warn] no build records under {raw}", file=sys.stderr)
            continue
        summary = _summary(str(raw), rows)
        report.append({"summary": summary, "papers": rows})
        print(
            f"{raw}  papers={summary['papers']}  "
            f"prompt={summary['prompt']}  completion={summary['completion']}  "
            f"total={summary['total']}  calls={summary['calls']}  "
            f"tok/paper={summary['tokens_per_paper']}  "
            f"sec/paper={summary['seconds_per_paper']}  partial={summary['partial']}"
        )

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ok] wrote {out}")
    return 0 if report else 1

def total_of(stage: Dict[str, Any]) -> int:
    if not isinstance(stage, dict):
        return 0
    if "total" in stage:
        return int(stage.get("total") or 0)
    return int(stage.get("prompt") or 0) + int(stage.get("completion") or 0)

def run_check_tokens(args: argparse.Namespace) -> int:
    root = Path(args.directory)
    files = sorted(root.glob("*.jsonl"))
    if not files:
        print(f"[fail] no jsonl under {root}")
        return 1
    bad = 0
    print(f"{'arm':16s} {'rows':>4s} {'retrieval':>10s} {'generation':>11s} {'audit':>8s} {'err':>4s}")
    for f in files:
        rows = [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()]
        if not rows:
            print(f"{f.stem:16s} {0:4d}  (empty)")
            continue
        ret = gen = aud = err = 0
        missing = 0
        zero_gen = 0
        for r in rows:
            toks = r.get("tokens")
            if not isinstance(toks, dict):
                missing += 1
                continue
            ret += total_of(toks.get("retrieval", {}))
            gen += total_of(toks.get("generation", {}))
            aud += total_of(toks.get("audit", {}))
            if r.get("error"):
                err += 1
            elif args.require_generation and total_of(toks.get("generation", {})) == 0:
                zero_gen += 1
        print(f"{f.stem:16s} {len(rows):4d} {ret:10d} {gen:11d} {aud:8d} {err:4d}")
        if missing:
            print(f"  [fail] {missing} rows missing tokens")
            bad += 1
        if zero_gen:
            print(f"  [fail] {zero_gen} non-error rows have zero generation tokens")
            bad += 1
    if bad:
        print("[result] FAIL")
        return 1
    print("[result] OK")
    return 0

def run_token_count(args: argparse.Namespace) -> int:
    from .token_count import DEFAULT_MODEL, calibrate

    texts = []
    for line in Path(args.texts).open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        texts.append(str(r.get("text") or ""))
        if len(texts) >= args.limit:
            break
    t0 = time.time()
    cal = calibrate(texts, model=args.model or DEFAULT_MODEL)
    payload = cal.as_dict()
    payload["calibrated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    payload["sample_texts"] = len(texts)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=1))
    print(f"elapsed {time.time() - t0:.1f}s")
    return 0

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="spacekg.quality", description="图谱质量工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inventory", help="图清点与 provenance 对齐")
    pi.add_argument("--graphs", required=True)
    pi.add_argument("--processed-chunks", default=str(ROOT / "data/processed/chunks"))
    pi.add_argument("--eval-chunks", default=str(ROOT / "data/eval_local/chunks.jsonl"))
    pi.add_argument("--out", default="graph_inventory.json")
    pi.set_defaults(func=run_inventory)

    pa = sub.add_parser("audit", help="图统计 + binary/hyper 探针")
    pa.add_argument("--graphs", required=True)
    pa.add_argument("--processed-chunks", default=str(ROOT / "data/processed/chunks"))
    pa.add_argument("--eval-chunks", default=str(ROOT / "data/eval_local/chunks.jsonl"))
    pa.add_argument("--questions", default="")
    pa.add_argument("--gold-crossdoc", action="store_true")
    pa.add_argument("--probes", default="binary,hyper")
    pa.add_argument("--max-units", type=int, default=8)
    pa.add_argument("--max-passages", type=int, default=10)
    pa.add_argument("--max-chars", type=int, default=16000)
    pa.add_argument("--token-calibration", default=str(ROOT / "data/eval_local/token_calibration.json"))
    pa.add_argument("--out-json", default="graph_quality.json")
    pa.add_argument("--out-md", default="graph_quality.md")
    pa.set_defaults(func=run_audit)

    pb = sub.add_parser("build-tokens", help="汇总 build token 账本")
    pb.add_argument("--raw", action="append", required=True)
    pb.add_argument("--json", default="")
    pb.set_defaults(func=run_build_tokens)

    pc = sub.add_parser("check-tokens", help="校验 QA 行 token 账本")
    pc.add_argument("directory")
    pc.add_argument("--require-generation", action="store_true")
    pc.set_defaults(func=run_check_tokens)

    pt = sub.add_parser("token-count", help="校准 tiktoken -> 服务端 token")
    pt.add_argument("--texts", default="data/eval_local/chunks.jsonl")
    pt.add_argument("--limit", type=int, default=20)
    pt.add_argument("--model", default="")
    pt.add_argument("--out", default="data/eval_local/token_calibration.json")
    pt.set_defaults(func=run_token_count)

    pv = sub.add_parser("validate", help="resolved bundle/DB 契约校验（透传到 validate_resolved）")
    pv.add_argument("--db", required=True)
    pv.add_argument("--raw", default="", help="可选：raw 目录，用于 evidence 保留检查")
    pv.set_defaults(func=run_validate)
    return ap


def run_validate(args) -> int:
    """Forward to ``validate_resolved.main()`` with a temporarily replaced sys.argv."""
    import sys

    from .validate_resolved import main as validate_main

    old_argv = sys.argv
    sys.argv = ["spacekg.quality.validate", "--db", str(args.db)]
    if getattr(args, "raw", ""):
        sys.argv += ["--raw", str(args.raw)]
    try:
        return int(validate_main() or 0)
    finally:
        sys.argv = old_argv

def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
