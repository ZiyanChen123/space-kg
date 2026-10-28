# -*- coding: utf-8 -*-
"""Fetch bibliographic metadata from OpenAlex for the newly added references."""
import json
import urllib.parse
import urllib.request

TITLES = {
    47: "Networks beyond pairwise interactions: Structure and dynamics",
    48: "Message Passing for Hyper-Relational Knowledge Graphs",
    49: "N-ary Relation Extraction using Graph-State LSTM",
    50: "A Survey of Link Prediction in N-ary Knowledge Graphs",
    51: "A survey on knowledge graphs: Representation, acquisition, and applications",
    52: "LLMs for Knowledge Graph Construction and Reasoning: Recent Capabilities and Future Opportunities",
    53: "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena",
    54: "FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation",
    55: "Hyper-KGGen: Skill-Driven Knowledge Hypergraph Generation",
    56: "LightRAG: Simple and Fast Retrieval-Augmented Generation",
    57: "Chain-of-Verification Reduces Hallucination in Large Language Models",
    58: "RAGAS: Automated Evaluation of Retrieval Augmented Generation",
    59: "AutoDiscovery: Open-ended Scientific Discovery with Bayesian Surprise",
    60: "NASA GeneLab: interfaces for the exploration of space omics data",
    61: "The Space Omics and Medical Atlas (SOMA) and international astronaut biobank",
}

BASE = "https://api.openalex.org/works"
out = {}
for rec, title in TITLES.items():
    q = urllib.parse.quote(title)
    url = f"{BASE}?search={q}&per-page=3&mailto=paper_revision@example.org"
    try:
        with urllib.request.urlopen(url, timeout=40) as f:
            data = json.load(f)
    except Exception as e:  # noqa: BLE001
        out[rec] = {"error": str(e), "query": title}
        continue
    cands = []
    for w in data.get("results", []):
        cands.append({
            "title": w.get("title"),
            "year": w.get("publication_year"),
            "doi": w.get("doi"),
            "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
            "authors": [a["author"]["display_name"] for a in w.get("authorships", [])],
            "biblio": w.get("biblio"),
            "type": w.get("type"),
        })
    out[rec] = {"query": title, "candidates": cands}

with open(".analysis_tmp/refmeta.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done", len(out))
