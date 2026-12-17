# SpaceHyperKG

SpaceHyperKG is a multi-agent framework for constructing a knowledge hypergraph from space biology literature. It extracts binary relations and n-ary hyperedges in parallel, treats hyperedges as first-class knowledge units, separates extraction from independent evaluation and iterative rectification, and anchors entities to ontologies for cross-paper integration. The resulting graph is used for mechanism question answering, temporal topic analysis, and time-constrained hypothesis generation.

This repository contains the source code, the processed result tables, and notebooks that reproduce the main quantitative results in the manuscript.

**Manuscript:** *SpaceHyperKG: A Multi-Agent Knowledge Hypergraph Framework for Space Biology* (under review).  
**Author:** Ziyan Chen, School of Biological Science and Medical Engineering, Southeast University, Nanjing, Jiangsu, China.

![SpaceHyperKG framework](figures/framework.svg)

*Figure 1. Overview of SpaceHyperKG. (a) Per-paper extraction and quality control: semantic preprocessing, parallel extraction of entities, binary relations and hyperedges, and decoupled evaluation and rectification. (b) Ontology-grounded integration of cross-paper entities. (c) Hyperedge-aware retrieval and evidence-constrained explanation.*

## Abstract

Space biology mechanisms involve multi-party interactions under spaceflight exposures that binary triples fragment and open-domain large language model (LLM) extractors leave unverified. We present SpaceHyperKG, a nine-agent knowledge hypergraph framework treating n-ary hyperedges as first-class units, decoupling extraction from verification and rectification, and anchoring entities via BioPortal. Across 1,835 papers, SpaceHyperKG comprises 53,526 canonical entities (47.1% directly ontology-resolvable; 49.2% inherited), 54,472 binary relations, and 14,739 hyperedges, with 74.3% of intra-hyperedge pairs absent from the binary layer. Iterative rectification reduces low-quality binary relations from 31.8% to 2.1% and hyperedges from 5.5% to 0.4%. On 125 mechanism QA questions, SpaceHyperKG ties LightRAG (0.576 vs. 0.576; 18% fewer tokens) and outperforms HyperGraphRAG (0.576 vs. 0.522; 26% fewer tokens), though all graph arms trail full-chunk StandardRAG (0.820). Under a time-frozen cutoff (t0 = 31 December 2023), hyperedges improve projected zero-shot temporal link prediction (+61% tail MRR). Across eight frontiers verified in a standalone ≤2023 Leiden snapshot, a ~2,000-token three-arm comparison shows both graph retrievers exceed text RAG in cross-document source diversity (Binary-only KG PPR Usrcdoc 0.2965 vs. 0.2703, pair p = 0.0254; Hypergraph PPR 0.2901 vs. 0.2703, p = 0.0484), with no incremental hyperedge gain over Binary-only (p = 0.1985). Automated 2024–2026 PubMed screening across 22 novel hypotheses yields direct/partial candidates for 18 (4 indirect-only), alongside six manually verified cases.

## Repository structure

```
space-kg/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── pyproject.toml
├── config/
│   ├── pipeline.yaml            # extraction pipeline configuration
│   └── .env.example             # required environment variables
├── src/spacekg/                 # core library
│   ├── kg/                      # per-paper construction, resolution, storage, pruning
│   ├── agents/                  # LLM agents: ingestion, extraction, normalization, evaluation, rectification
│   ├── dedup/                   # entity-level deduplication
│   ├── quality/                 # graph quality checks and token accounting
│   ├── evaluation/              # four-axis relation-quality evaluation
│   ├── reasoning/               # pairwise judging and agreement statistics
│   ├── tasks/                   # command-line tasks (chunking, audit, export)
│   ├── hypothesis/              # hypothesis generation with entity–unit PPR (graph arm)
│   ├── hypothesis_rag/          # text RAG arm and shared verification stages
│   ├── retrieval/               # chunk store and trajectory audit
│   ├── evalkit/                 # shared I/O and LLM helpers
│   └── data_prep/               # PubTator pre-annotation cache
├── scripts/
│   ├── hypothesis/              # hypothesis-arm runners and comparisons (incl. v5 causal protocol)
│   ├── screening/               # automated PubMed screening of novel hypotheses
│   └── temporal/                # independent ≤2023 Leiden snapshot
├── notebooks/                   # reproducibility notebooks (offline, use results/ only)
├── results/                     # processed summary tables and evaluation outputs
└── figures/                     # framework and algorithm figures
```

## Installation

Python 3.10 or later is required.

```bash
pip install -r requirements.txt
pip install -e .
```

For the notebooks only, `numpy`, `pandas`, `scipy`, `networkx` and `jupyter` are sufficient. Full pipeline execution additionally requires LLM and embedding endpoints, configured through environment variables (see `config/.env.example`).

## Reproducing the reported results

The notebooks read only files under `results/` and run without network access or API keys.

| Notebook | What it reproduces |
|---|---|
| `notebooks/01_graph_statistics.ipynb` | Graph scale, resolution counts, pruning and entity-type statistics (Table 2 and related summaries) |
| `notebooks/02_ppr_demo.ipynb` | Worked example of the directed entity–unit PPR operator on a small in-memory hypergraph, with and without hyperedges |
| `notebooks/03_qa_benchmark.ipynb` | Five-arm mechanism QA results, head-to-head win rates and judge agreement (Tables 8–9) |
| `notebooks/04_hypothesis_control_comparison.ipynb` | Three-arm ~2,000-token comparison (Hypergraph PPR vs Binary-only KG PPR vs Text RAG): `Usrc_doc`, Critic scores, Wilcoxon tests, cluster bootstrap 95% CIs (Table 12) |
| `notebooks/05_temporal_snapshot.ipynb` | Independent ≤2023 Leiden topic snapshot: communities per window, core entities and coverage of the eight hypothesis-generation directions |

Run them from the repository root:

```bash
jupyter notebook notebooks/
```

## Code overview

- **Construction (`spacekg.kg`, `spacekg.agents`, `spacekg.dedup`)** — per-paper raw extraction, relation normalization, entity deduplication and resolution into a canonical graph stored as JSONL bundles with a SQLite index (`spacekg.kg.storage.load_resolved_kg`).
- **Quality control (`spacekg.quality`, `spacekg.evaluation`)** — integrity checks, token accounting and the four-axis relation-quality evaluation (support, factuality, specificity, endpoint validity).
- **Retrieval and hypothesis generation (`spacekg.hypothesis`, `spacekg.hypothesis_rag`)** — entity linking, multi-source personalized PageRank on the directed entity–unit bipartite graph, hypothesis generation, literature-grounded Critic scoring, and refinement. `include_hyperedges=False` in `spacekg.hypothesis.graph.subgraph.run_subgraph` yields the Binary-only KG PPR control arm.
- **Evaluation (`spacekg.reasoning`, `spacekg.tasks`)** — pairwise blind judging with A/B order swapping, agreement statistics and auxiliary CLI tasks.

Command-line entry points follow the pattern `python -m spacekg.<module>` (for example `python -m spacekg.kg --help`).

## Data availability

The literature corpus, full knowledge graph, baseline outputs and per-question evaluation logs are not included in this repository because of size and third-party licensing. The processed summary tables and per-hypothesis evaluation records needed to reproduce the reported statistics are provided under `results/`. Requests for the full graph or additional intermediate artefacts can be sent to the corresponding author.

## Citation

If you use this code or the processed results, please cite the manuscript:

```bibtex
@article{chen2026spacehyperkg,
  title   = {SpaceHyperKG: A Multi-Agent Knowledge Hypergraph Framework for Space Biology},
  author  = {Chen, Ziyan},
  year    = {2026},
  note    = {Manuscript under review}
}
```

A machine-readable record is provided in `CITATION.cff`.

## License

This repository is released under the MIT License (see `LICENSE`).

## Contact

Ziyan Chen — School of Biological Science and Medical Engineering, Southeast University, Nanjing, China. Email: 220254069@seu.edu.cn
