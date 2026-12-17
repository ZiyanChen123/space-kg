# Scripts

Experiment scripts used to produce the processed results. They expect the full local data layout (`data/graph/...`, `runs/temporal/...`) and LLM/embedding credentials through environment variables (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`; see `config/.env.example`). These inputs are not included in the repository. Reviewers who only want to check the reported numbers can run the notebooks in `notebooks/`, which are self-contained.

## `hypothesis/`

| File | Purpose |
|---|---|
| `run_graph_hypothesis.py` | Hypergraph PPR arm: initial hypothesis generation and critic–refine verification (v41 protocol) |
| `run_rag_hypothesis.py` | Text RAG arm: same prompts and verification, bge-m3 retrieval over the frozen ≤2023 chunk pool |
| `run_binary_only_hypothesis.py` | Binary-only KG PPR arm: identical to the hypergraph arm with `include_hyperedges=False` |
| `compare_binary_only.py` | Three-arm comparison (Hypergraph vs Binary-only vs Text RAG) with paired tests |
| `v5_causal/run_causal.py` | v5 causal protocol: initial generation only, matched ~2,000-token material budget |
| `v5_causal/evaluate.py` | `Usrc_doc` computation from bge-m3 retrieval over the frozen pool (top-10 distinct documents) |
| `v5_causal/critic.py` | Critic scoring of the v5 arms (same prompt and frozen-pool top-10 literature) |
| `v5_causal/summary.py` | Paired summary of the v5 arms |
| `v5_causal/run_binary_only_2k.py` | Binary-only KG PPR under the v5 protocol (material tokens, Usrc, critic, three-arm summary) |
| `v5_causal/guardrail.py` | Topicality check `sim(H, direction)` for the v5 arms |

## `screening/`

| File | Purpose |
|---|---|
| `pubmed_screen.py` | Automated 2024–2026 PubMed screening of the 22 novel hypotheses: query generation, E-utilities search, deduplicated top-5 records, screening labels |

## `temporal/`

| File | Purpose |
|---|---|
| `t0_leiden_snapshot.py` | Independent ≤2023 Leiden topic snapshot from `data/graph/frozen/t0_2023.db`: per-window communities, core entities, and coverage of the eight hypothesis-generation directions |
