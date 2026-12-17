# Processed results

This directory contains the processed summary files behind the quantitative results in the manuscript. No corpus text, raw graph databases, baseline outputs or per-question answer logs are included; see the "Data availability" section of the repository README.

## Layout

| Path | Content | Manuscript item |
|---|---|---|
| `graph/table2_scale_recomputed.json` | Recomputed graph-scale statistics for the full corpus and the 93-paper subset | Table 2 |
| `graph/full_main_stats.json`, `graph/ablation_main_stats.json` | Resolution-level counts (papers, entities, relations, hyperedges) | Table 2, Section 6.1 |
| `graph/full_main_report.json`, `graph/ablation_main_report.json` | Raw-to-canonical resolution reports (merge log, observation counts) | Section 6.1 |
| `graph/ablation_main_prune.json` | Graph pruning counts before/after | Section 6.3 |
| `graph/table_stats_current.json` | Per-configuration graph statistics (ablation P4_I1_C2, full, pruned) | Sections 6.1–6.3 |
| `graph/graph_basic_metrics_93.json` | Basic metrics of the 93-paper ablation graph | Section 6.1 |
| `graph/entity_type_stats.json` | Entity-type composition and active/pruned counts | Section 6.1 |
| `graph/graph_topology_metrics.json` | Node/degree/hyperedge topology statistics | Graph topology analysis |
| `graph/struct_recomputed.json` | Structural recomputation (projection connectivity) | Section 6.2 |
| `graph/frozen_t0_2023_meta.json` | Counts of the t0 = 2023-12-31 frozen graph | Section 6.8 |
| `qa/table8_table9_numbers.json` | Five-arm QA win rates, per-criterion scores, head-to-head matrix, judge agreement | Tables 8–9 |
| `qa/judge_full_summary.json` | Per-arm, per-criterion judge summary (win/tie/loss, sign-test p, 95% CI) | Tables 8–9 |
| `qa/paper_numbers2.json` | Pooled win/tie/loss counts and paired head-to-head rates | Table 8 |
| `relation_quality/t7_audit_summary.json` | Four-axis quality audit summary for 150 binary relations and 150 hyperedges | Table 7 |
| `relation_quality/t7_spec.json` | Audit counts per axis | Table 7 |
| `hypothesis/v5_FINAL_SUMMARY.json` | Hypergraph PPR vs Text RAG at ~2,000 tokens (v5 causal protocol) | Section 6.8 |
| `hypothesis/v5_graph_eval.json`, `hypothesis/v5_rag_eval.json` | Per-hypothesis `Usrc_doc` and top-10 source documents for the two v5 arms | Section 6.8 |
| `hypothesis/v5_critic/*.json` | Per-hypothesis Critic scores for the two v5 arms | Section 6.8 |
| `hypothesis/binary_only_2k_eval.json`, `hypothesis/binary_only_2k_critic/*.json` | Binary-only KG PPR arm (same protocol, hyperedges removed) | Section 6.8 |
| `hypothesis/THREE_ARM_SUMMARY.csv`, `.json` | Three-arm comparison with Wilcoxon tests and 10,000-resample cluster bootstrap 95% CIs | Table 12 |
| `hypothesis/material_stats.csv` | Measured material tokens and number of binary units per direction | Section 6.8 |
| `hypothesis/pubmed_screen_22.csv`, `.json` | Automated 2024–2026 PubMed screening of the 22 novel hypotheses (queries, top-5 hits, screening labels) | Section 6.8 |
| `temporal/t0_leiden_summary.csv` | Independent ≤2023 Leiden snapshot: communities per window (bipartite incidence) | Section 6.8 |
| `temporal/t0_leiden_summary_projection_sensitivity.csv` | Same snapshot with pairwise entity projection (sensitivity) | Section 6.8 |
| `temporal/t0_leiden_communities.csv`, `t0_leiden_core_entities.json` | Kept communities and their top-10 core entities | Section 6.8 |
| `temporal/t0_frontier_coverage*.csv` | Coverage of the 30 seed entities of each of the eight directions in the ≤2023 snapshot | Section 6.8 |
| `temporal/t0_leiden_meta.json` | Leiden and window parameters | Section 6.8 |

The notebooks in `notebooks/` read these files directly and recompute the reported summary numbers.
