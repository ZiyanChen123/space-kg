"""prompts.py — 所有Prompt模板"""

#: 假说输出的 JSON 结构 —— **生成与修正共用同一份**，两边不可能漂移。
HYPOTHESIS_JSON_SCHEMA = """{
    "conclusion": "one sentence that answers the question itself (if it asks which stage, name the stage)",
    "binary_relations": [
        {
            "head": "entity A (canonical name, must appear in the neighborhood information)",
            "relation": "relation type",
            "tail": "entity B",
            "confidence": 0.85,
            "evidence": "evidence supporting this relation (from the neighborhood information)",
            "is_observed": true
        }
    ],
    "hyperedges": [
        {
            "entities": ["entity A", "entity B", "entity C"],
            "description": "process these entities take part in together",
            "confidence": 0.8,
            "evidence": "evidence supporting this hyperedge",
            "is_observed": false
        }
    ],
    "mechanism_steps": [
        {
            "start": "start entity",
            "relation": "relation type",
            "end": "end entity",
            "source_layer": "one of organismal / systemic / tissue / cellular / molecular",
            "target_layer": "same vocabulary",
            "evidence_state": "one of known / literature / inferred",
            "evidence": "basis for this step"
        }
    ],
    "evidence_gaps": ["steps that neither the graph nor the literature can support"],
    "experiment_design": {
        "model_system": "model system or species",
        "intervention": "intervention",
        "readout": "readout",
        "control": "control condition",
        "expected_outcome": "expected outcome",
        "falsifiable_if": "result that would refute the conclusion"
    },
    "confidence": 0.82,
    "reasoning": "how the conclusion was reached"
}"""

INTENT_RECOGNITION_PROMPT = """You parse a scientific question into structured query conditions for a
biomedical knowledge graph.

Question: {query}

Available entities (sample):
{entity_list}

Available relation types (sample):
{relation_list}

Context:
{context}

Output JSON only, with this shape:
{{
    "observations": ["entity name 1", "entity name 2"],
    "target_entity_types": ["target entity type"],
    "relation_constraints": [
        {{"relation": "relation type", "direction": "from"}}
    ],
    "entity_constraints": [
        {{"entity": "entity name", "role": "subject"}}
    ],
    "max_depth": 2,
    "prefer_hyperedges": true
}}
"""


HYPOTHESIS_GENERATION_PROMPT = """You answer a scientific question by building a testable mechanism
chain over a knowledge graph.

Question: {query}
Observed entities: {observations}

Neighborhood information for those entities (entities and relations extracted from the
literature into our knowledge graph):
{neighborhood_info}

Mechanism evidence retrieved with tools before this step (direct web retrieval, a model
summary, and raw tool output):
{retrieved_evidence}

Constraints:
{constraints}

A step with no retrieved evidence does not make the question unanswerable. Answer anyway,
mark that step `inferred`, and state in `evidence_gaps` which evidence is missing. Do not
replace the answer with "the current knowledge base is insufficient".

What to produce:
1. Do not restate relations that already exist in the graph. Existing relations are
   anchors that tie the reasoning to real entities. The deliverable is the causal chain
   that descends from the organism level to the molecular level.
2. `conclusion` answers the question itself: if it asks which stage, which species or
   which molecule, name it. Do not defer to further research.
3. `mechanism_steps`: at least 5 steps forming a layered chain.
   - `source_layer` / `target_layer` take organismal / systemic / tissue / cellular /
     molecular.
   - The chain must reach the molecular layer and name specific molecules: genes,
     proteins, modifying enzymes, modification sites, pathways.
   - Write full canonical names. Never invent abbreviations; the framework cannot verify
     an abbreviation.
   - `__molecular_pool__` lists gene and protein candidates that exist in the graph.
     Prefer them for `start` / `end` when possible; they verify as real entities.
   - If the molecule you need is absent from that pool, still write its full canonical
     name, mark the step `inferred`, and list it in `evidence_gaps`. The absence itself
     is a finding. Do not substitute an unrelated term.
   - Layers move downward only, or stay level (organismal to systemic to tissue to
     cellular to molecular). Do not move back up.
   - Set `evidence_state` per step:
     * `known` — the relation is present in the neighborhood information above. The
       framework verifies this and downgrades it when it does not hold.
     * `literature` — supported by the retrieved evidence. Cite the source in `evidence`
       and write molecule names exactly as they appear in that material.
     * `inferred` — your reasoning, with no direct evidence yet.
4. `binary_relations` / `hyperedges` hold anchors only. `head` and `tail` must be
   non-empty canonical names from the neighborhood information. Output empty arrays when
   there are none.
5. `evidence_gaps`: steps that neither the graph nor the retrieved literature supports.
   List them as they are.
6. `experiment_design`: fill in every field when the question asks how to test or verify
   the claim, with concrete species, time points and readouts. Leave the fields empty
   when the question involves no experiment.
7. When unsure, use `inferred` instead of hedging language.

Output JSON:
{schema}

Return JSON only.
"""


HYPOTHESIS_REFINEMENT_PROMPT = """You revise a hypothesis for a biomedical knowledge graph.

Feedback on the previous round:
{feedback}

{structured_corrections}

Question: {query}
Observed entities: {observations}

Neighborhood information for those entities:
{neighborhood_info}

Constraints:
{constraints}

Revise the hypothesis:
1. Keep the high-confidence relations and hyperedges.
2. Remove the parts that were flagged.
3. Prefer the relations and hyperedges proposed in the RCA suggestions; adjust them when
   they conflict with the neighborhood information.
4. Adjust the confidences.

Output JSON with exactly the same fields as the previous round, copied field by field:
{schema}

Hard requirements:
1. Do not delete an inferred step from the mechanism chain because the graph does not
   support it. Inferred steps are the point of the reasoning. If a step cannot be
   verified, mark its `evidence_state` as `inferred` and add it to `evidence_gaps`
   instead of dropping it. Delete only steps that the evidence contradicts.
2. Every binary relation needs non-empty `head`, `relation` and `tail`, using canonical
   entity names from the neighborhood information. Empty `head` or `tail` is invalid.
3. A hyperedge needs at least 3 member entities and a non-empty `description`.
4. After revision `mechanism_steps` must still have at least 5 steps and still reach the
   molecular layer.
5. `conclusion` still answers the question itself.
6. If no binary relation is worth keeping, output `"binary_relations": []`.

Return JSON only.
"""


RCA_PROMPT = """You diagnose hypothesis failures for a knowledge graph reasoning pipeline.

Question: {query}
Observed entities: {observations}

Current hypothesis:
{hypothesis_nl}

Execution result:
- internal assertion support rate: {assertion_support_rate:.2%}
- confidence: {confidence:.2f}
- matched entities: {matched_entities}
- unexplained observed entities: {unexplained_entities}

Fragment-level diagnosis (computed by the graph tools): how many observed entities each
hypothesis assertion explains. A higher overlap_ratio is more reliable; below 0.3 the
fragment is treated as unreliable.
{fragment_diagnosis}

Per-assertion diagnosis from the internal verifier (issues, missing evidence, suggested
fix). These were checked individually against the knowledge graph, so they are more
specific than the aggregate overlap statistics. Prefer them.
{assertion_diagnosis}

Neighborhood probing for the entities involved in unreliable fragments. The
`__intersection__` key holds anchors that explain several observed entities at once.
{neighborhood_probing}

Additional context:
{context}

Diagnose the hypothesis from the computed data above and propose structured corrections:
1. List the fragments to keep in `reliable_fragment_statements` and the fragments to
   replace or delete in `unreliable_fragment_statements`.
2. Prefer `__intersection__` candidates as corrected anchors.
3. Give concrete corrected relations and hyperedges, not general advice.
4. Use canonical graph entity names in `refined_binary` and `refined_hyperedges`.

Output JSON:
{{
    "diagnosis": "summary of the problems",
    "issues": ["specific issue 1", "specific issue 2"],
    "suggestions": ["correction 1", "correction 2"],
    "reliable_fragment_statements": ["fragment to keep"],
    "unreliable_fragment_statements": ["fragment to replace or delete"],
    "refined_binary": [
        {{"head": "entity A", "relation": "relation", "tail": "entity B", "confidence": 0.0}}
    ],
    "refined_hyperedges": [
        {{"entities": ["A", "B", "C"], "description": "description", "confidence": 0.0}}
    ]
}}

Return JSON only.
"""


HYPOTHESIS_TO_NL_PROMPT = """Describe the following hypothesis in natural language.

Hypothesis:
{hypothesis_json}

Requirements:
1. State the overall hypothesis first.
2. Then go through the binary relations and hyperedges one by one.
3. Give the confidence of each relation.
4. Distinguish relations already present in the knowledge graph from new, inferred ones.

Answer in Chinese.
"""


SUMMARIZE_HYPOTHESIS_PROMPT = """Summarize the verification result of a hypothesis.

Hypothesis: {hypothesis_nl}

Execution result:
- internal assertion support rate: {assertion_support_rate:.2%}
- confidence: {confidence:.2f}

Matched evidence:
{evidence}

Write 3-5 sentences covering:
1. whether the hypothesis holds,
2. the main evidence,
3. what still needs verification.

Answer in Chinese.
"""
