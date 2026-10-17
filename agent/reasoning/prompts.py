"""prompts.py — 所有Prompt模板"""

#: 假说输出的 JSON 结构 —— **生成与修正共用同一份**，两边不可能漂移。
HYPOTHESIS_JSON_SCHEMA = """{
    "conclusion": "one sentence that answers the question itself (if it asks which stage, name the stage)",
    "binary_relations": [
        {
            "head": "entity A, copied verbatim from the material (graph or retrieved)",
            "relation": "relation wording taken from the material it came from",
            "tail": "entity B, copied verbatim from the material (graph or retrieved)",
            "confidence": 0.85,
            "evidence": "the material this comes from, quoted"
        }
    ],
    "hyperedges": [
        {
            "entities": ["entity A", "entity B", "entity C"],
            "description": "process these entities take part in together",
            "confidence": 0.8,
            "evidence": "the material this comes from, quoted"
        }
    ],
    "evidence_gaps": ["what the retrieved material does not establish"],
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


HYPOTHESIS_GENERATION_PROMPT = """You answer a scientific question with a set of assertions
that together form an evidence chain.

Question: {query}
Observed entities: {observations}

Material for those entities (entities and relations extracted from the literature into our
knowledge graph):
{neighborhood_info}

Material retrieved with tools before this step (direct web retrieval, a model summary, and
raw tool output):
{retrieved_evidence}

Constraints:
{constraints}

What to produce:
1. `conclusion` answers the question itself: if it asks which stage, which species or
   which molecule, name it. Do not defer to further research and do not restate the
   question.
2. `binary_relations` and `hyperedges` are the assertions your conclusion stands on. They are
   **not** a list of records you happened to find in the graph.
   - The conclusion must be reachable from these assertions alone. If it says "A rather than
     B", the assertions must include what establishes A and what bears on B - a conclusion
     that compares two explanations needs assertions about both.
   - An assertion taken from the retrieved material (a study, a measurement, a reported
     comparison) counts exactly as much as one taken from the graph. Write it with the
     entities and the wording that material uses. The graph is where entity names come from;
     it is not the only place a claim may come from.
   - Do not include a graph record merely because a lookup matched it. If the conclusion does
     not need it, leave it out. Restating graph records is not an answer.
   - Write as many assertions as the material supports, even if that is two. Length is not
     a target: an assertion the material does not support is a fabricated assertion, and it
     is what makes an answer look detailed while saying nothing.
   - `head` / `tail` / `entities` must be copied verbatim from the material above (same
     wording, same casing). An entity that is paraphrased or re-cased no longer matches the
     record it came from.
   - Use the relation wording the material itself uses. If you must state a link the
     material does not name, still write it, put it in `binary_relations`, and say in
     `evidence_gaps` that the material does not establish it. Do not silently mix the two.
   - Never put a measurement, sampling procedure or clinical instrument into the chain
     (ultrasound, blood draw, sequencing, staining). Those describe how an observation was
     made, not how the biology works; they belong in `experiment_design`.
   - Never invent abbreviations. Write full canonical names.
   - `evidence` says what in the material led you to this assertion: name the tool whose
     return carries it (for example `literature_search`, `web_search`, `get_neighborhood`) and
     quote the sentence when the wording matters. No format is required, and an assertion is
     not disqualified for having no quote - but if the material does not state or entail it,
     leave `evidence` empty and put the assertion in `evidence_gaps`.
3. `evidence_gaps`: what the retrieved material does not establish, listed as it is. This
   is a finding, not a failure.
4. `experiment_design`: fill in every field when the question asks how to test or verify
   the claim, with concrete species, time points and readouts. Leave the fields empty when
   the question involves no experiment.
5. `confidence` is your own confidence in the conclusion, between 0 and 1.

Output JSON:
{schema}

Return JSON only.
"""

HYPOTHESIS_REFINEMENT_PROMPT = """You revise an answer for a biomedical knowledge graph.

Feedback on the previous round:
{feedback}

{structured_corrections}

Question: {query}
Observed entities: {observations}

Neighborhood information for those entities:
{neighborhood_info}

Constraints:
{constraints}

Revise the answer:
1. Keep the assertions the conclusion actually stands on, and drop the ones it does not need
   (a graph record that merely matched a lookup is not an assertion the conclusion rests on).
2. Remove the parts that were flagged. If the conclusion depends on something only the
   retrieved material establishes, keep that assertion and reword it to match that material.
3. Prefer the relations and hyperedges proposed in the RCA suggestions; adjust them when
   they conflict with the neighborhood information.
4. Adjust the confidences.

Output JSON with exactly the same fields as the previous round, copied field by field:
{schema}

Hard requirements:
1. Do not delete an assertion just because the graph does not contain it: an assertion the
   material does not establish is still part of the answer. List it in `evidence_gaps`
   rather than dropping it, and delete only assertions the material contradicts.
2. Every binary relation needs non-empty `head`, `relation` and `tail`, with entity names
   copied verbatim from the material. Empty `head` or `tail` is invalid.
3. A hyperedge needs at least 3 member entities and a non-empty `description`.
4. After revision the assertion list must still reach the level the question asks about.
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
- share of assertions matched in our own knowledge graph (anchor coverage): {assertion_support_rate:.2%}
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


#: 以下是**面向用户**的自然语言产出，故意要求中文（web 界面与论文示例都读中文散文）。
#: 除这两处外，本文件其余提示词一律英文，与 KG 内容同口径。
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

Audit result (this is the assertion support rate shown to the user):
- assertions supported by the retrieved material: {n_supported}/{n_total}
- support rate: {assertion_support_rate}
- where the support came from: {source_counts}

Graph anchors (auxiliary: how many assertions could be matched directly in our own graph):
- anchor coverage: {anchor_coverage:.2%}

Matched evidence:
{evidence}

Write 3-5 sentences covering:
1. whether the hypothesis holds,
2. the main evidence,
3. what still needs verification.

Answer in Chinese.
"""
