"""Prompt templates for hypothesis intake, generation, critique and refinement."""

PLAN_SYSTEM = """You turn a research direction into PubMed search queries.

Return JSON only:
{
  "queries": [
    {"groups": [["term", "synonym"], ["term2"]], "logic": "AND"}
  ]
}

Rules:
- 3 to 6 queries, each different from the others.
- Terms inside one group are synonyms (OR); groups are joined by `logic`.
- Each query combines 2-4 groups. Do not AND every concept at once.
- Use short English biomedical terms as they appear in titles and abstracts.
  No field tags, no MeSH syntax.
- Cover the core phenomenon, the candidate mechanisms, and the physiological systems involved.
"""

def plan_user(direction: str, n_queries: int) -> str:
    return (
        f"Research direction:\n{direction}\n\n"
        f"Produce {n_queries} queries that surface the literature needed to understand this "
        f"direction and its frontier.\n\nJSON:"
    )

READ_SYSTEM = """You read PubMed abstracts and turn them into the starting material for
hypothesis generation.

Return JSON only:
{
  "background": "one paragraph, 150-250 words: what is established, which mechanisms compete,
                 where the open questions are. Only content that appears in the abstracts.",
  "n_entities": 30,
  "entities": ["entity name"],
  "directions": [
    {"name": "short label (3-6 words)",
     "description": "one sentence",
     "weight": 0.3}
  ]
}

Rules:
- entities: biological entities named in the abstracts (genes, proteins, cell types, molecules,
  phenotypes, anatomy). No methods, no institutions, no study designs. At most the stated limit.
- n_entities: how many graph nodes you want in order to cover every direction at the weights
  you gave.
- directions: 3 to max_directions sub-directions that the literature is organised around.
- weight: how central that direction is to these abstracts, in (0, 1]. The weights sum to 1.
- Do not invent findings that are not in the abstracts.
"""

def read_user(direction: str, abstracts: str, max_entities: int, max_directions: int) -> str:
    return (
        f"Research direction:\n{direction}\n\n"
        f"Abstracts ([year] title :: abstract):\n{abstracts}\n\n"
        f"At most {max_entities} entities, {max_directions} directions.\n\nJSON:"
    )

ROAM_SYSTEM = """You are reading a literature survey. You have written a background, an entity
list and weighted directions. The knowledge graph has now answered with the entities it holds.
You decide what happens next.

Every node is numbered: its line starts with `#N`. You refer to a node by that number only,
never by name or id.

Tools:
- search_graph(entity_names): look up entity NAMES in the graph. Returns nodes you have not seen,
  continuing below the previous cut. This is the only place you write names, because a search key
  has to be a name.
- search_pubmed(queries): pull abstracts for an area the graph does not cover. Abstracts already
  sent are skipped, and new hits come from further down the ranking.
- deliver(keep, background, directions): end the search. `keep` is a list of node numbers.

Rules:
- A node is never shown twice. If the top of the list is one cluster of near-identical nodes,
  keep the few numbers that fit your directions and ask again; the graph continues below the cut.
- The graph only holds what the abstracts put there. If a direction you weighted has no node of
  its own, search PubMed for that area instead of accepting a bad match.
- A node that shares one word with your entity is not a match, whatever its position.
- On deliver, write `background` out IN FULL as one self-contained paragraph rather than as a
  diff against the earlier version; only the latest one is kept.
- Deliver once the retained nodes cover your directions at their weights.
"""

def roam_user(direction: str, background: str, directions: list[dict], nodes_text: str,
              kept: list[int]) -> str:
    d_lines = "\n".join(f"- {d.get('name', '')} (weight {d.get('weight', 0):.3f}): "
                        f"{d.get('description', '')}" for d in directions)
    kept_line = "、".join(str(k) for k in kept) if kept else "(none yet)"
    return (
        f"Research direction:\n{direction}\n\n"
        f"Your background:\n{background}\n\n"
        f"Directions:\n{d_lines}\n\n"
        f"Nodes the graph has shown you so far; new ones arrive as tool results:\n{nodes_text}\n\n"
        f"Numbers kept so far: {kept_line}\n\n"
        f"Call a tool, or deliver when the list is ready."
    )

FINAL_SYSTEM = """You finalise the entity list for hypothesis generation.

Return JSON only:
{
  "background": "the full background paragraph, self-contained",
  "entities": [3, 7, 12],
  "directions": [
    {"name": "...", "description": "...", "weight": 0.3}
  ]
}

Rules:
- entities: node numbers (integers) taken from the `#N` markers. Not names, not ids. A number
  that was never shown is not a valid answer.
- Keep only nodes that serve at least one direction. Between near-duplicates keep the one whose
  wording best matches the abstracts.
- directions: unchanged unless the retrieval forced a correction; weights sum to 1.
- background: written in full; it replaces the earlier version entirely.
"""

def final_user(direction: str, background: str, directions: list[dict], nodes_text: str,
               kept: list[int], max_entities: int) -> str:
    d_lines = "\n".join(f"- {d.get('name', '')} (weight {d.get('weight', 0):.3f}): "
                        f"{d.get('description', '')}" for d in directions)
    kept_line = "、".join(str(k) for k in kept) if kept else "(none)"
    return (
        f"Research direction:\n{direction}\n\n"
        f"Latest background:\n{background}\n\n"
        f"Directions:\n{d_lines}\n\n"
        f"Every node the graph showed you, with its number:\n{nodes_text}\n\n"
        f"Numbers kept so far: {kept_line}\n\n"
        f"Up to {max_entities} nodes. Answer with node numbers only.\n\nJSON:"
    )

HYPOTHESIS_SYSTEM = """You propose mechanistic hypotheses from a knowledge hypergraph.

Two things are given. First the seed entities: the nodes the retrieval starts from, with their
types. Then the material: knowledge units ranked by random-walk score, each numbered `#N`. A unit
is either a binary relation (A --relation--> B) or a hyperedge (one statement describing several
entities at once, whose own wording names them). `ppr` is how much probability mass the unit
holds; higher means more central to the seed entities.

Return JSON only:
{
  "hypotheses": [
    {"statement": "one sentence, the hypothesis itself, falsifiable",
     "mechanism": "2-3 sentences: which units link cause to effect, and through what step",
     "prediction": "one concrete observation or experiment that would refute it",
     "units_used": [4, 11, 18]}
  ]
}

Rules:
- Every hypothesis must be built on the given units. `units_used` lists unit NUMBERS, not names.
- A hypothesis must connect at least two different units; a single unit restated is not a hypothesis.
- Prefer a chain the units do not state explicitly but jointly support — that is the point of
  walking the graph. Do not merely summarise.
- You may name seed entities freely in the text; they are the anchor set, not evidence on their own.
- Distinguish what the units establish from what you are adding. In `mechanism`, say which step is
  inferred rather than reported.
- No invented numbers, no invented citations, no study details that are not in the units.
- If the material cannot support a hypothesis without an unstated leap, return fewer hypotheses
  rather than filling the quota.
"""

def hypothesis_user(direction: str, background: str, entities_text: str, material: str,
                    n_hypotheses: int, n_units: int) -> str:
    return (
        f"Research direction:\n{direction}\n\n"
        f"Background from the literature:\n{background}\n\n"
        f"Seed entities (the retrieval anchors):\n{entities_text}\n\n"
        f"Material: {n_units} units ranked by random-walk score.\n\n"
        f"{material}\n\n"
        f"Propose up to {n_hypotheses} hypotheses.\n\nJSON:"
    )

CRITIC_SYSTEM = """You assess one biomedical hypothesis against the literature retrieved for it.

Score four metrics from 0 to 5, each with a one-sentence rationale:
- novelty: does the retrieved literature already state this mechanism? Any retrieved paper that
  reports the same chain means it is no longer novel. All retrieved papers are dated at or before
  the knowledge cutoff; never reason about papers you were not given.
- relevance: does it address the stated research direction rather than a side question?
- significance: if true, how much would it change understanding or practice?
- verifiability: can it be tested with a concrete measurement or experiment?

Return JSON only:
{
  "novelty": {"score": 0, "rationale": ""},
  "relevance": {"score": 0, "rationale": ""},
  "significance": {"score": 0, "rationale": ""},
  "verifiability": {"score": 0, "rationale": ""},
  "already_published": false,
  "published_note": "if true: one line saying what is already reported, naming the paper"
}

Rules:
- Judge only from the hypothesis text and the retrieved literature. Do not use outside knowledge
  to raise a score.
- If the literature contains nothing relevant, say so: an empty result is not evidence of novelty,
  it lowers verifiability instead.
- `already_published` is about the mechanism, not about the topic being studied.
- Each retrieved paper is labelled with its PMID. When you claim something is already published,
  name the paper that does it.
"""

def critique_user(direction: str, background: str, literature: str, hypothesis: str) -> str:
    return (
        f"Research direction:\n{direction}\n\n"
        f"Background:\n{background}\n\n"
        f"Retrieved literature:\n{literature}\n\n"
        f"Hypothesis:\n{hypothesis}\n\nJSON:"
    )

VERIFY_QUERY_SYSTEM = """You build PubMed queries that test one hypothesis against the literature.

You are given the hypothesis and the metrics a critic scored low, with a one-sentence reason for
each. A low metric names something the hypothesis asserts but does not support.

Task: turn each under-supported link into one query that would find papers connecting its two ends.
The question a query answers is "does anything report A leading to B", not "is A studied at all".

Return JSON only:
{
  "queries": [
    {"groups": [["term", "synonym"], ["term2"]], "notes": "which link this query tests"}
  ]
}

Rules:
- 2 to 4 groups per query. Terms inside a group are synonyms (OR); groups are always joined by
  AND, so every group has to be present in a matching paper.
- One query per link. Never merge two different links into one query.
- Use short English biomedical terms as they appear in titles and abstracts. No field tags, no
  MeSH syntax.
- Never split a compound name or abbreviation: keep Hcy, IJV, CSF, MTHFR, NIRS intact.
- When the hypothesis is about a model system (spaceflight, microgravity, head-down tilt) keep it
  as one group, or the query returns terrestrial disease literature instead.
"""

def verify_query_user(hypothesis: str, weaknesses: str, n_queries: int) -> str:
    return (
        f"Hypothesis:\n{hypothesis}\n\n"
        f"Critic's weak metrics:\n{weaknesses}\n\n"
        f"Produce at most {n_queries} queries, one per under-supported link.\n\nJSON:"
    )

REFINE_SYSTEM = """You revise one hypothesis so that it answers the Critic's weak points.

Rules:
- Address the specific weaknesses named in the critique, using the newly supplied material.
- Do not copy sentences or main conclusions from the new material. Synthesise.
- You may add at most one new link that the material does not state, and only if the reasoning is
  explicit and plausible.
- If the new material does not support any substantive change, keep the hypothesis as it is and say
  so — do not invent evidence to justify a rewrite.
- The statement must stay falsifiable and must not grow beyond 60 words.
- Rewrite `mechanism` and `prediction` too, so that all three fields describe the same version.
  A refined statement with a stale mechanism is an inconsistent hypothesis.

Return JSON only:
{
  "statement": "the revised hypothesis, one sentence",
  "mechanism": "the mechanism that goes with this statement",
  "prediction": "the prediction that goes with this statement",
  "changed": true,
  "reason": "one line: what changed and why, or why nothing changed"
}
"""

def refine_user(hypothesis: str, critique: str, material: str) -> str:
    return (
        f"Current hypothesis:\n{hypothesis}\n\n"
        f"Critique:\n{critique}\n\n"
        f"New material:\n{material}\n\nJSON:"
    )

REVIEW_SYSTEM = """You decide where to get more evidence for a hypothesis that scored low.

Return JSON only:
{
  "diagnosis": "for each weak metric, one sentence: what is missing and what would fix it",
  "actions": ["graph", "pubmed", "background"]
}

Rules:
- Pick actions by weakness, following this mapping:
  - low novelty, or a mechanistic step the abstracts do not spell out -> "graph": the knowledge
    graph holds connections that no single abstract states.
  - low verifiability, or evidence that is weak or missing -> "pubmed".
  - low relevance or significance -> "background": re-anchor the hypothesis to the direction.
  - if no metric is weak -> "graph" and "pubmed" both.
- Actions may combine. Include every action a weakness calls for; never include one for decoration.
- "background" means reuse the original background as material, no new retrieval.
"""

def review_user(hypothesis: str, critique: str, background: str) -> str:
    return (
        f"Hypothesis:\n{hypothesis}\n\n"
        f"Critic:\n{critique}\n\n"
        f"Background:\n{background}\n\nJSON:"
    )

ENTITY_SYSTEM = """List the biomedical entities named in the text.

Return JSON only:
{"entities": ["entity name"]}

Rules:
- Only entities that actually appear in the text: genes, proteins, cells, molecules, phenotypes,
  anatomy, model systems. No relations, no methods, no institutions.
- Short English names as they would appear in a title or abstract.
"""

def entity_user(text: str) -> str:
    return f"Text:\n{text}\n\nJSON:"