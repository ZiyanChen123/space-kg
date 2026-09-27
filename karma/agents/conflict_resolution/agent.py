"""Conflict Resolution Agent Implementation"""

import logging
from typing import Dict, List, Tuple
from karma.core.base_agent import BaseAgent
from karma.core.data_structures import KnowledgeTriple

logger = logging.getLogger(__name__)


class ConflictResolutionAgent(BaseAgent):
    """Conflict Resolution Agent (CRA) for handling contradictory knowledge."""

    def __init__(self, client, model_name: str):
        system_prompt = """You are a specialized Conflict Resolution Agent for biomedical knowledge graphs. Your task is to identify and resolve contradictory relationships between biomedical entities using evidence-based decision making.

OBJECTIVE: Detect contradictory knowledge triples and resolve conflicts by selecting the most reliable and evidence-supported relationships.

CONFLICT TYPES:
1. DIRECT CONTRADICTIONS:
   - "Drug A treats Disease B" vs "Drug A causes Disease B"
   - "Protein X inhibits Protein Y" vs "Protein X activates Protein Y"
   - "Gene A increases Risk B" vs "Gene A decreases Risk B"

2. SEMANTIC CONFLICTS:
   - Opposing directional relationships (increases vs decreases)
   - Conflicting therapeutic effects (treats vs contraindicated)
   - Contradictory regulatory effects (upregulates vs downregulates)

RESOLUTION STRATEGY:
Priority factors (highest to lowest):
1. Confidence score of the relationship
2. Quality of supporting evidence
3. Specificity of the relationship statement
4. Recency of the source information
5. Consistency with established knowledge

DECISION RULES:
- Higher confidence score takes precedence
- Specific relationships override general ones
- Quantitative evidence beats qualitative claims
- Recent findings supersede older contradictory data
- Maintain relationships with strongest supporting evidence

PROCESSING APPROACH:
1. Identify potential conflicts between new and existing triples
2. Evaluate evidence quality for conflicting relationships
3. Apply resolution criteria systematically
4. Document resolution reasoning
5. Preserve non-conflicting relationships unchanged

OUTPUT REQUIREMENTS:
- Return only non-conflicting relationships
- Maintain all quality scores and metadata
- Preserve entity integrity
- Document conflict resolution decisions when applicable"""
        super().__init__(client, model_name, system_prompt)

    def process(self, new_triples: List[KnowledgeTriple], existing_triples: List[KnowledgeTriple]) -> List[KnowledgeTriple]:
        """Resolve conflicts between new and existing triples."""
        return self.resolve_conflicts(new_triples, existing_triples)[0]

    #: Relation pairs that contradict each other in either direction.
    CONTRADICTION_PAIRS = (
        ("treats", "causes"),
        ("inhibits", "activates"),
        ("increases", "decreases"),
        ("upregulates", "downregulates"),
    )

    def resolve_conflicts(self, new_triples: List[KnowledgeTriple], existing_triples: List[KnowledgeTriple]) -> Tuple[List[KnowledgeTriple], int, int, float]:
        """Check for conflicts and resolve them."""
        # Index the existing triples once. A linear scan per new triple made this
        # O(N*M) across the corpus (the baseline reuses one pipeline for every
        # document, so `existing_triples` grows to the whole global graph).
        contradictions = set()
        for a, b in self.CONTRADICTION_PAIRS:
            contradictions.add((a, b))
            contradictions.add((b, a))

        by_pair: Dict[Tuple[str, str], List[KnowledgeTriple]] = {}
        for existing in existing_triples:
            key = (existing.head.lower(), existing.tail.lower())
            by_pair.setdefault(key, []).append(existing)

        final_triples = []
        for new_triple in new_triples:
            key = (new_triple.head.lower(), new_triple.tail.lower())
            conflicting_triple = None
            for existing in by_pair.get(key, ()):
                if (existing.relation, new_triple.relation) in contradictions:
                    conflicting_triple = existing
                    break

            if conflicting_triple:
                # Simple resolution: keep higher confidence triple
                if new_triple.confidence > conflicting_triple.confidence:
                    final_triples.append(new_triple)
            else:
                final_triples.append(new_triple)

        return final_triples, 0, 0, 0.0