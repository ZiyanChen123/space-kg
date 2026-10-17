"""
Entity Extraction Agent Implementation

The Entity Extraction Agent identifies and classifies biomedical entities
from summarized text using LLM-based named entity recognition.
"""

import logging
from typing import List, Optional, Tuple
import re

from karma.core.base_agent import BaseAgent
from karma.core.data_structures import KGEntity, union_segments as _union_segments

logger = logging.getLogger(__name__)


class EntityExtractionAgent(BaseAgent):
    """
    Entity Extraction Agent (EEA) for biomedical entity identification.

    This agent:
    1. Identifies biomedical entities (Disease, Drug, Gene, Protein, Chemical, etc.)
    2. Classifies entity types using domain knowledge
    3. Links entities to canonical ontology references where possible
    4. Handles entity normalization and synonym resolution
    """

    #: Output cap: an entity JSON array for one segment.
    MAX_OUTPUT_TOKENS = 2000

    def __init__(self, client, model_name: str):
        """
        Initialize the Entity Extraction Agent.

        Args:
            client: OpenAI client instance
            model_name: LLM model identifier
        """
        system_prompt = """You are a specialized Entity Extraction Agent for biomedical literature. Your task is to identify and classify all biomedical entities with high precision and appropriate ontological mapping.

OBJECTIVE: Extract all biomedical entities from text and classify them into standardized categories with ontological references where possible.

ENTITY CATEGORIES (use EXACTLY these 12 uppercase type names):
1. DISEASE: Medical conditions, disorders, syndromes, pathologies
   - Examples: diabetes, cancer, osteoporosis, sarcopenia
2. PHENOTYPE: Observable traits, symptoms, physiological characteristics, measurable phenotypes
   - Examples: bone loss, muscle atrophy, weight loss, fatigue, insulin resistance
3. ANATOMY: Organs, tissues, anatomical structures, body regions
   - Examples: liver, skeletal muscle, hippocampus, blood-brain barrier, bone
4. CELL: Cell types, cell lines, cellular components
   - Examples: osteoblast, osteoclast, T cell, macrophage, fibroblast
5. ORGANISM: Species, model organisms, strains
   - Examples: Mus musculus, Drosophila melanogaster, E. coli, C57BL/6
6. GENE: Genes, gene symbols, genetic elements, variants
   - Examples: BRCA1, TP53, APOE, rs123456, IL6
7. PROTEIN: Proteins, enzymes, receptors, antibodies, protein complexes
   - Examples: insulin, COX-2, p53, immunoglobulin, IL-6 protein
8. CHEMICAL_OR_DRUG: Chemicals, drugs, metabolites, compounds, small molecules
   - Examples: aspirin, glucose, ATP, prostaglandin E2, calcium, ibuprofen, metformin
9. BIOLOGICAL_PROCESS: Biological pathways, processes, mechanisms
   - Examples: glycolysis, PI3K/Akt pathway, apoptosis, cell cycle, inflammation
10. METHOD: Experimental methods, techniques, protocols
    - Examples: Western blot, RNA-seq, ELISA, mass spectrometry, qPCR
11. ENVIRONMENTAL_FACTOR: Environmental conditions, space-related factors
    - Examples: microgravity, radiation, hypoxia, hypergravity, spaceflight
12. ORGANIZATION: Institutions, universities, research organizations, space agencies
    - Examples: NASA, ESA, Ball State University, Chinese Academy of Sciences

EXTRACTION RULES:
- Extract exact mentions as they appear in text
- Preserve original capitalization and formatting
- Include multi-word expressions as single entities
- Capture abbreviated forms and acronyms
- Identify synonyms and alternative names
- Distinguish context-dependent meanings

QUALITY STANDARDS:
- High specificity: avoid generic terms unless contextually specific
- Completeness: extract all relevant biomedical entities
- Accuracy: correct classification based on biological context
- Consistency: uniform handling of similar entity types

OUTPUT FORMAT:
Return only a valid JSON array with this exact structure:
[
  {
    "mention": "exact text from source",
    "type": "ONE_OF_THE_12_CATEGORY_NAMES_ABOVE",
    "normalized_id": "ontology:identifier or N/A",
    "aliases": ["synonym1", "synonym2"]
  }
]

ONTOLOGY MAPPING:
- Use standard identifiers when known (MESH:D001241, NCBI:5743, CHEBI:15377)
- Set "N/A" when no standard identifier available
- Prioritize well-established ontologies (MeSH, NCBI, UniProt, CHEBI, GO)

EXAMPLES:
Text: "Aspirin inhibits COX-2 enzyme activity, reducing prostaglandin E2 in skeletal muscle."
Output:
[
  {"mention": "Aspirin", "type": "CHEMICAL_OR_DRUG", "normalized_id": "MESH:D001241", "aliases": ["acetylsalicylic acid"]},
  {"mention": "COX-2", "type": "PROTEIN", "normalized_id": "NCBI:5743", "aliases": ["cyclooxygenase-2", "PTGS2"]}
]"""

        super().__init__(client, model_name, system_prompt)

    def process(self, summaries: List[str]) -> List[KGEntity]:
        """
        Extract entities from a list of text summaries.

        Args:
            summaries: List of text summaries to process

        Returns:
            List of extracted and deduplicated entities
        """
        all_entities = []

        # 传 (段下标, 文本) 而不是裸文本：抽取阶段是唯一还知道"这段是第几段"的地方，
        # 过了这里就被跨段去重合掉了，忠实度核验再也拿不到原始文本。
        usable = [
            (i, s) for i, s in enumerate(summaries)
            if s and s not in ("[OMITTED - Low Relevance]", "[LOW CONTENT]")
        ]
        for entities in self._map_concurrent(self._extract_entities_from_text, usable):
            all_entities.extend(entities)

        # Deduplicate entities
        unique_entities = self._deduplicate_entities(all_entities)

        return unique_entities

    @staticmethod
    def _split_segment_item(item):
        """(段下标, 文本) → (下标, 文本)；裸 str → (None, 文本)。"""
        if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], int):
            return int(item[0]), item[1]
        return None, item

    def _extract_entities_from_text(self, item) -> List[KGEntity]:
        """从单段文本抽实体。

        ``item`` 是 ``(段下标, 文本)``；为兼容旧调用（``extract_entities`` 直接传
        str），裸字符串也接受，此时不打段落标记。
        """
        seg_idx, text = self._split_segment_item(item)
        seg = [seg_idx] if seg_idx is not None else []
        prompt = f"""
        Extract biomedical entities from the text below.
        Include diseases, phenotypes, anatomy, cells, organisms, genes, proteins,
        chemicals/drugs, biological processes, methods, environmental factors, and organizations.

        For each entity found:
        1. Identify the exact mention in the text
        2. Assign the most specific entity type from the 12 categories
        3. Provide a normalized ID if you know a standard reference
        4. Include common aliases if applicable

        Text to analyze:
        {text}

        Return only a JSON array of entities, no other text:
        """

        try:
            response, _, _, _ = self._make_llm_call(
                prompt, temperature=0.1, max_tokens=self.MAX_OUTPUT_TOKENS
            )

            # Parse JSON response (accepts a bare array, or a wrapper object)
            entities_data = self._as_list(self._parse_json_response(response), "entities", "results", "data")
            if not entities_data:
                logger.warning(
                    f"实体抽取未解析出任何条目（响应 {len(response or '')} 字符）: "
                    f"{(response or '')[:200]!r}"
                )

            entity_list = []
            for ent_data in entities_data:
                if isinstance(ent_data, dict) and "mention" in ent_data:
                    entity = KGEntity(
                        entity_id=ent_data.get("mention", ""),
                        entity_type=ent_data.get("type", "Unknown"),
                        name=ent_data.get("mention", ""),
                        normalized_id=ent_data.get("normalized_id", "N/A"),
                        aliases=ent_data.get("aliases", []),
                        source_segments=list(seg),
                    )
                    entity_list.append(entity)

            return entity_list

        except Exception as e:
            logger.warning(f"Entity extraction failed for text: {str(e)}")
            # Fallback: use simple regex-based extraction
            return self._fallback_entity_extraction(text, seg)

    def _fallback_entity_extraction(
        self, text: str, source_segments: Optional[List[int]] = None
    ) -> List[KGEntity]:
        """
        Fallback entity extraction using pattern matching.

        Args:
            text: Text to extract entities from

        Returns:
            List of KGEntity objects
        """
        entities = []
        seg = list(source_segments or [])

        # Common biomedical entity patterns
        patterns = {
            'GENE': [
                r'\b[A-Z][A-Z0-9]{2,}[a-z]?\b',
                r'\b[A-Z]{1,2}[0-9]+[A-Z]?\b'
            ],
            'PROTEIN': [
                r'\b[A-Z][a-z]+[0-9]*\s*receptor\b',
                r'\b[A-Z][a-z]+ase\b',
                r'\b[A-Z][a-z]+in\b'
            ],
            'CHEMICAL_OR_DRUG': [
                r'\b[a-z]+mycin\b',
                r'\b[a-z]+cillin\b',
                r'\b[a-z]+statin\b'
            ],
            'DISEASE': [
                r'\b[a-z]+\s+cancer\b',
                r'\b[a-z]+\s+disease\b',
                r'\b[a-z]+\s+syndrome\b'
            ]
        }

        for entity_type, pattern_list in patterns.items():
            for pattern in pattern_list:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    mention = match.group().strip()
                    if len(mention) > 2:
                        entity = KGEntity(
                            entity_id=mention,
                            entity_type=entity_type,
                            name=mention,
                            normalized_id="N/A",
                            source_segments=list(seg),
                        )
                        entities.append(entity)

        return entities

    def _deduplicate_entities(self, entities: List[KGEntity]) -> List[KGEntity]:
        """
        Remove duplicate entities based on name similarity.

        Args:
            entities: List of entities to deduplicate

        Returns:
            List of unique entities
        """
        if not entities:
            return []

        unique_entities = {}

        for entity in entities:
            # Create a normalized key for comparison
            key = entity.name.lower().strip()

            # If we've seen this entity before, merge information
            if key in unique_entities:
                existing = unique_entities[key]

                # Prefer more specific entity types
                if entity.entity_type != "Unknown" and existing.entity_type == "Unknown":
                    existing.entity_type = entity.entity_type

                # Merge aliases
                if entity.aliases:
                    existing.aliases.extend(entity.aliases)
                    existing.aliases = list(set(existing.aliases))  # Remove duplicates

                # Prefer non-N/A normalized IDs
                if entity.normalized_id != "N/A" and existing.normalized_id == "N/A":
                    existing.normalized_id = entity.normalized_id

                # 同一实体可能在多段出现 → 来源段落取并集（去重不能丢溯源）
                _union_segments(existing, entity)

            else:
                unique_entities[key] = entity

        return list(unique_entities.values())

    def extract_entities(self, text: str) -> Tuple[List[KGEntity], int, int, float]:
        """
        Legacy method for backward compatibility.

        Args:
            text: Text to extract entities from

        Returns:
            Tuple of (entity_list, prompt_tokens, completion_tokens, processing_time)
        """
        entities = self._extract_entities_from_text(text)
        return entities, 0, 0, 0.0  # Token counts handled internally now