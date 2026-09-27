"""Schema Alignment Agent Implementation"""

import logging
import re
from typing import List, Tuple
from karma.core.base_agent import BaseAgent
from karma.core.data_structures import KGEntity, KnowledgeTriple

logger = logging.getLogger(__name__)


# ===== 【新增】12 类标准化映射表 =====
ALLOWED_ENTITY_TYPES = {
    "DISEASE", "PHENOTYPE", "ANATOMY", "CELL", "ORGANISM",
    "GENE", "PROTEIN", "CHEMICAL_OR_DRUG", "BIOLOGICAL_PROCESS",
    "METHOD", "ENVIRONMENTAL_FACTOR", "ORGANIZATION", "Other"
}

TYPE_NORMALIZATION_MAP = {
    # 旧 KARMA 7 类 -> 12 类
    "DRUG": "CHEMICAL_OR_DRUG",
    "CHEMICAL": "CHEMICAL_OR_DRUG",
    "PATHWAY": "BIOLOGICAL_PROCESS",
    # 12 类（含大小写变体，统一成 upper key）
    "DISEASE": "DISEASE",
    "PHENOTYPE": "PHENOTYPE",
    "ANATOMY": "ANATOMY",
    "CELL": "CELL",
    "ORGANISM": "ORGANISM",
    "GENE": "GENE",
    "PROTEIN": "PROTEIN",
    "CHEMICAL_OR_DRUG": "CHEMICAL_OR_DRUG",
    "BIOLOGICAL_PROCESS": "BIOLOGICAL_PROCESS",
    "METHOD": "METHOD",
    "ENVIRONMENTAL_FACTOR": "ENVIRONMENTAL_FACTOR",
    "ORGANIZATION": "ORGANIZATION",
    "OTHER": "Other",
    "UNKNOWN": "Other",
}


class SchemaAlignmentAgent(BaseAgent):
    """Schema Alignment Agent (SAA) for entity type classification and relation normalization."""

    def __init__(self, client, model_name: str):
        system_prompt = """You are a specialized Schema Alignment Agent for biomedical knowledge graphs. Your task is to standardize entity types and relationship labels according to established biomedical ontologies and conventions.

OBJECTIVE: Ensure consistent entity classification and relationship terminology across the knowledge graph by mapping to standardized vocabularies.

ENTITY TYPE STANDARDIZATION:
Map all entity types to these EXACTLY 12 standardized categories (uppercase, case-sensitive):

1. DISEASE: Medical conditions, disorders, syndromes, pathologies
2. PHENOTYPE: Observable traits, symptoms, physiological characteristics
3. ANATOMY: Organs, tissues, anatomical structures, body regions
4. CELL: Cell types, cell lines
5. ORGANISM: Species, model organisms, strains
6. GENE: Genes, gene symbols, genetic elements
7. PROTEIN: Proteins, enzymes, receptors, antibodies
8. CHEMICAL_OR_DRUG: Chemicals, drugs, metabolites, compounds
9. BIOLOGICAL_PROCESS: Biological pathways, processes, mechanisms
10. METHOD: Experimental methods, techniques, protocols
11. ENVIRONMENTAL_FACTOR: Environmental conditions, space-related factors
12. ORGANIZATION: Institutions, universities, research organizations

MAPPING RULES (legacy / informal labels to standard):
- "Drug", "drug", "Medication" -> CHEMICAL_OR_DRUG
- "Chemical", "chemical", "Compound" -> CHEMICAL_OR_DRUG
- "Pathway", "pathway", "Process", "Mechanism" -> BIOLOGICAL_PROCESS
- "Gene", "gene", "Genetic_element" -> GENE
- "Protein", "protein", "Enzyme", "Receptor" -> PROTEIN
- "Disease", "disease", "Disorder", "Syndrome" -> DISEASE
- "Anatomy", "Tissue", "Organ" -> ANATOMY
- "Cell", "Cell_type", "Cell_line" -> CELL
- "Organism", "Species", "Strain" -> ORGANISM
- "Phenotype", "Symptom", "Trait" -> PHENOTYPE
- "Method", "Technique", "Protocol" -> METHOD
- "Environmental_factor", "Space_factor" -> ENVIRONMENTAL_FACTOR
- "Organization", "Institution", "University" -> ORGANIZATION
- Unknown, unrecognized, or ambiguous -> Other

RELATIONSHIP STANDARDIZATION:
Map relationship labels to canonical forms:
- "inhibit", "inhibited", "inhibiting" -> "inhibits"
- "treat", "treated", "treating", "therapeutic" -> "treats"
- "cause", "caused", "causing" -> "causes"
- "activate", "activated", "activating", "stimulate" -> "activates"
- "regulate", "regulated", "regulating", "control" -> "regulates"
- "associate", "associated", "correlated" -> "associated_with"
- "interact", "interacted", "bind", "binding" -> "interacts_with"
- "increase", "increased", "elevate", "upregulate" -> "increases"
- "decrease", "decreased", "reduce", "downregulate" -> "decreases"

QUALITY STANDARDS:
- Preserve semantic meaning during normalization
- Maintain biological accuracy of relationships
- Use most specific appropriate category
- Ensure consistency across similar entities/relationships
- Handle ambiguous cases conservatively (default to Other)

PROCESSING RULES:
- Apply transformations systematically
- Document any ambiguous mappings
- Preserve original confidence scores
- Maintain entity-relationship correspondence"""
        super().__init__(client, model_name, system_prompt)

    def process(self, entities: List[KGEntity], relationships: List[KnowledgeTriple]) -> Tuple[List[KGEntity], List[KnowledgeTriple]]:
        """Align entities and relationships to standard schema."""
        aligned_entities = self.align_entities(entities)[0]
        aligned_relationships = self.align_relationships(relationships)
        return aligned_entities, aligned_relationships

    # ===== 【改动】强制映射到 12 类 =====
    def align_entities(self, entities: List[KGEntity]) -> Tuple[List[KGEntity], int, int, float]:
        """Classify entity types using standard biomedical categories."""
        for entity in entities:
            entity.entity_type = self._classify_entity_type(entity.name, entity.entity_type)
        return entities, 0, 0, 0.0

    # ===== 【改动】优先用已有类型做标准化映射；若未识别，走规则分类 =====
    def _classify_entity_type(self, entity_name: str, current_type: str = "") -> str:
        """
        Classify entity type with 12-class schema.
        Priority: 1) normalization map  2) rule-based fallback
        """
        # 1. 原类型已在映射表中，直接映射
        if current_type:
            key = current_type.strip().upper()
            if key in TYPE_NORMALIZATION_MAP:
                return TYPE_NORMALIZATION_MAP[key]

        # 2. 否则走规则分类
        name_lower = entity_name.lower() if entity_name else ""
        tokens = [t for t in re.split(r'[\s\-_/(),]+', name_lower) if t]
        last_token = tokens[-1] if tokens else ""

        # Drug-name morphology: suffix-anchored, so "bone"/"protocol" are not drugs.
        if last_token.endswith(('mycin', 'micin', 'icin', 'cillin', 'statin', 'floxacin',
                                'cycline', 'prazole', 'conazole', 'sartan', 'olol', 'azepam',
                                'tinib', 'mab')):
            return "CHEMICAL_OR_DRUG"
        if any(w in name_lower for w in ('inhibitor', 'aspirin', 'ibuprofen', 'antagonist', 'agonist')):
            return "CHEMICAL_OR_DRUG"

        # Chemical morphology. Suffix-anchored on the final token and length-guarded:
        # the previous substring test classified "bone" (contains "one"),
        # "protocol" and "molecule" (contain "ol") as CHEMICAL_OR_DRUG.
        _CHEMICAL_STOPWORDS = {'protocol', 'protocols', 'control', 'controls', 'model', 'models'}
        if (len(last_token) >= 6
                and last_token not in _CHEMICAL_STOPWORDS
                and last_token.endswith(('acid', 'ide', 'ate', 'one', 'ol', 'amine', 'ose'))):
            return "CHEMICAL_OR_DRUG"

        # Gene patterns (all uppercase, short)
        if entity_name and entity_name.isupper() and len(entity_name) <= 10:
            return "GENE"

        # Protein patterns
        if any(s in name_lower for s in ['ase', 'receptor', 'protein', 'antibody']):
            return "PROTEIN"

        # Disease patterns
        if any(k in name_lower for k in ['cancer', 'disease', 'syndrome', 'disorder', 'itis', 'osis']):
            return "DISEASE"

        # Environmental factor patterns
        if any(k in name_lower for k in ['microgravity', 'radiation', 'hypoxia', 'spaceflight', 'hypergravity']):
            return "ENVIRONMENTAL_FACTOR"

        # Method patterns
        if any(k in name_lower for k in ['pcr', 'elisa', 'blot', 'assay', 'sequencing', 'spectrometry']):
            return "METHOD"

        return "Other"

    def align_relationships(self, triples: List[KnowledgeTriple]) -> List[KnowledgeTriple]:
        """Normalize relationship labels."""
        for triple in triples:
            triple.relation = self._normalize_relation(triple.relation)
        return triples

    # ===== 【未改动】KARMA 原版 _normalize_relation =====
    def _normalize_relation(self, relation: str) -> str:
        """Standardize relation labels."""
        synonyms = {
            "inhibit": "inhibits", "inhibited": "inhibits",
            "treat": "treats", "treated": "treats",
            "cause": "causes", "caused": "causes",
            "activate": "activates", "activates": "activates",
            "associated with": "associated_with",
            "interacts with": "interacts_with"
        }
        return synonyms.get(relation.lower(), relation.lower())