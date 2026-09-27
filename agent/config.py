import os
import re
import yaml
from pathlib import Path
from typing import Any, Optional, Dict, Set

_ROOT = Path(__file__).parent.parent
_CONFIG_PATH = _ROOT / "config" / "pipeline.yaml"


def _load_raw_config() -> dict:
    if not _CONFIG_PATH.exists():
        return {}
    with open(_CONFIG_PATH, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _resolve_variables(value: Any, config: dict) -> Any:
    if isinstance(value, str):
        for match in re.findall(r'\$\{([^}]+)\}', value):
            parts = match.split('.')
            current = config
            found = True
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current.get(part)
                else:
                    found = False
                    break
            if found and current is not None:
                value = value.replace(f'${{{match}}}', str(current))
            else:
                env_val = os.getenv(match)
                if env_val is not None:
                    value = value.replace(f'${{{match}}}', env_val)
        return value
    elif isinstance(value, dict):
        return {k: _resolve_variables(v, config) for k, v in value.items()}
    elif isinstance(value, list):
        return [_resolve_variables(v, config) for v in value]
    return value


class PipelineConfig:
    _instance: Optional["PipelineConfig"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        raw = _load_raw_config()
        self._cfg = _resolve_variables(raw, raw)
        object.__setattr__(self, "_types_by_upper_cache", None)
        self._frozen = True
        self._initialized = True

    def __setattr__(self, name, value):
        if (hasattr(self, '_frozen') and self._frozen
                and name not in ('_frozen', '_initialized', '_cfg', '_types_by_upper_cache')):
            raise AttributeError(f"PipelineConfig is frozen, cannot set attribute '{name}'")
        super().__setattr__(name, value)

    def __setitem__(self, key, value):
        raise TypeError("PipelineConfig does not support item assignment (frozen)")

    def reload(self):
        raw = _load_raw_config()
        self._cfg = _resolve_variables(raw, raw)
        self._types_by_upper_cache = None

    def __getitem__(self, key: str) -> dict:
        return self._cfg.get(key, {})

    def get(self, key: str, default: Any = None) -> Any:
        return self._cfg.get(key, default)

    def get_nested(self, path: str, default: Any = None) -> Any:
        keys = path.split('.')
        current = self._cfg
        for key in keys:
            if isinstance(current, dict):
                current = current.get(key)
            else:
                return default
        return current if current is not None else default

    def get_bioportal_api_key(self) -> str:
        api_key = self.get_nested("bioportal.api_key")
        if api_key:
            return api_key
        return os.getenv("BIOPORTAL_API_KEY", "")

    def get_llm_timeout(self) -> float:
        timeout = self.get_nested("agent.llm.timeout")
        if timeout is not None:
            return float(timeout)
        timeout = self.get_nested("entity_extraction.llm_timeout")
        if timeout is not None:
            return float(timeout)
        return 600.0

    def get_chunk_timeout(self) -> float:
        timeout = self.get_nested("agent.llm.chunk_timeout")
        if timeout is not None:
            return float(timeout)
        timeout = self.get_nested("entity_extraction.chunk_timeout")
        if timeout is not None:
            return float(timeout)
        return 300.0

    def compute_quality_score(self, confidence: float, clarity: float, relevance: float) -> float:
        weights = self.quality_weights
        return (
            weights.get("confidence", 0.333) * confidence +
            weights.get("clarity", 0.333) * clarity +
            weights.get("relevance", 0.333) * relevance
        )

    @property
    def paths(self) -> dict:
        return self._cfg.get("paths", {})

    def path(self, key: str) -> Path:
        relative = self.paths.get(key, "")
        return _ROOT / relative if relative else _ROOT

    @property
    def entity_definitions(self) -> dict:
        return self._cfg.get("entity_types", {}).get("definitions", {})

    @property
    def allowed_entity_types(self) -> Set[str]:
        return set(self.entity_definitions.keys())

    @property
    def _types_by_upper(self) -> Dict[str, str]:
        """Canonical type key per upper-cased name.

        The type catalogue mixes cases (``DISEASE`` but ``Other``), so comparing an
        upper-cased input against the raw keys made the catch-all ``Other`` type
        impossible to validate — it was rejected by ``normalize_entity_type``, by
        the Neo4j importer and by the annotator.
        """
        cached = self._types_by_upper_cache
        if cached is None:
            cached = {key.upper(): key for key in self.entity_definitions}
            self._types_by_upper_cache = cached
        return cached

    @property
    def type_priority(self) -> dict:
        return self._cfg.get("entity_types", {}).get("priority", {})

    def normalize_entity_type(self, etype: Optional[str]) -> Optional[str]:
        if not etype:
            return None
        return self._types_by_upper.get(str(etype).upper().strip())

    def is_valid_entity_type(self, etype: Optional[str]) -> bool:
        return self.normalize_entity_type(etype) is not None

    @property
    def quality_weights(self) -> Dict[str, float]:
        weights = self.evaluator.get("weights", {})
        return {
            "confidence": weights.get("confidence", 0.333),
            "clarity": weights.get("clarity", 0.333),
            "relevance": weights.get("relevance", 0.333),
        }

    @property
    def quality_threshold(self) -> float:
        return self.quality_scoring.get("quality_threshold", 0.5)

    @property
    def relevance_threshold(self) -> float:
        return self.agent_chain.get("chunker", {}).get("relevance_threshold", 0.2)

    @property
    def entity_similarity_threshold(self) -> float:
        return self.deduplication.get("entity_similarity_threshold", 0.85)

    @property
    def hyperedge_similarity_threshold(self) -> float:
        return self.deduplication.get("hyperedge_similarity_threshold", 0.92)

    @property
    def agent_chain(self) -> dict:
        return self._cfg.get("agent", {}).get("chain", {})

    _DEFAULT_AGENT_ORDER = [
        "ingestion", "chunker",
        "entity_extraction", "normalization",
        "relation_extraction", "schema_alignment",
        "evaluator",
        "dedup", "neo4j_import"
    ]

    @property
    def agent_order(self) -> list:
        order = self.agent_chain.get("order", self._DEFAULT_AGENT_ORDER)
        return order if order else self._DEFAULT_AGENT_ORDER

    def is_agent_enabled(self, name: str) -> bool:
        return self.agent_chain.get(name, {}).get("enabled", True)

    def is_summarizer_enabled(self) -> bool:
        return self.agent_chain.get("summarizer", {}).get("enabled", True)

    def is_annotator_enabled(self) -> bool:
        return self.agent_chain.get("annotator", {}).get("enabled", False)

    @property
    def chunking(self) -> dict:
        return self._cfg.get("chunking", {})

    @property
    def entity_extraction(self) -> dict:
        return self._cfg.get("entity_extraction", {})

    @property
    def relation_extraction(self) -> dict:
        return self._cfg.get("relation_extraction", {})

    @property
    def normalization(self) -> dict:
        return self._cfg.get("normalization", {})

    @property
    def deduplication(self) -> dict:
        return self._cfg.get("deduplication", {})

    @property
    def neo4j(self) -> dict:
        return self._cfg.get("neo4j", {})

    @property
    def schema_alignment(self) -> dict:
        return self.agent_chain.get("schema_alignment", {
            "normalize_relations": True, "relation_synonyms": {}
        })

    @property
    def conflict_resolution(self) -> dict:
        return self.agent_chain.get("conflict_resolution", {
            "enabled": True, "use_llm": True,
        })

    @property
    def reasoning(self) -> dict:
        """推理阶段默认值（见 config/pipeline.yaml 的 reasoning 段）。"""
        return self._cfg.get("reasoning", {})

    @property
    def quality_scoring(self) -> dict:
        return self._cfg.get("quality_scoring", {
            "mode": "llm", "model_path": None, "max_retries": 2, "quality_threshold": 0.5,
        })

    @property
    def evaluator(self) -> dict:
        return self.agent_chain.get("evaluator", {
            "integration_threshold": 0.6, "domain": "space biology",
        })

    @property
    def logging(self) -> dict:
        return self._cfg.get("logging", {})


_config = None


def get_config() -> PipelineConfig:
    global _config
    if _config is None:
        _config = PipelineConfig()
    return _config


def compute_quality_score(confidence: float, clarity: float, relevance: float) -> float:
    return get_config().compute_quality_score(confidence, clarity, relevance)


def normalize_entity_type(etype: Optional[str]) -> Optional[str]:
    return get_config().normalize_entity_type(etype)


def is_valid_entity_type(etype: Optional[str]) -> bool:
    return get_config().is_valid_entity_type(etype)

def get_bioportal_api_key() -> str:
    return get_config().get_bioportal_api_key()