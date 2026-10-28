import os
import re
import unicodedata
import yaml
from pathlib import Path
from typing import Any, Optional, Dict, Set

_ROOT = Path(__file__).parent.parent
_CONFIG_PATH = _ROOT / "config" / "pipeline.yaml"


def _load_raw_config() -> dict:
    if not _CONFIG_PATH.exists():
        return {}
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_variables(value: Any, config: dict) -> Any:
    if isinstance(value, str):
        for match in re.findall(r"\$\{([^}]+)\}", value):
            parts = match.split(".")
            current = config
            found = True
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current.get(part)
                else:
                    found = False
                    break
            if found and current is not None:
                value = value.replace(f"${{{match}}}", str(current))
            else:
                env_val = os.getenv(match)
                if env_val is not None:
                    value = value.replace(f"${{{match}}}", env_val)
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
        if (
            hasattr(self, "_frozen")
            and self._frozen
            and name not in ("_frozen", "_initialized", "_cfg", "_types_by_upper_cache")
        ):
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
        keys = path.split(".")
        current = self._cfg
        for key in keys:
            if isinstance(current, dict):
                current = current.get(key)
            else:
                return default
        return current if current is not None else default

    def get_bioportal_api_key(self) -> str:
        api_key = self.get_nested("bioportal.api_key")
        # 没解析出来的占位符要当成"没配"：pipeline.yaml 里写的是 ``${BIOPORTAL_API_KEY}``，
        # 环境里没有该变量时留下的是字面量字符串（真值），调用方会给它当"已配置"去 401。
        if isinstance(api_key, str):
            api_key = api_key.strip()
            if api_key.startswith("${") and api_key.endswith("}"):
                api_key = ""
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
            weights.get("confidence", 0.333) * confidence
            + weights.get("clarity", 0.333) * clarity
            + weights.get("relevance", 0.333) * relevance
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

        The type catalogue mixes cases (``DISEASE`` but ``Other``), so an upper-cased
        input must be compared against upper-cased keys — comparing against the raw
        keys made the catch-all ``Other`` impossible to validate.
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

    @property
    def fallback_entity_type(self) -> str:
        """兜底类别的**规范写法**（配置里是驼峰 ``Other``，不是 ``OTHER``）。"""
        return self._types_by_upper.get("OTHER", "Other")

    def canonical_entity_type(self, etype: Optional[str]) -> str:
        """把任意类型串收敛成合法类型键；认不出来就落到兜底类别。

        与 :meth:`normalize_entity_type` 的差别只在"未知怎么办"：后者返回 ``None``
        （校验场景让调用方自己决定），前者**总是**给出一个合法值（落库场景）。
        大小写不敏感，所以 LLM 吐出的 ``Phenotype`` / ``Gene`` 会回到 ``PHENOTYPE``
        / ``GENE``，而 ``TIME_POINT`` 这类体系外的词会回到 ``Other``。
        """
        return self.normalize_entity_type(etype) or self.fallback_entity_type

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
        "ingestion",
        "chunker",
        "entity_extraction",
        "normalization",
        "relation_extraction",
        "schema_alignment",
        "evaluator",
        "dedup",
        "neo4j_import",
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
        return self.agent_chain.get(
            "schema_alignment", {"normalize_relations": True, "relation_synonyms": {}}
        )

    @property
    def conflict_resolution(self) -> dict:
        return self.agent_chain.get(
            "conflict_resolution",
            {
                "enabled": True,
                "use_llm": True,
            },
        )

    @property
    def reasoning(self) -> dict:
        """推理阶段默认值（见 config/pipeline.yaml 的 reasoning 段）。"""
        return self._cfg.get("reasoning", {})

    @property
    def quality_scoring(self) -> dict:
        return self._cfg.get(
            "quality_scoring",
            {
                "mode": "llm",
                "model_path": None,
                "max_retries": 2,
                "quality_threshold": 0.5,
            },
        )

    @property
    def evaluator(self) -> dict:
        return self.agent_chain.get(
            "evaluator",
            {
                "integration_threshold": 0.6,
                "domain": "space biology",
            },
        )

    @property
    def logging(self) -> dict:
        return self._cfg.get("logging", {})

    @property
    def storage(self) -> dict:
        """知识图谱存储配置（``storage`` 段）。

        缺省保持历史行为：sqlite 主存、不自动导出 JSON。显式传 ``.json``
        路径的调用方仍走原 JSON 分支，因此旧命令不受影响。
        """
        return self._cfg.get(
            "storage",
            {
                "backend": "sqlite",
                "export_json": False,
                "export_json_dir": "data/final",
            },
        )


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


def canonical_entity_type(etype: Optional[str]) -> str:
    """任意类型串 → 合法类型键（未知落到兜底类别）。落库前一律走这里。"""
    return get_config().canonical_entity_type(etype)


def is_valid_entity_type(etype: Optional[str]) -> bool:
    return get_config().is_valid_entity_type(etype)


#: 实体名"比较键"用的保守单数化表：只收明确的单复数同义词。比较键**只用于判断
#: 两个名字是否为同一个**，显示名永远保留原样。
_IRREGULAR_PLURALS = {
    "mice": "mouse",
    "geese": "goose",
    "feet": "foot",
    "teeth": "tooth",
    "men": "man",
    "women": "woman",
    "children": "child",
    "people": "person",
    "criteria": "criterion",
    "phenomena": "phenomenon",
    "analyses": "analysis",
    "diagnoses": "diagnosis",
    "nuclei": "nucleus",
    "bacteria": "bacterium",
    "stimuli": "stimulus",
    "indices": "index",
    "matrices": "matrix",
    "vertices": "vertex",
    "larvae": "larva",
    "mitochondria": "mitochondrion",
}

#: 以 s 结尾但单复数同形（或本身就是单数）的词，不参与单数化。
_PLURAL_INVARIANT = {"species", "series", "rabies", "diabetes", "herpes", "measles"}


def singularize(token: str) -> str:
    """把英文复数压成单数（保守规则，**只用于比较键**）。

    只处理 -ies→-y、-{ss,sh,ch,x,z}es→去 es、以及普通 -s；-ss/-us/-is 结尾不动
    （status/analysis 这类词去掉尾字母会撞上别的实体）。规则保守是有意的：比较键上
    的误合会让两个不同实体被**确定性合并**，代价远高于漏合。
    """
    if not token:
        return token
    if token in _PLURAL_INVARIANT:
        return token
    irregular = _IRREGULAR_PLURALS.get(token)
    if irregular:
        return irregular
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("sses", "shes", "ches", "xes", "zes")):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def normalize_entity_name(name: str) -> str:
    """实体名的"同一性归一"：NFKC 折兼容字符，大小写/空白/连字符/下划线都不算差异。"""
    raw = unicodedata.normalize("NFKC", str(name or ""))
    return re.sub(r"[\s\-_]+", "", raw.lower())


def entity_compare_key(name: str) -> str:
    """实体名的**比较键**（不参与显示）：同一性归一 + 保守单数化。

    让 `mice`/`mouse`、`kinases`/`kinase` 落进同一个桶，省掉低价值的 LLM 判定。
    """
    return singularize(normalize_entity_name(name))


def get_bioportal_api_key() -> str:
    return get_config().get_bioportal_api_key()
