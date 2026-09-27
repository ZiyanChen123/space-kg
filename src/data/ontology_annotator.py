"""
ontology_annotator.py - 基于BioPortal API的术语标注器
使用 BioPortal Annotator API 进行实体标注
标注格式: @[ONTOLOGY:PATH]${term}$
"""

import os
import json
import asyncio
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

# ============================================================
# 加载配置
# ============================================================

ROOT_DIR = Path(__file__).parent.parent.parent
ENV_PATH = ROOT_DIR / "config" / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=True)

BIOPORTAL_API_KEY = os.getenv("BIOPORTAL_API_KEY", "")
BIOPORTAL_BASE_URL = os.getenv("BIOPORTAL_BASE_URL", "https://data.bioontology.org")
BIOPORTAL_TIMEOUT = float(os.getenv("BIOPORTAL_TIMEOUT", "60.0"))

HTTP_PROXY = os.getenv("HTTP_PROXY", os.getenv("http_proxy", ""))
HTTPS_PROXY = os.getenv("HTTPS_PROXY", os.getenv("https_proxy", ""))


# ============================================================
# 兼容 httpx 新旧版本的代理配置
# ============================================================

def get_proxy_config(proxy_url: str = None):
    """
    根据 httpx 版本返回代理配置
    """
    if not proxy_url:
        return None
    
    # 检查 httpx 版本
    try:
        import httpx
        version = tuple(int(x) for x in httpx.__version__.split('.')[:2])
        
        if version >= (0, 27):
            # 新版本 (>=0.27): 使用 proxy 参数，传入 Proxy 对象
            return httpx.Proxy(url=proxy_url)
        else:
            # 旧版本: 使用 proxies 字典
            return {"http://": proxy_url, "https://": proxy_url}
    except Exception:
        return None


# ============================================================
# BioPortal API 标注器
# ============================================================

class BioPortalAnnotator:
    """
    基于BioPortal Annotator API的标注器
    
    标注格式: @[ONTOLOGY:PATH]${term}$
    其中 ONTOLOGY 是本体缩写，PATH 是 / 分隔的层级路径
    
    使用方式:
        annotator = BioPortalAnnotator(api_key="your_key")
        annotated_text, count, stats = annotator.annotate(text)
    """
    
    def __init__(
        self,
        api_key: str = None,
        base_url: str = None,
        cache_dir: Path = None,
        min_term_length: int = 3,
        min_confidence: float = 0.3,
        ontologies: List[str] = None,
        timeout: float = None,
        proxy: str = None,
        debug: bool = False,
    ):
        self.api_key = api_key or BIOPORTAL_API_KEY
        if not self.api_key:
            raise ValueError("BioPortal API Key required")
            
        self.base_url = base_url or BIOPORTAL_BASE_URL
        self.min_term_length = min_term_length
        self.min_confidence = min_confidence
        self.ontologies = ontologies or []
        self.timeout = timeout or BIOPORTAL_TIMEOUT
        self.debug = debug
        
        self.proxy = proxy or HTTPS_PROXY or HTTP_PROXY or None
        
        if cache_dir is None:
            cache_dir = ROOT_DIR / "cache" / "bioportal_annotator"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self._cache_hit = 0
        self._cache_miss = 0
        self._api_calls = 0
        
        self._client: Optional[httpx.AsyncClient] = None
        
        self._term_to_path_cache: Dict[str, str] = {}
        self._path_cache_file = self.cache_dir / "term_path_cache.json"
        self._load_path_cache()
    
    def _load_path_cache(self):
        if self._path_cache_file.exists():
            try:
                with open(self._path_cache_file, 'r', encoding='utf-8') as f:
                    self._term_to_path_cache = json.load(f)
            except Exception:
                pass
    
    def _save_path_cache(self):
        try:
            with open(self._path_cache_file, 'w', encoding='utf-8') as f:
                json.dump(self._term_to_path_cache, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
    
    def _get_cache_key(self, text: str) -> str:
        text_hash = hashlib.md5(text[:2000].encode()).hexdigest()[:16]
        return f"ann_{text_hash}.json"
    
    def _get_cached_result(self, text: str) -> Optional[Dict]:
        cache_file = self.cache_dir / self._get_cache_key(text)
        if cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        return None
    
    def _save_cached_result(self, text: str, result: Dict):
        cache_file = self.cache_dir / self._get_cache_key(text)
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
    
    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            # 构建超时配置
            timeout_config = httpx.Timeout(self.timeout, connect=10.0)
            
            # 构建代理配置（兼容新旧版本）
            proxy_config = None
            if self.proxy:
                proxy_config = get_proxy_config(self.proxy)
            
            # 创建客户端
            if proxy_config is None:
                # 无代理
                self._client = httpx.AsyncClient(
                    timeout=timeout_config,
                    follow_redirects=True,
                    limits=httpx.Limits(max_keepalive_connections=5),
                )
            else:
                # 有代理 - httpx 新版本使用 proxy 参数
                try:
                    self._client = httpx.AsyncClient(
                        timeout=timeout_config,
                        proxy=proxy_config,
                        follow_redirects=True,
                        limits=httpx.Limits(max_keepalive_connections=5),
                    )
                except TypeError:
                    # 如果 proxy 参数不被接受，尝试 proxies
                    self._client = httpx.AsyncClient(
                        timeout=timeout_config,
                        proxies=proxy_config,
                        follow_redirects=True,
                        limits=httpx.Limits(max_keepalive_connections=5),
                    )
        return self._client
    
    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None
    
    # ============================================================
    # 核心标注方法
    # ============================================================
    
    async def annotate_async(self, text: str) -> Tuple[str, int, Dict[str, int]]:
        if not text or len(text) < 10:
            return text, 0, {}
        
        cached = self._get_cached_result(text)
        if cached is not None:
            self._cache_hit += 1
            return cached.get("text", text), cached.get("count", 0), cached.get("stats", {})
        
        self._cache_miss += 1
        self._api_calls += 1
        
        annotations = await self._call_annotator_api(text)
        
        if annotations is None:
            return text, 0, {}
        
        annotated_text, count, stats = self._apply_annotations(text, annotations)
        
        self._save_cached_result(text, {
            "text": annotated_text,
            "count": count,
            "stats": stats
        })
        
        return annotated_text, count, stats
    
    async def _call_annotator_api(self, text: str) -> Optional[List[Dict]]:
        client = await self._get_client()
        
        params = {
            "apikey": self.api_key,
            "text": text,
            "include": "prefLabel,synonym,definition",
            "longest_only": "true",
            "whole_word_only": "true",
        }
        
        if self.ontologies:
            params["ontologies"] = ",".join(self.ontologies)
        
        url = f"{self.base_url}/annotator"
        
        try:
            resp = await client.post(url, params=params)
            
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list):
                    return await self._parse_annotations(data)
                else:
                    return []
            elif resp.status_code == 429:
                await asyncio.sleep(2)
                return await self._call_annotator_api(text)
            else:
                return []
                
        except Exception:
            return None
    
    async def _parse_annotations(self, annotations_data: List[Dict]) -> List[Dict]:
        parsed = []
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            for item in annotations_data:
                concept = item.get("annotatedClass", {})
                if not concept:
                    continue
                
                links = concept.get("links", {})
                self_url = links.get("self", "")
                if not self_url:
                    continue
                
                ontology, cls = self._parse_self_url(self_url)
                if not ontology or not cls:
                    continue
                
                if self.ontologies and ontology not in self.ontologies:
                    continue
                
                path_labels = await self._get_paths_to_root(client, ontology, cls)
                if not path_labels:
                    path_labels = [concept.get("prefLabel", "")]
                
                path_str = "/".join(path_labels) if path_labels else ""
                tag_prefix = f"{ontology}:{path_str}" if path_str else ontology
                
                ann_list = item.get("annotations", [])
                if not ann_list:
                    term = concept.get("prefLabel", "")
                    if term and len(term) >= self.min_term_length:
                        parsed.append({
                            "term": term,
                            "start": 0,
                            "end": len(term),
                            "tag_prefix": tag_prefix,
                            "ontology_id": concept.get("@id", ""),
                            "pref_label": concept.get("prefLabel", term),
                            "match_type": "prefLabel",
                        })
                    continue
                
                for ann in ann_list:
                    term = ann.get("text", "")
                    if not term or len(term) < self.min_term_length:
                        continue
                    
                    start = ann.get("from", 0)
                    end = ann.get("to", len(term))
                    
                    parsed.append({
                        "term": term,
                        "start": start,
                        "end": end,
                        "tag_prefix": tag_prefix,
                        "ontology_id": concept.get("@id", ""),
                        "pref_label": concept.get("prefLabel", term),
                        "match_type": ann.get("matchType", ""),
                    })
        
        return parsed
    
    def _parse_self_url(self, self_url: str):
        parsed = urlparse(self_url)
        path_parts = parsed.path.split('/')
        
        try:
            ontologies_idx = path_parts.index('ontologies')
            classes_idx = path_parts.index('classes')
        except ValueError:
            return None, None
        
        ontology = path_parts[ontologies_idx + 1] if ontologies_idx + 1 < len(path_parts) else None
        cls = '/'.join(path_parts[classes_idx + 1:]) if classes_idx + 1 < len(path_parts) else None
        
        return ontology, cls
    
    async def _get_paths_to_root(self, client, ontology: str, cls: str) -> List[str]:
        cache_key = f"{ontology}:{cls}"
        if cache_key in self._term_to_path_cache:
            return self._term_to_path_cache[cache_key].split('/')
        
        url = f"{self.base_url}/ontologies/{ontology}/classes/{cls}/paths_to_root"
        
        try:
            resp = await client.get(url, params={"apikey": self.api_key})
            
            if resp.status_code == 200:
                paths_data = resp.json()
                if isinstance(paths_data, list) and paths_data:
                    path = paths_data[0]
                    labels = []
                    for node in path:
                        if isinstance(node, dict):
                            label = node.get("prefLabel", "")
                            if label:
                                labels.append(label)
                        elif isinstance(node, str):
                            labels.append(node)
                    
                    if labels:
                        path_str = "/".join(labels)
                        self._term_to_path_cache[cache_key] = path_str
                        # Persist so the next process does not re-issue one
                        # paths_to_root request per concept. Without this call the
                        # cache was loaded from disk but never written.
                        self._save_path_cache()
                        return labels
            
            return []
            
        except Exception:
            return []
    
    def _apply_annotations(self, text: str, annotations: List[Dict]) -> Tuple[str, int, Dict[str, int]]:
        if not annotations:
            return text, 0, {}
        
        sorted_anns = sorted(annotations, key=lambda x: x["start"], reverse=True)
        
        annotated_text = text
        count = 0
        stats = defaultdict(int)
        replaced_positions = set()
        
        for ann in sorted_anns:
            start = ann["start"]
            end = ann["end"]
            term = ann["term"]
            tag_prefix = ann.get("tag_prefix", "")
            
            if any(pos in replaced_positions for pos in range(start, end)):
                continue
            
            for pos in range(start, end):
                replaced_positions.add(pos)
            
            tag = f"@[{tag_prefix}]${term}$"
            annotated_text = annotated_text[:start] + tag + annotated_text[end:]
            
            count += 1
            stats[tag_prefix] += 1
        
        return annotated_text, count, dict(stats)
    
    # ============================================================
    # 同步接口
    # ============================================================
    
    def annotate(self, text: str) -> Tuple[str, int, Dict[str, int]]:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, self.annotate_async(text))
                    return future.result()
            else:
                return asyncio.run(self.annotate_async(text))
        except RuntimeError:
            return asyncio.run(self.annotate_async(text))
    
    def get_stats(self) -> Dict:
        return {
            "api_calls": self._api_calls,
            "cache_hit": self._cache_hit,
            "cache_miss": self._cache_miss,
            "cache_ratio": self._cache_hit / (self._cache_hit + self._cache_miss) if (self._cache_hit + self._cache_miss) > 0 else 0,
            "path_cache_size": len(self._term_to_path_cache),
            "ontologies": self.ontologies,
            "proxy": self.proxy or "None",
        }


# ============================================================
# 工厂函数
# ============================================================

def create_ontology_annotator(
    api_key: str = None,
    cache_dir: Path = None,
    min_term_length: int = 3,
    proxy: str = None,
    debug: bool = False,
    # Accepted for backwards compatibility; this factory talks to the BioPortal
    # REST API, so local-ontology options are unused.
    ontology_dir: Path = None,
    max_path_depth: int = 4,
    min_path_terms: int = 2,
    use_aliases: bool = True,
    enabled_ontologies: List[str] = None,
) -> BioPortalAnnotator:
    # `agent/core/annotator.py` calls this with `api_key=...`. The parameter did not
    # exist, so enabling `bioportal.enable` raised TypeError, which the caller's
    # broad `except Exception` turned into a silent "BioPortal disabled" warning.
    resolved_key = api_key or os.getenv("BIOPORTAL_API_KEY", "")
    if not resolved_key:
        raise ValueError("BIOPORTAL_API_KEY environment variable not set")

    return BioPortalAnnotator(
        api_key=resolved_key,
        cache_dir=cache_dir,
        min_term_length=min_term_length,
        min_confidence=0.3,
        ontologies=enabled_ontologies or [],
        proxy=proxy,
        debug=debug,
    )