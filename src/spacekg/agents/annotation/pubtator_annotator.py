from spacekg.paths import ROOT  # noqa: E402
"""PubTator 标注器。调用本地或远程接口并解析标注。"""

import json
import time
import re
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from collections import defaultdict

import requests

PUBTATOR_API_BASE = "https://www.ncbi.nlm.nih.gov/research/pubtator-api/publications/export"

PUBTATOR_TYPE_MAP = {
    "Gene": "GENE",
    "Disease": "DISEASE",
    "Chemical": "CHEMICAL_OR_DRUG",
    "Species": "ORGANISM",
    "CellLine": "CELL_LINE",
    "SNP": "SNP",
    "Mutation": "MUTATION",
    "ProteinMutation": "MUTATION",
    "DNAMutation": "MUTATION",
}

CACHE_DIR = ROOT / "cache" / "pubtator"

FORMAT_PUBTATOR = "pubtator"

@dataclass
class PubTatorAnnotation:
    """一条 PubTator 标注（实体提及）。"""

    pmid: str
    term: str
    type: str
    mapped_type: str
    start: int
    end: int
    identifier: str
    source: str = "pubtator"

    def to_dict(self) -> Dict:
        return {
            "pmid": self.pmid,
            "term": self.term,
            "type": self.type,
            "mapped_type": self.mapped_type,
            "start": self.start,
            "end": self.end,
            "identifier": self.identifier,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "PubTatorAnnotation":
        return cls(**data)

class PubTatorAnnotator:
    """
    PubTator Central API 标注器

    使用方式:
        annotator = PubTatorAnnotator(proxy=None)
        annotations = annotator.annotate_by_doi("10.1093/nar/gkaa123")
        annotations = annotator.annotate_by_pmid("26739349")
    """

    def __init__(
        self,
        cache_dir: Path = None,
        proxy: str = None,
        format: str = FORMAT_PUBTATOR,
        debug: bool = False,
        min_interval: float = 0.5,
        offline: bool = False,
    ):
        """
        Args:
            cache_dir: 缓存目录
            proxy: 代理地址，如 "http://127.0.0.1:7890"，None 表示不使用代理
            format: 输出格式，'pubtator' 最稳定
            debug: 是否开启调试输出
            min_interval: 请求间隔（秒）
        """
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.proxy = proxy
        self.format = format
        self.debug = debug
        self.min_interval = min_interval
        self.offline = bool(offline)

        self._last_request_time = 0
        self._cache_hit = 0
        self._cache_miss = 0

        self._pmid_cache: Dict[str, str] = {}
        self._pmid_cache_path = self.cache_dir / "doi_to_pmid_cache.json"
        self._load_pmid_cache()

        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/plain, application/json",
        }

        if self.proxy:
            self._check_proxy()

    def _check_proxy(self):
        """检查代理是否可用"""
        try:
            test_url = "http://httpbin.org/ip"
            resp = requests.get(test_url, proxies=self._get_proxies(), timeout=5)
            if resp.status_code == 200:
                self._log(f"Proxy {self.proxy} is working")
            else:
                self._log(f"Proxy {self.proxy} returned status {resp.status_code}")
        except Exception as e:
            self._log(f"Proxy {self.proxy} is not available: {e}")
            self._log("Will continue without proxy")
            self.proxy = None

    def _load_pmid_cache(self):
        """加载 DOI->PMID 映射缓存"""
        if self._pmid_cache_path.exists():
            try:
                with open(self._pmid_cache_path, "r", encoding="utf-8") as f:
                    self._pmid_cache = json.load(f)
                if self.debug:
                    print(f"  [DEBUG] Loaded {len(self._pmid_cache)} DOI->PMID mappings")
            except Exception as e:
                if self.debug:
                    print(f"  [DEBUG] Failed to load PMID cache: {e}")
                self._pmid_cache = {}

    def _save_pmid_cache(self):
        """保存 DOI->PMID 映射缓存"""
        try:
            with open(self._pmid_cache_path, "w", encoding="utf-8") as f:
                json.dump(self._pmid_cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            if self.debug:
                print(f"  [DEBUG] Failed to save PMID cache: {e}")

    def _get_annotation_cache_path(self, identifier: str, id_type: str = "doi") -> Path:
        """获取标注缓存文件路径"""
        key = f"{id_type}_{identifier}"
        hashed = hashlib.md5(key.encode()).hexdigest()[:16]
        return self.cache_dir / f"annotations_{hashed}.json"

    def _load_annotation_cache(self, identifier: str, id_type: str = "doi") -> Optional[List[Dict]]:
        """从缓存加载标注"""
        cache_path = self._get_annotation_cache_path(identifier, id_type)
        if cache_path.exists():
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return None

    def _save_annotation_cache(self, identifier: str, data: List[Dict], id_type: str = "doi"):
        """保存标注到缓存"""
        cache_path = self._get_annotation_cache_path(identifier, id_type)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _get_proxies(self) -> Optional[Dict[str, str]]:
        if self.proxy:
            return {"http": self.proxy, "https": self.proxy}
        return None

    def _rate_limit(self):
        """API 频率限制"""
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_time = time.time()

    def _log(self, msg: str):
        if self.debug:
            print(f"  [DEBUG] {msg}")

    def doi_to_pmid(self, doi: str, force: bool = False) -> Optional[str]:
        """
        将 DOI 转换为 PMID

        使用多个 API 源:
        1. NCBI idconv (主)
        2. Europe PMC (备用)
        """
        doi = doi.strip()
        if not doi:
            return None
        if self.offline:
            return self._pmid_cache.get(doi)

        if not force and doi in self._pmid_cache:
            return self._pmid_cache[doi]

        self._rate_limit()

        try:
            url = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
            params = {"ids": doi, "format": "json"}
            resp = requests.get(
                url, params=params, headers=self.headers, proxies=self._get_proxies(), timeout=10
            )

            if resp.status_code == 200:
                data = resp.json()
                records = data.get("records", [])
                if records:
                    pmid = records[0].get("pmid")
                    if pmid:
                        self._pmid_cache[doi] = str(pmid)
                        self._save_pmid_cache()
                        self._log(f"DOI->PMID: {doi} -> {pmid} (NCBI)")
                        return str(pmid)

                    pmcid = records[0].get("pmcid")
                    if pmcid:
                        resp2 = requests.get(
                            url,
                            params={"ids": pmcid, "format": "json"},
                            headers=self.headers,
                            proxies=self._get_proxies(),
                            timeout=10,
                        )
                        if resp2.status_code == 200:
                            data2 = resp2.json()
                            records2 = data2.get("records", [])
                            if records2 and records2[0].get("pmid"):
                                pmid = records2[0]["pmid"]
                                self._pmid_cache[doi] = str(pmid)
                                self._save_pmid_cache()
                                self._log(f"DOI->PMID: {doi} -> {pmid} (NCBI via PMCID)")
                                return str(pmid)
        except Exception as e:
            self._log(f"NCBI idconv error: {e}")

        try:
            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
            params = {
                "query": f'doi:"{doi}"',
                "format": "json",
                "resultType": "core",
                "pageSize": 1,
            }
            resp = requests.get(
                url, params=params, headers=self.headers, proxies=self._get_proxies(), timeout=10
            )

            if resp.status_code == 200:
                data = resp.json()
                results = data.get("resultList", {}).get("result", [])
                if results:
                    pmid = results[0].get("pmid")
                    if pmid:
                        self._pmid_cache[doi] = str(pmid)
                        self._save_pmid_cache()
                        self._log(f"DOI->PMID: {doi} -> {pmid} (Europe PMC)")
                        return str(pmid)
        except Exception as e:
            self._log(f"Europe PMC error: {e}")

        self._log(f"DOI->PMID: {doi} -> None")
        return None

    def _request_pubtator(self, ids: List[Union[str, int]], id_type: str = "pmid") -> Optional[str]:
        """
        调用 PubTator API

        Args:
            ids: ID 列表
            id_type: 'pmid' 或 'doi'

        Returns:
            API 响应文本 (PubTator 格式)
        """
        if self.offline:
            return None
        self._rate_limit()

        if not ids:
            return None

        ids = [str(id).strip() for id in ids if str(id).strip()]

        if not ids:
            return None

        id_param = f"{id_type}s"
        id_str = ",".join(str(i) for i in ids)
        url = f"{PUBTATOR_API_BASE}/{self.format}?{id_param}={id_str}"

        self._log(f"Requesting: {url[:100]}...")

        try:
            resp = requests.get(url, headers=self.headers, proxies=self._get_proxies(), timeout=60)

            if self.debug:
                self._log(f"Response status: {resp.status_code}")
                if resp.status_code != 200:
                    self._log(f"Response: {resp.text[:200]}")

            if resp.status_code == 200:
                return resp.text
            elif resp.status_code == 429:
                self._log("Rate limited, waiting 3 seconds...")
                time.sleep(3)
                return self._request_pubtator(ids, id_type)
            else:
                return None

        except requests.exceptions.ProxyError as e:
            self._log(f"Proxy error: {e}")
            self._log("Trying without proxy...")
            self.proxy = None
            return self._request_pubtator(ids, id_type)
        except Exception as e:
            self._log(f"Request error: {e}")
            return None

    def _parse_pubtator_format(self, text: str) -> List[PubTatorAnnotation]:
        """
        解析 PubTator 制表符分隔格式

        格式: PMID\tStart\tEnd\tText\tType\tIdentifier
        示例: 26739349\t168\t177\tSTAT3\tGene\t6774
        """
        annotations = []

        for line in text.strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split("\t")
            if len(parts) < 6:
                continue

            try:
                pmid = parts[0].strip()
                start = int(parts[1])
                end = int(parts[2])
                term = parts[3].strip()
                term_type = parts[4].strip()
                identifier = parts[5].strip() if len(parts) > 5 else ""

                if term_type not in PUBTATOR_TYPE_MAP:
                    continue

                mapped_type = PUBTATOR_TYPE_MAP[term_type]

                annotations.append(
                    PubTatorAnnotation(
                        pmid=pmid,
                        term=term,
                        type=term_type,
                        mapped_type=mapped_type,
                        start=start,
                        end=end,
                        identifier=identifier,
                    )
                )
            except (ValueError, IndexError) as e:
                self._log(f"Parse error on line: {line[:50]}... {e}")
                continue

        return annotations

    def annotate_by_pmid(self, pmid: Union[str, int]) -> List[PubTatorAnnotation]:
        """
        通过 PMID 获取标注

        Args:
            pmid: PubMed ID (字符串或整数)

        Returns:
            标注列表
        """
        pmid = str(pmid).strip()
        if not pmid:
            return []

        cached = self._load_annotation_cache(pmid, "pmid")
        if cached is not None:
            self._cache_hit += 1
            self._log(f"Cache hit: {pmid}")
            return [PubTatorAnnotation.from_dict(a) for a in cached]

        self._cache_miss += 1
        self._log(f"Cache miss: {pmid}")
        if self.offline:
            return []

        response = self._request_pubtator([pmid], "pmid")
        if response is None:
            return []

        annotations = self._parse_pubtator_format(response)

        if annotations:
            self._save_annotation_cache(pmid, [a.to_dict() for a in annotations], "pmid")

        self._log(f"Found {len(annotations)} annotations for PMID {pmid}")
        return annotations

    def annotate_by_doi(self, doi: str) -> List[PubTatorAnnotation]:
        """
        通过 DOI 获取标注（自动转换 DOI -> PMID）

        Args:
            doi: DOI 字符串

        Returns:
            标注列表
        """
        doi = doi.strip()
        if not doi:
            return []

        cached = self._load_annotation_cache(doi, "doi")
        if cached is not None:
            self._cache_hit += 1
            self._log(f"Cache hit: {doi}")
            return [PubTatorAnnotation.from_dict(a) for a in cached]

        self._cache_miss += 1
        self._log(f"Cache miss: {doi}")
        if self.offline:
            return []

        pmid = self.doi_to_pmid(doi)
        if not pmid:
            self._log(f"No PMID found for DOI: {doi}")
            return []

        annotations = self.annotate_by_pmid(pmid)

        if annotations:
            self._save_annotation_cache(doi, [a.to_dict() for a in annotations], "doi")

        return annotations

    def apply_to_text(self, text: str, doi: str) -> Tuple[str, int, Dict[str, int]]:
        """
        对文本应用 PubTator 标注

        Args:
            text: 原始文本
            doi: DOI

        Returns:
            (标注后的文本, 标注数量, 各类型统计)
        """
        annotations = self.annotate_by_doi(doi)
        if not annotations:
            return text, 0, {}

        count = 0
        type_stats = defaultdict(int)

        by_term: Dict[str, str] = {}
        for ann in sorted(annotations, key=lambda a: (-len(a.term or ""), a.start)):
            term = (ann.term or "").strip()
            if not term or term in by_term:
                continue
            by_term[term] = ann.mapped_type

        if not by_term:
            return text, 0, {}

        pattern = re.compile("|".join(re.escape(t) for t in sorted(by_term, key=len, reverse=True)))
        used: set = set()

        def _replace(match: "re.Match") -> str:
            term = match.group(0)
            if term in used:
                return term
            used.add(term)
            type_stats[by_term[term]] += 1
            return f"@[{by_term[term]}]${term}$"

        annotated_text = pattern.sub(_replace, text)
        count = len(used)

        return annotated_text, count, dict(type_stats)

