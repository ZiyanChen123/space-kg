"""
downloader.py - 混合策略批量下载PDF
文件名格式: DOI.pdf（斜杠替换为下划线）
硬编码版本 - 从 config/.env 读取 API Key
"""

import os
import sys
import re
import csv
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Optional, Set, List, Dict

import requests
from dotenv import load_dotenv

# curl_cffi (Sci-Hub)
try:
    from curl_cffi import requests as curl_requests
    CURL_AVAILABLE = True
except ImportError:
    CURL_AVAILABLE = False
    print("WARNING: curl_cffi not installed, Sci-Hub may fail")

# ============================================================
# 加载 .env 配置
# ============================================================

# 直接指定 .env 路径
ENV_PATH = Path(r"D:\space_kg\config\.env")
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
    print(f"✅ Loaded .env from: {ENV_PATH}")
else:
    print(f"⚠️  .env not found: {ENV_PATH}")

# ============================================================
# 硬编码配置（根据你的需求修改）
# ============================================================

# 路径配置
CSV_FILE = Path(r"D:\space_kg\data\raw\publications.csv")  # 修改为你的CSV路径
SAVE_DIR = Path(r"D:\space_kg\data\raw\pdf")  # PDF保存目录

# 下载参数
PROXY_PORT = 7890  # 代理端口（0表示不使用代理）
ENABLE_PAID = True  # 是否启用付费下载
MAX_PAID = 100  # 最大付费数量
MAX_WORKERS = 3  # 并发线程数
BATCH_SIZE = 20  # 批次大小
TEST_MODE = False  # 测试模式（只下载1篇）
LIMIT = 0  # 限制下载数量（0=不限制）

# OpenAlex API Key（从 .env 读取）
OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY", "")
if not OPENALEX_API_KEY:
    print("❌ ERROR: OPENALEX_API_KEY not found in .env")
    print(f"   Please check: {ENV_PATH}")
    print("   Expected format: OPENALEX_API_KEY=your_key_here")
    sys.exit(1)
else:
    print(f"✅ OPENALEX_API_KEY loaded (length: {len(OPENALEX_API_KEY)})")

# ============================================================
# 其他配置
# ============================================================

# 代理设置
PROXY = f"http://127.0.0.1:{PROXY_PORT}" if PROXY_PORT else None

# 清除系统代理（使用自定义代理）
for var in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy']:
    os.environ.pop(var, None)
os.environ['NO_PROXY'] = '*'

# OpenAlex Headers
OPENALEX_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
    "Authorization": f"Bearer {OPENALEX_API_KEY}"
}

# 统计
stats = {"success": 0, "failed": 0, "skipped": 0, "paid": 0}
stats_lock = Lock()
print_lock = Lock()


def log(msg: str):
    with print_lock:
        print(msg)


def update_stats(key: str):
    with stats_lock:
        stats[key] = stats.get(key, 0) + 1


# ============================================================
# DOI 文件名处理
# ============================================================

def doi_to_filename(doi: str) -> str:
    """DOI 转安全文件名（替换非法字符）"""
    safe = doi.replace('/', '_').replace(':', '_').replace('\\', '_')
    safe = re.sub(r'[<>"|?*]', '', safe)
    return safe


def filename_to_doi(filename: str) -> Optional[str]:
    """从文件名还原 DOI"""
    stem = Path(filename).stem
    m = re.search(r'(10[._]\d{4,9}[._][-._;()/:A-Za-z0-9]+)', stem)
    if m:
        return m.group(1).replace('_', '/')
    return None


def is_pdf(filepath: Path) -> bool:
    """检查是否为有效PDF"""
    try:
        if not filepath.exists() or filepath.stat().st_size < 20 * 1024:
            return False
        with open(filepath, 'rb') as f:
            return f.read(4) == b'%PDF'
    except Exception:
        return False


def scan_existing() -> Set[str]:
    """扫描已下载的 PDF，返回 DOI 集合"""
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    for pdf in SAVE_DIR.glob("*.pdf"):
        if is_pdf(pdf):
            doi = filename_to_doi(pdf.name)
            if doi:
                done.add(doi)
            else:
                doi = extract_doi_from_pdf(pdf)
                if doi:
                    done.add(doi)
    return done


def extract_doi_from_pdf(filepath: Path) -> Optional[str]:
    """从 PDF 文件内容提取 DOI"""
    try:
        with open(filepath, 'rb') as f:
            content = f.read(100_000).decode('ascii', errors='ignore')
            m = re.search(r'(?:doi[:\s]*)?(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)', content, re.I)
            if m:
                return m.group(1).rstrip('.')
    except Exception:
        pass
    return None


# ============================================================
# 免费下载渠道
# ============================================================

def fetch_scihub(doi: str) -> Optional[bytes]:
    """Sci-Hub 下载"""
    if not CURL_AVAILABLE:
        return None
    mirrors = ['sci-hub.se', 'sci-hub.ru', 'sci-hub.st']
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/html,application/xhtml+xml",
    }
    for mirror in mirrors:
        try:
            resp = curl_requests.get(
                f"https://{mirror}/{doi}",
                headers=headers,
                impersonate="chrome120",
                timeout=30,
                allow_redirects=True,
                proxies={"http": PROXY, "https": PROXY} if PROXY else None
            )
            if resp.status_code != 200:
                continue
            html_text = resp.text
            if "cloudflare" in html_text.lower() or "captcha" in html_text.lower():
                continue

            pdf_url = None
            patterns = [
                r'<iframe[^>]*src="([^"]*\.pdf[^"]*)"',
                r'href="([^"]*\.pdf[^"]*)"',
                r"window\.location\.href\s*=\s*['\"]([^'\"]*\.pdf[^'\"]*)",
                r'<embed[^>]*src="([^"]*)"',
            ]
            for p in patterns:
                m = re.search(p, html_text)
                if m:
                    pdf_url = m.group(1)
                    break
            if not pdf_url:
                m = re.search(r'https?://[^\s"\'<>]+\.pdf', html_text)
                if m:
                    pdf_url = m.group(0)
            if not pdf_url:
                continue

            if pdf_url.startswith('//'):
                pdf_url = 'https:' + pdf_url
            elif pdf_url.startswith('/'):
                pdf_url = f"https://{mirror}{pdf_url}"

            resp2 = curl_requests.get(
                pdf_url,
                headers=headers,
                impersonate="chrome120",
                timeout=60,
                stream=True,
                proxies={"http": PROXY, "https": PROXY} if PROXY else None
            )
            if resp2.status_code == 200:
                return resp2.content
        except Exception:
            continue
    return None


def fetch_pmc(doi: str) -> Optional[bytes]:
    """PMC 下载"""
    try:
        r = requests.get(
            f"https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/?ids={doi}&format=json",
            timeout=15
        )
        if r.status_code != 200:
            return None
        data = r.json()
        records = data.get("records", [])
        if not records or not records[0].get("pmcid"):
            return None
        pmcid = records[0]["pmcid"]
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = curl_requests.get(
            f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/",
            headers=headers,
            impersonate="chrome120",
            timeout=30,
            proxies={"http": PROXY, "https": PROXY} if PROXY else None
        )
        if resp.status_code != 200:
            return None
        m = re.search(r'href="([^"]*\.pdf)"', resp.text)
        if not m:
            return None
        pdf_url = m.group(1)
        if pdf_url.startswith('/'):
            pdf_url = f"https://www.ncbi.nlm.nih.gov{pdf_url}"
        resp2 = curl_requests.get(
            pdf_url,
            headers=headers,
            impersonate="chrome120",
            timeout=60,
            proxies={"http": PROXY, "https": PROXY} if PROXY else None
        )
        if resp2.status_code == 200:
            return resp2.content
    except Exception:
        pass
    return None


def fetch_openalex_oa(doi: str) -> Optional[bytes]:
    """OpenAlex OA 下载"""
    try:
        resp = requests.get(
            f"https://api.openalex.org/works/https://doi.org/{doi}",
            headers=OPENALEX_HEADERS,
            timeout=15
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        urls = []
        best = data.get("best_oa_location")
        if best and best.get("pdf_url"):
            urls.append(best["pdf_url"])
        for loc in data.get("open_access_locations", []):
            if loc.get("pdf_url"):
                urls.append(loc["pdf_url"])
        for url in urls:
            try:
                r = requests.get(url, timeout=60, stream=True)
                if r.status_code == 200 and r.content[:4] == b'%PDF':
                    return r.content
            except Exception:
                continue
    except Exception:
        pass
    return None


def fetch_unpaywall(doi: str) -> Optional[bytes]:
    """Unpaywall 下载"""
    try:
        r = requests.get(
            f"https://api.unpaywall.org/v2/{doi}?email=919868758@qq.com",
            timeout=15
        )
        if r.status_code != 200:
            return None
        data = r.json()
        urls = []
        best = data.get("best_oa_location", {})
        if best.get("url_for_pdf"):
            urls.append(best["url_for_pdf"])
        for loc in data.get("oa_locations", []):
            if loc.get("url_for_pdf"):
                urls.append(loc["url_for_pdf"])
        for url in urls:
            try:
                r = requests.get(url, timeout=60, stream=True)
                if r.status_code == 200 and r.content[:4] == b'%PDF':
                    return r.content
            except Exception:
                continue
    except Exception:
        pass
    return None


def fetch_direct(doi: str) -> Optional[bytes]:
    """直接从出版社下载（OA期刊）"""
    urls = []
    if "10.48550/" in doi:
        arxiv_id = doi.replace("10.48550/arXiv.", "")
        urls.append(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
    if "10.3390/" in doi:
        urls.append(f"https://www.mdpi.com/{doi}/pdf")
    if "10.3389/" in doi:
        urls.append(f"https://www.frontiersin.org/articles/{doi}/pdf")
    if "10.1371/" in doi:
        urls.append(f"https://journals.plos.org/plosone/article/file?id={doi}&type=printable")
    if "10.1038/" in doi:
        urls.append(f"https://www.nature.com/articles/{doi.split('/')[-1]}.pdf")
    if "10.1016/" in doi:
        urls.append(f"https://www.sciencedirect.com/science/article/pii/{doi.split('/')[-1]}/pdf")
    for url in urls:
        try:
            r = requests.get(url, timeout=60, stream=True)
            if r.status_code == 200 and r.content[:4] == b'%PDF':
                return r.content
        except Exception:
            continue
    return None


# ============================================================
# 付费下载
# ============================================================

def fetch_openalex_paid(doi: str) -> Optional[bytes]:
    """OpenAlex 付费下载"""
    if not OPENALEX_API_KEY:
        return None
    try:
        resp = requests.get(
            f"https://api.openalex.org/works/https://doi.org/{doi}",
            headers=OPENALEX_HEADERS,
            timeout=15
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        work_id = data.get("id")
        if not work_id:
            return None
        work_id_clean = work_id.split("/")[-1]
        pdf_url = f"https://content.openalex.org/works/{work_id_clean}.pdf"
        r = requests.get(
            pdf_url,
            params={"api_key": OPENALEX_API_KEY},
            timeout=60,
            stream=True,
            allow_redirects=True
        )
        if r.status_code == 200 and r.content[:4] == b'%PDF':
            return r.content
        elif r.status_code == 402:
            log("     [ERROR] Insufficient balance")
        elif r.status_code == 404:
            log("     [ERROR] Not in PDF hosting plan")
    except Exception as e:
        log(f"     [WARNING] Paid download error: {e}")
    return None


# ============================================================
# 单篇下载
# ============================================================

def download_one(row: Dict, existing_dois: Set, paid_count: List[int]):
    """下载单篇论文"""
    doi = row.get("doi", "").strip()
    title = row.get("title", "Untitled").strip()

    if not doi:
        update_stats("failed")
        return

    if doi in existing_dois:
        update_stats("skipped")
        return

    filename = f"{doi_to_filename(doi)}.pdf"
    save_path = SAVE_DIR / filename

    log(f"  [DOWNLOAD] {doi} | {title[:60]}...")

    content = None

    # 免费渠道
    for fetcher, name in [
        (fetch_scihub, "Sci-Hub"),
        (fetch_pmc, "PMC"),
        (fetch_openalex_oa, "OpenAlex OA"),
        (fetch_unpaywall, "Unpaywall"),
        (fetch_direct, "Direct"),
    ]:
        if content:
            break
        content = fetcher(doi)
        if content:
            log(f"     [OK] {name}")

    # 付费兜底
    if not content and ENABLE_PAID and stats["paid"] < MAX_PAID:
        log("     [INFO] Trying paid download...")
        content = fetch_openalex_paid(doi)
        if content:
            log(f"     [OK] Paid success (${(stats['paid']+1)*0.01:.2f})")
            update_stats("paid")

    if content and content[:4] == b'%PDF':
        with open(save_path, 'wb') as f:
            f.write(content)
        update_stats("success")
        existing_dois.add(doi)
    else:
        update_stats("failed")
        log(f"  [FAILED] {doi}")


# ============================================================
# CSV 读取
# ============================================================

def read_csv() -> List[Dict]:
    """读取 publications.csv"""
    rows = []
    if not CSV_FILE.exists():
        print(f"ERROR: CSV file not found: {CSV_FILE}")
        return []

    with open(CSV_FILE, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        doi_col = None
        title_col = None
        for col in (reader.fieldnames or []):
            if 'doi' in col.lower():
                doi_col = col
            if 'title' in col.lower():
                title_col = col
        if not doi_col:
            print(f"ERROR: DOI column not found in CSV: {reader.fieldnames}")
            return []

        seen_dois = set()
        for row in reader:
            doi = row.get(doi_col, '').strip()
            doi = doi.replace('https://doi.org/', '').replace('http://doi.org/', '')
            if doi and doi not in seen_dois:
                seen_dois.add(doi)
                rows.append({
                    'doi': doi,
                    'title': row.get(title_col, 'Untitled').strip() if title_col else 'Untitled'
                })
    return rows


# ============================================================
# 主流程
# ============================================================

def main():
    """主入口"""
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PDF Downloader (Hybrid Strategy)")
    print(f"   Config: {ENV_PATH}")
    print(f"   CSV: {CSV_FILE}")
    print(f"   Output: {SAVE_DIR}")
    print("   Free: Sci-Hub + PMC + OpenAlex OA + Unpaywall + Direct")
    if ENABLE_PAID:
        print(f"   Paid: OpenAlex Content API (${MAX_PAID * 0.01:.2f} budget)")
    print(f"   Proxy: 127.0.0.1:{PROXY_PORT}" if PROXY_PORT else "   Proxy: Disabled")
    print(f"   Concurrency: {MAX_WORKERS}")
    print("=" * 60)

    papers = read_csv()
    if not papers:
        print("ERROR: No papers loaded from CSV")
        return

    print(f"   CSV total: {len(papers)} papers (deduplicated)")

    existing_dois = scan_existing()
    print(f"   Existing PDFs: {len(existing_dois)}")

    pending = [p for p in papers if p["doi"] not in existing_dois]
    print(f"   Skipped: {len(papers) - len(pending)} (already downloaded)")
    print(f"   Pending: {len(pending)}")

    if TEST_MODE:
        pending = pending[:1]
        print("   [TEST MODE] 1 paper")
    if LIMIT > 0:
        pending = pending[:LIMIT]

    if not pending:
        print("All papers downloaded!")
        return

    total = len(pending)
    paid_count = [0]

    for i in range(0, total, BATCH_SIZE):
        batch = pending[i:i+BATCH_SIZE]
        print(f"\n[Batch {i//BATCH_SIZE + 1}]")

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(download_one, p, existing_dois, paid_count): p
                for p in batch
            }
            for f in as_completed(futures):
                try:
                    f.result()
                except Exception as e:
                    log(f"  [EXCEPTION] {e}")

        print(f"  Progress: {min(i+BATCH_SIZE, total)}/{total} | "
              f"OK: {stats['success']} FAILED: {stats['failed']} PAID: {stats['paid']}")
        time.sleep(2)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"   Free success: {stats['success'] - stats['paid']}")
    print(f"   Paid success: {stats['paid']}")
    print(f"   Failed: {stats['failed']}")
    print(f"   Skipped: {stats['skipped']}")
    if stats['paid'] > 0:
        print(f"   Total cost: ${stats['paid'] * 0.01:.2f}")
    total_papers = len(papers)
    downloaded = len(existing_dois)
    print(f"   Progress: {downloaded}/{total_papers} ({downloaded/total_papers*100:.1f}%)")


if __name__ == "__main__":
    main()