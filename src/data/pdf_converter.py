"""
pdf_converter.py - 批量将PDF转换为Markdown
使用 MinerU API
"""

import os
import sys
import time
import re
import zipfile
import io
import shutil
from pathlib import Path
from typing import List, Dict, Tuple

import requests
from dotenv import load_dotenv

# ============================================================
# 加载配置
# ============================================================

ROOT_DIR = Path(__file__).parent.parent.parent
ENV_PATH = ROOT_DIR / "config" / ".env"

print(f"脚本路径: {__file__}")
print(f"ROOT_DIR: {ROOT_DIR}")
print(f"ENV_PATH: {ENV_PATH}")
print(f"ENV_PATH exists: {ENV_PATH.exists()}")

if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
    print(f"✅ Loaded .env from: {ENV_PATH}")
else:
    print(f"❌ .env not found at: {ENV_PATH}")
    # 尝试备用路径
    alt_path = Path("D:/space_kg/config/.env")
    if alt_path.exists():
        print(f"✅ Using alt path: {alt_path}")
        load_dotenv(alt_path)

# 直接读取 .env 文件内容，确认 Token 是否存在
try:
    with open(ENV_PATH, 'r', encoding='utf-8') as f:
        content = f.read()
        print(f".env 文件内容长度: {len(content)}")
        # 检查是否包含 MINERU_API_TOKEN
        if 'MINERU_API_TOKEN' in content:
            print("✅ .env 文件中包含 MINERU_API_TOKEN")
        else:
            print("❌ .env 文件中不包含 MINERU_API_TOKEN")
except Exception as e:
    print(f"❌ 无法读取 .env: {e}")

MINERU_API_TOKEN = os.environ.get("MINERU_API_TOKEN", "")

print(f"MINERU_API_TOKEN 长度: {len(MINERU_API_TOKEN)}")
if MINERU_API_TOKEN:
    print(f"MINERU_API_TOKEN 前缀: {MINERU_API_TOKEN[:15]}...")
    print(f"MINERU_API_TOKEN 后缀: ...{MINERU_API_TOKEN[-10:]}")
else:
    print("❌ MINERU_API_TOKEN 为空!")

if not MINERU_API_TOKEN:
    print("\n❌ ERROR: MINERU_API_TOKEN not set")
    print("请检查 D:\\space_kg\\config\\.env 文件内容")
    print("格式应该是: MINERU_API_TOKEN=eyJ0eXBl...")
    sys.exit(1)

# ============================================================
# 硬编码配置
# ============================================================

# 路径
PDF_DIR = Path(r"D:\space_kg\data\raw\pdf")
OUTPUT_DIR = Path(r"D:\space_kg\data\raw\md")
BACKUP_DIR = OUTPUT_DIR / ".backup"

# 参数
BATCH_SIZE = 10
MAX_WORKERS = 3
REQUEST_TIMEOUT = 600
POLL_INTERVAL = 5


def get_headers():
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {MINERU_API_TOKEN}"
    }


# ============================================================
# 多语言参考文献清洗
# ============================================================

REFERENCE_SECTION_PATTERNS = [
    r'^#+\s*(?:references|bibliography|works\s+cited|literature\s+cited)\s*$',
    r'^#+\s*(?:references|bibliography|works\s+cited|literature\s+cited)[\s:]+.*$',
    r'^#+\s*(?:参考文献|参考资料|引用文献|文献|书目)\s*$',
    r'^#+\s*(?:参考文献|参考资料|引用文献|文献|书目)[\s:：]+.*$',
    r'^#+\s*(?:ЛИТЕРАТУРА|СПИСОК\s+ЛИТЕРАТУРЫ|БИБЛИОГРАФИЯ|ИСПОЛЬЗОВАННАЯ\s+ЛИТЕРАТУРА)\s*$',
    r'^#+\s*(?:ЛИТЕРАТУРА|СПИСОК\s+ЛИТЕРАТУРЫ|БИБЛИОГРАФИЯ)[\s:]+.*$',
]

SKIP_SECTIONS = [
    r'^#+\s*(?:acknowledg?ments?|acknowledgement)\s*$',
    r'^#+\s*(?:competing\s+interests?|conflict\s+of\s+interest|declaration)\s*$',
    r'^#+\s*(?:supplementary\s+materials?|appendix|appendices)\s*$',
    r'^#+\s*(?:funding|funding\s+information)\s*$',
    r'^#+\s*(?:author\s+contributions?|contributions?)\s*$',
    r'^#+\s*(?:data\s+availability|data\s+and\s+code\s+availability)\s*$',
    r'^#+\s*(?:additional\s+information|reporting\s+summary)\s*$',
    r'^#+\s*(?:code\s+availability)\s*$',
    r'^#+\s*(?:peer\s+review)\s*$',
    r'^#+\s*(?:reprints\s+and\s+permissions)\s*$',
    r'^#+\s*(?:publisher\.s?\s*note)\s*$',
    r'^#+\s*(?:open\s+access)\s*$',
    r'^#+\s*(?:致谢|鸣谢|感谢)\s*$',
    r'^#+\s*(?:声明|利益冲突|版权声明)\s*$',
    r'^#+\s*(?:补充材料|附录|附件)\s*$',
    r'^#+\s*(?:基金|资助|项目资助)\s*$',
    r'^#+\s*(?:作者贡献)\s*$',
    r'^#+\s*(?:数据可用性|代码可用性)\s*$',
    r'^#+\s*(?:БЛАГОДАРНОСТИ|ПРИЗНАНИЯ|АКНОУЛЕДЖМЕНТЫ?)\s*$',
    r'^#+\s*(?:КОНФЛИКТ\s+ИНТЕРЕСОВ|КОНФЛИКТ\s+ИНТЕРЕС|ЗАЯВЛЕНИЕ)\s*$',
    r'^#+\s*(?:ДОПОЛНИТЕЛЬНЫЕ\s+МАТЕРИАЛЫ|ПРИЛОЖЕНИЕ|ПРИЛОЖЕНИЯ)\s*$',
    r'^#+\s*(?:ФИНАНСИРОВАНИЕ|ГРАНТ|ПРОЕКТНАЯ\s+ПОДДЕРЖКА)\s*$',
    r'^#+\s*(?:ВКЛАД\s+АВТОРОВ|АВТОРСКИЙ\s+ВКЛАД)\s*$',
    r'^#+\s*(?:ДОСТУПНОСТЬ\s+ДАННЫХ|ДОСТУПНОСТЬ\s+ДАННЫХ\s+И\s+КОДА)\s*$',
    r'^#+\s*(?:ДОПОЛНИТЕЛЬНАЯ\s+ИНФОРМАЦИЯ|ОТЧЁТНАЯ\s+СВОДКА)\s*$',
]

REF_ENTRY_PATTERNS = [
    r'^\s*\[\d+\]',
    r'^\s*\(\d+\)',
    r'^\s*\d+\.\s+[A-Z]',
    r'^\s*[A-Z][a-z]+,\s+[A-Z]\.',
    r'^\s*[A-Z][a-z]+\s+et\s+al\.',
    r'^\s*[А-Я][а-я]+\s+[А-Я]\.',
    r'^\s*[А-Я][а-я]+\s+[А-Я]\.\s+[А-Я]\.',
    r'^\s*[А-Я][а-я]+\s+и\s+др\.',
    r'^\s*[А-Я][а-я]+\s+et\s+al\.',
    r'^\s*(?:doi|DOI):\s*\d+\.\d+',
    r'^\s*https?://doi\.org/',
    r'^\s*\[[一二三四五六七八九十\d]+\]',
    r'^\s*（[一二三四五六七八九十\d]+）',
]


def get_heading_level(line: str) -> int:
    match = re.match(r'^(#+)\s', line)
    return len(match.group(1)) if match else 7


def find_section_end(lines: List[str], start_idx: int) -> int:
    current_level = get_heading_level(lines[start_idx])
    for i in range(start_idx + 1, len(lines)):
        line = lines[i].strip()
        if line.startswith('#'):
            if get_heading_level(line) <= current_level:
                return i
    return len(lines)


def match_any(line: str, patterns: List[str]) -> bool:
    for p in patterns:
        if re.search(p, line.strip(), re.IGNORECASE):
            return True
    return False


def is_ref_entry(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) < 10:
        return False
    return match_any(stripped, REF_ENTRY_PATTERNS)


def remove_tail_references(lines: List[str], tail_ratio: float = 0.15) -> List[str]:
    if len(lines) < 5:
        return lines
    tail_size = max(5, int(len(lines) * tail_ratio))
    tail = lines[-tail_size:]
    ref_count = sum(1 for line in tail if is_ref_entry(line))
    if ref_count >= len(tail) * 0.5:
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].strip() and not is_ref_entry(lines[i]):
                return lines[:i + 1]
    return lines


def remove_images_and_tables(lines: List[str]) -> List[str]:
    result = []
    in_table = False
    in_image_block = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('![') and '](' in stripped:
            continue
        if re.match(r'^!\[\]\(images/.+\)$', stripped):
            continue
        if stripped == '<details>':
            in_image_block = True
            continue
        if in_image_block:
            if stripped == '</details>':
                in_image_block = False
            continue
        if stripped.startswith('|') and stripped.endswith('|'):
            if re.match(r'^\|[\s\-:|]+\|$', stripped):
                in_table = True
                continue
            if in_table or re.match(r'^\|[\s\-:|]+\|$', stripped):
                continue
        else:
            in_table = False
        result.append(line)
    return result


def clean_references(md_content: str) -> Tuple[str, Dict]:
    lines = md_content.split('\n')
    stats = {
        "reference_found": False,
        "removed_sections": [],
        "original_chars": len(md_content),
    }

    ref_start = None
    for i, line in enumerate(lines):
        if match_any(line, REFERENCE_SECTION_PATTERNS):
            ref_start = i
            break
    if ref_start is not None:
        ref_end = find_section_end(lines, ref_start)
        stats["reference_found"] = True
        stats["removed_sections"].append(f"References (lines {ref_start+1}-{ref_end})")
        lines = lines[:ref_start] + lines[ref_end:]

    skip_patterns = [re.compile(p, re.IGNORECASE) for p in SKIP_SECTIONS]
    cleaned_lines = []
    skip_mode = False
    skip_start = 0
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        if not skip_mode:
            should_skip = False
            for pattern in skip_patterns:
                if pattern.search(line_stripped):
                    should_skip = True
                    break
            if should_skip:
                skip_mode = True
                skip_start = i
                continue
        if skip_mode:
            if line_stripped.startswith('#'):
                skip_mode = False
                stats["removed_sections"].append(
                    f"{lines[skip_start].strip()[:60]} (lines {skip_start+1}-{i})"
                )
                cleaned_lines.append(line)
            continue
        cleaned_lines.append(line)
    if skip_mode:
        stats["removed_sections"].append(
            f"{lines[skip_start].strip()[:60]} (lines {skip_start+1}-{len(lines)})"
        )
        lines = cleaned_lines
    else:
        lines = cleaned_lines

    lines = remove_images_and_tables(lines)
    lines = remove_tail_references(lines)

    result = '\n'.join(lines)
    result = re.sub(r'\n{3,}', '\n\n', result)
    result = result.strip()

    stats["cleaned_chars"] = len(result)
    stats["reduction"] = round(
        (1 - len(result) / max(stats["original_chars"], 1)) * 100, 1
    )
    return result, stats


# ============================================================
# MinerU API
# ============================================================

def upload_and_parse_batch(file_paths: List[Path]) -> Dict[str, str]:
    """上传一批PDF并获取Markdown"""
    
    # 1. 申请上传链接
    resp = requests.post(
        "https://mineru.net/api/v4/file-urls/batch",
        headers=get_headers(),
        json={
            "files": [{"name": p.name} for p in file_paths],
            "model_version": "vlm"
        },
        timeout=30
    )
    
    if resp.status_code != 200:
        raise Exception(f"申请上传链接失败: {resp.status_code} - {resp.text}")
    
    result = resp.json()
    if result.get("code") != 0:
        raise Exception(f"API错误: {result}")
    
    batch_id = result["data"]["batch_id"]
    file_urls = result["data"]["file_urls"]
    
    # 2. 上传文件
    for pf, url in zip(file_paths, file_urls):
        with open(pf, 'rb') as f:
            put_resp = requests.put(url, data=f, timeout=120)
            if put_resp.status_code not in (200, 201):
                print(f"  [WARNING] 上传失败: {pf.name}")
    
    # 3. 轮询结果
    print("  [WAIT] 等待解析...")
    start_time = time.time()
    md_contents = {}
    
    while time.time() - start_time < REQUEST_TIMEOUT:
        query_resp = requests.get(
            f"https://mineru.net/api/v4/extract-results/batch/{batch_id}",
            headers=get_headers(),
            timeout=30
        )
        
        if query_resp.status_code != 200:
            time.sleep(POLL_INTERVAL)
            continue
        
        items = query_resp.json().get("data", {}).get("extract_result", [])
        
        done_count = sum(1 for item in items if item.get("state") in ("done", "failed"))
        print(f"  [WAIT] 进度: {done_count}/{len(items)}", end="\r")
        
        for item in items:
            fname = item.get("file_name", "")
            state = item.get("state", "")
            
            if state == "done" and fname not in md_contents:
                zip_url = item.get("full_zip_url")
                if zip_url:
                    zip_resp = requests.get(zip_url, timeout=60)
                    if zip_resp.status_code == 200:
                        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
                            md_file = next((f for f in zf.namelist() if f.endswith('.md')), None)
                            if md_file:
                                md_contents[fname] = zf.read(md_file).decode('utf-8')
        
        if all(item.get("state") in ("done", "failed") for item in items):
            print()
            break
        
        time.sleep(POLL_INTERVAL)
    
    return md_contents


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 60)
    print("PDF to Markdown Converter")
    print(f"  PDF目录: {PDF_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print("  语言: English / Chinese / Russian")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    print(f"  找到 {len(pdf_files)} 个PDF")
    
    to_convert = []
    skipped = []
    for pf in pdf_files:
        md_file = OUTPUT_DIR / f"{pf.stem}.md"
        if md_file.exists() and md_file.stat().st_size > 100:
            skipped.append(pf.name)
        else:
            to_convert.append(pf)
    
    if skipped:
        print(f"  已跳过: {len(skipped)} 个文件")
    print(f"  待转换: {len(to_convert)} 个")
    
    if not to_convert:
        print("所有PDF已转换!")
        return
    
    total_success = 0
    total_failed = 0
    clean_stats_list = []
    
    for batch_idx in range(0, len(to_convert), BATCH_SIZE):
        batch = to_convert[batch_idx:batch_idx + BATCH_SIZE]
        batch_num = batch_idx // BATCH_SIZE + 1
        total_batches = (len(to_convert) - 1) // BATCH_SIZE + 1
        
        print(f"\n[Batch {batch_num}/{total_batches}] {len(batch)} 个文件...")
        
        try:
            results = upload_and_parse_batch(batch)
            
            for pf in batch:
                if pf.name in results:
                    md_file = OUTPUT_DIR / f"{pf.stem}.md"
                    
                    if md_file.exists():
                        shutil.copy2(md_file, BACKUP_DIR / md_file.name)
                    
                    cleaned_md, stats = clean_references(results[pf.name])
                    clean_stats_list.append(stats)
                    
                    with open(md_file, 'w', encoding='utf-8') as f:
                        f.write(cleaned_md)
                    
                    total_success += 1
                    ref_status = "[OK]" if stats["reference_found"] else "[WARNING]"
                    print(f"  ✅ {pf.name} (压缩 {stats['reduction']}%, {ref_status})")
                    
                    for s in stats["removed_sections"][:3]:
                        print(f"      移除: {s}")
                    if len(stats["removed_sections"]) > 3:
                        print(f"      ... 还有 {len(stats['removed_sections'])-3} 个")
                else:
                    total_failed += 1
                    print(f"  ❌ {pf.name}")
                    
        except Exception as e:
            print(f"  ❌ 批次失败: {e}")
            total_failed += len(batch)
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  成功: {total_success}/{len(to_convert)}")
    print(f"  失败: {total_failed}/{len(to_convert)}")
    if skipped:
        print(f"  跳过: {len(skipped)}")

    if clean_stats_list:
        avg_reduction = sum(s["reduction"] for s in clean_stats_list) / len(clean_stats_list)
        ref_found = sum(1 for s in clean_stats_list if s["reference_found"])
        removed = sum(len(s["removed_sections"]) for s in clean_stats_list)
        print("\n  清理统计:")
        print(f"    平均压缩: {avg_reduction:.1f}%")
        print(f"    检测到参考文献: {ref_found}/{len(clean_stats_list)}")
        print(f"    移除章节: {removed}")

    print(f"\n  输出目录: {OUTPUT_DIR}")
    if BACKUP_DIR.exists() and list(BACKUP_DIR.glob("*.md")):
        print(f"  备份目录: {BACKUP_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()