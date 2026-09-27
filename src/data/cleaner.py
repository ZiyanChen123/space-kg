"""
cleaner.py - 清理空的 md 文件及其对应的 PDF 文件
在实体提取之前运行，清理转换失败的论文
"""

import csv
import shutil
from pathlib import Path
from typing import List, Tuple

# ============================================================
# 路径配置（硬编码）
# ============================================================

ROOT_DIR = Path(__file__).parent.parent.parent

# 路径配置
PDF_DIR = ROOT_DIR / "data" / "raw" / "pdf"
MD_DIR = ROOT_DIR / "data" / "raw" / "md"
CSV_PATH = ROOT_DIR / "data" / "raw" / "publications.csv"


# ============================================================
# 查找空文件
# ============================================================

def find_empty_md_files(search_dir: Path, min_chars: int = 50) -> List[Tuple[str, Path]]:
    """
    找出所有空的 md 文件
    
    Args:
        search_dir: 搜索目录
        min_chars: 最小字符数阈值，低于此值视为空文件
    
    Returns:
        List of (doi, md_path)
    """
    empty_papers = []
    
    md_files = list(search_dir.glob("*.md"))
    
    if not md_files:
        print(f"[WARNING] No md files found in {search_dir}")
        return empty_papers
    
    print(f"  Found {len(md_files)} md files")
    
    for md_path in md_files:
        try:
            with open(md_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            # 如果内容为空或只有很少的字符，认为是空文件
            if not content or len(content) < min_chars:
                empty_papers.append((md_path.stem, md_path))
                print(f"    [EMPTY] {md_path.name} (size: {len(content)} chars)")
        except Exception as e:
            print(f"    [ERROR] Failed to read {md_path.name}: {e}")
    
    return empty_papers


# ============================================================
# 删除文件
# ============================================================

def delete_files(
    empty_papers: List[Tuple[str, Path]],
    pdf_dir: Path,
    dry_run: bool = True
) -> Tuple[int, int]:
    """
    删除空的 md 文件和对应的 pdf 文件
    
    Args:
        empty_papers: 空论文列表
        pdf_dir: PDF 文件目录
        dry_run: 如果为 True，只显示将要删除的文件，不实际删除
    
    Returns:
        (deleted_md, deleted_pdf)
    """
    deleted_md = 0
    deleted_pdf = 0
    
    for doi, md_path in empty_papers:
        # 删除 md 文件
        try:
            if not dry_run:
                md_path.unlink()
            deleted_md += 1
            print(f"  [DELETE] md: {md_path.name}")
        except Exception as e:
            print(f"  [ERROR] Failed to delete {md_path.name}: {e}")
        
        # 查找并删除对应的 pdf 文件（尝试两种格式）
        # 格式1: 10.1038_s41526-020-00114-8.pdf (下划线)
        pdf_path = pdf_dir / f"{doi}.pdf"
        if pdf_path.exists():
            try:
                if not dry_run:
                    pdf_path.unlink()
                deleted_pdf += 1
                print(f"  [DELETE] pdf: {pdf_path.name}")
            except Exception as e:
                print(f"  [ERROR] Failed to delete {pdf_path.name}: {e}")
        else:
            # 格式2: 10.1038/s41526-020-00114-8.pdf (斜杠)
            doi_slash = doi.replace('_', '/')
            pdf_path2 = pdf_dir / f"{doi_slash}.pdf"
            if pdf_path2.exists():
                try:
                    if not dry_run:
                        pdf_path2.unlink()
                    deleted_pdf += 1
                    print(f"  [DELETE] pdf: {pdf_path2.name}")
                except Exception as e:
                    print(f"  [ERROR] Failed to delete {pdf_path2.name}: {e}")
    
    return deleted_md, deleted_pdf


# ============================================================
# 清理 CSV
# ============================================================

def clean_publications_csv(
    csv_path: Path,
    empty_papers: List[Tuple[str, Path]],
    dry_run: bool = True
) -> Tuple[int, int]:
    """
    从 publications.csv 中删除空论文的记录
    
    Args:
        csv_path: CSV 文件路径
        empty_papers: 空论文列表
        dry_run: 如果为 True，只显示将要删除的记录
    
    Returns:
        (removed_count, remaining_count)
    """
    if not csv_path.exists():
        print(f"[WARNING] CSV file not found: {csv_path}")
        return 0, 0
    
    # 提取需要删除的 DOI 列表（两种格式）
    dois_to_remove = set()
    for doi, _ in empty_papers:
        dois_to_remove.add(doi)  # 下划线格式: 10_3390_life4030491
        dois_to_remove.add(doi.replace("_", "/"))  # 斜杠格式: 10.3390/life4030491
    
    print(f"\n  Will remove {len(dois_to_remove)} DOI entries from CSV")
    
    # 备份原 CSV
    if not dry_run:
        backup_path = csv_path.with_suffix(".csv.bak")
        shutil.copy2(csv_path, backup_path)
        print(f"  Backup created: {backup_path}")
    
    # 读取并过滤
    rows = []
    removed_count = 0
    total_count = 0
    
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        
        # 找到 DOI 列
        doi_col = None
        for col in (fieldnames or []):
            if 'doi' in col.lower():
                doi_col = col
                break
        
        if not doi_col:
            print("[ERROR] DOI column not found in CSV")
            return 0, 0
        
        for row in reader:
            total_count += 1
            doi_value = row.get(doi_col, '').strip()
            doi_value = doi_value.replace('https://doi.org/', '').replace('http://doi.org/', '')
            
            # 检查是否需要删除
            should_remove = doi_value in dois_to_remove
            
            if should_remove:
                removed_count += 1
                print(f"    [REMOVE] CSV record: {doi_value}")
            else:
                rows.append(row)
    
    # 写入新的 CSV
    if not dry_run and removed_count > 0:
        with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        
        print("\n  CSV cleanup stats:")
        print(f"    Total records: {total_count}")
        print(f"    Removed: {removed_count}")
        print(f"    Remaining: {len(rows)}")
    elif dry_run and removed_count > 0:
        print(f"\n  [DRY RUN] Would remove {removed_count} records from CSV")
    else:
        print("  No records to remove")
    
    return removed_count, len(rows)


# ============================================================
# 主流程
# ============================================================

def main():
    """主入口"""
    print("=" * 60)
    print("Empty MD File Cleaner")
    print("=" * 60)
    
    print(f"  MD directory: {MD_DIR}")
    print(f"  PDF directory: {PDF_DIR}")
    print(f"  CSV path: {CSV_PATH}")
    print()
    
    # 检查目录是否存在
    if not MD_DIR.exists():
        print(f"[ERROR] MD directory not found: {MD_DIR}")
        print("       Please run pdf_converter.py first")
        return
    
    # 1. 查找空的 md 文件
    print("[STEP 1] Finding empty md files...")
    empty_papers = find_empty_md_files(MD_DIR, min_chars=50)
    
    if not empty_papers:
        print("\n[OK] No empty md files found!")
        return
    
    print(f"\n  Found {len(empty_papers)} empty md files")
    
    # 2. 显示将要删除的文件
    print("\n" + "=" * 60)
    print("Files to be deleted:")
    for doi, md_path in empty_papers:
        print(f"  - {md_path.name}")
        # 尝试两种 PDF 格式
        pdf_path = PDF_DIR / f"{doi}.pdf"
        if pdf_path.exists():
            print(f"    (corresponding pdf: {pdf_path.name})")
        else:
            doi_slash = doi.replace('_', '/')
            pdf_path2 = PDF_DIR / f"{doi_slash}.pdf"
            if pdf_path2.exists():
                print(f"    (corresponding pdf: {pdf_path2.name})")
    print("=" * 60)
    
    # 3. 确认
    response = input("\nConfirm deletion? (enter 'y' to confirm, 'dry' for dry run): ")
    
    if response.lower() == 'dry':
        print("\n[DRY RUN] No files will be deleted")
        dry_run = True
    elif response.lower() != 'y':
        print("[CANCELLED] Operation cancelled")
        return
    else:
        dry_run = False
    
    # 4. 删除文件
    print("\n[STEP 2] Deleting files...")
    deleted_md, deleted_pdf = delete_files(empty_papers, PDF_DIR, dry_run=dry_run)
    
    if dry_run:
        print(f"\n  [DRY RUN] Would delete {deleted_md} md files and {deleted_pdf} pdf files")
    else:
        print(f"\n  Deleted: {deleted_md} md files, {deleted_pdf} pdf files")
    
    # 5. 清理 CSV
    print("\n[STEP 3] Cleaning publications.csv...")
    removed, remaining = clean_publications_csv(CSV_PATH, empty_papers, dry_run=dry_run)
    
    # 6. 汇总
    print("\n" + "=" * 60)
    if dry_run:
        print("DRY RUN COMPLETE - No changes made")
        print(f"  Would delete {deleted_md} md files")
        print(f"  Would delete {deleted_pdf} pdf files")
        print(f"  Would remove {removed} CSV records")
        print("\n  Run with 'y' to actually delete files")
    else:
        print("CLEANUP COMPLETE")
        print(f"  Deleted {deleted_md} md files")
        print(f"  Deleted {deleted_pdf} pdf files")
        print(f"  Removed {removed} CSV records")
        print(f"  Remaining CSV records: {remaining}")
    print("=" * 60)


if __name__ == "__main__":
    main()