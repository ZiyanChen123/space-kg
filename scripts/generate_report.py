"""
生成完整报告，整合所有统计脚本
"""

import json
import sys
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
# scripts/ 内部是平级 import：直接执行时脚本目录已在 sys.path[0]，
# 被 `import scripts.generate_report` 引入时这里补上（此前本文件无法被 import）。
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.analysis.kg_stats import load_kg  # noqa: E402
from stats_kg import stats_kg  # noqa: E402
from stats_quality import stats_quality  # noqa: E402
from stats_conflict import stats_conflict, load_llm_conflict_stats  # noqa: E402
from stats_dedup import stats_dedup  # noqa: E402
from stats_pipeline import stats_pipeline  # noqa: E402


def _pct(value) -> str:
    """百分比格式化；缺值/非数值显示 N/A 而不是崩掉。"""
    return f"{value:.2%}" if isinstance(value, (int, float)) else "N/A"


def generate_full_report(kg_path: Path, log_path: Path = None) -> Dict:
    kg = load_kg(kg_path)

    if log_path is None:
        log_path = ROOT_DIR / "logs" / "pipeline.log"

    conflict_scan = stats_conflict(kg)
    llm_conflict = load_llm_conflict_stats(kg_path)

    report = {
        "timestamp": datetime.now().isoformat(),
        "kg_path": str(kg_path),
        "kg_metadata": kg.get("metadata", {}),
        "pipeline": stats_pipeline(kg, kg_path),
        "kg_stats": stats_kg(kg),
        "quality": stats_quality(kg),
        "conflict_scan": conflict_scan,
        "llm_conflict": llm_conflict,
        "dedup": stats_dedup(kg, log_path, kg_path),
    }

    return report


def print_full_report(report: Dict):
    print("\n" + "=" * 60)
    print("KNOWLEDGE GRAPH ENRICHMENT REPORT")
    print(f"Generated: {report['timestamp']}")
    print("=" * 60)

    p = report["pipeline"]
    kg = report["kg_stats"]
    dedup = report.get("dedup", {})
    conflict_scan = report.get("conflict_scan", {})
    llm_conflict = report.get("llm_conflict", {})
    meta = report.get("kg_metadata", {})

    print("\n[Pipeline]")
    print(f"  File: {Path(p['source_file']).name}")
    print(f"  Agents: {' -> '.join(p['agent_sequence'])}")
    print(f"  Time: {p['processing_time']:.1f}s ({p['processing_time']/60:.1f}min)")
    print(f"  Total tokens: {p['total_tokens']:,}")

    cs = p.get("conflict_stats", {})
    if cs:
        print("\n[Conflict Interception R_CR]")
        if cs.get("binary_candidates", 0) > 0:
            print(f"  Binary:   {cs.get('binary_discarded', 0)}/{cs.get('binary_candidates', 0)} discarded ({cs.get('binary_interception_rate', 0):.2%})")
        if cs.get("hyperedge_candidates", 0) > 0:
            print(f"  Hyperedge:{cs.get('hyperedge_discarded', 0)}/{cs.get('hyperedge_candidates', 0)} discarded ({cs.get('hyperedge_interception_rate', 0):.2%})")

    print("\n[Output]")
    print(f"  Entities: {kg['total_entities']:,}")

    norm_status = kg.get('normalization_status', {})
    if norm_status:
        mapped = norm_status.get('mapped', 0)
        unmapped = norm_status.get('unmapped', 0)
        print(f"    Mapped entities: {mapped} (unmapped: {unmapped})")

    print(f"  Binary relations: {kg['total_binary_relations']:,}")
    print(f"  Hyperedges: {kg['total_hyperedges']:,}")

    hec = kg.get('hyperedge_entity_counts', {})
    if hec:
        print(f"    Avg entities per hyperedge: {hec.get('avg', 0):.1f}")

    comp = kg['quality_comparison']
    print("\n[Quality Scores]")
    print(f"  {'Metric':<12} {'Entity':<10} {'Binary':<10} {'Hyperedge':<10}")
    print(f"  {'-'*42}")
    for key in ["confidence", "clarity", "relevance"]:
        print(f"  {key:<12} {comp['entity'][key]:<10.3f} {comp['binary'][key]:<10.3f} {comp['hyperedge'][key]:<10.3f}")

    if conflict_scan and conflict_scan.get("candidate_groups", 0) > 0:
        # stats_conflict() 从不返回 overall_conflict_rate，原先读它永远得到 0%。
        # 这里用返回结果里的成员数与 KG 规模换算：候选成员数 / (二元关系 + 超边)。
        scan_kg = conflict_scan.get("kg_stats") or {}
        total_units = scan_kg.get("total_binary", 0) + scan_kg.get("total_hyperedges", 0)
        overall_rate = conflict_scan.get("total_members", 0) / max(1, total_units)
        print("\n[Potential Conflicts/Duplicates (scan only)]")
        print(f"  Candidate groups: {conflict_scan['candidate_groups']}")
        print(f"  Overall rate (candidate members / total relations): {overall_rate:.2%}")
        by_type = conflict_scan.get("by_type", {})
        if by_type:
            for typ, count in by_type.items():
                print(f"    {typ}: {count} groups")

    if llm_conflict:
        # 对齐 stats_conflict.generate_table4 的真实返回 key（旧代码读的
        # reasonable_rate / duplicate_rate / conflict_rate / mixed_rate 从未被写过）。
        runtime = llm_conflict.get("runtime_conflict_interception") or {}
        dup = llm_conflict.get("residual_duplicate_rate") or {}
        conf = llm_conflict.get("residual_conflict_rate") or {}
        print("\n[LLM Post-hoc Verification (from stats_conflict.py --llm)]")
        print(f"  Runtime RCR:            binary={_pct(runtime.get('binary_rcr'))}, "
              f"hyperedge={_pct(runtime.get('hyperedge_rcr'))}")
        print(f"  Residual duplicate rate: binary={_pct(dup.get('binary'))}, "
              f"hyperedge={_pct(dup.get('hyperedge'))}")
        print(f"  Residual conflict rate:  binary={_pct(conf.get('binary'))}, "
              f"hyperedge={_pct(conf.get('hyperedge'))}")

    per_paper = dedup.get("per_paper", {})
    global_stats = dedup.get("global", {})

    if per_paper.get("files", 0) > 0 or global_stats.get("dedup_map_size", 0) > 0:
        print("\n[Deduplication]")
        if per_paper.get("files", 0) > 0:
            print(f"  [单篇内部去重 (Per-Paper, from {per_paper.get('files')} files)]")
            print(f"    Entity merges:    {per_paper.get('entity_merged', 0)}")
            print(f"    Binary merges:    {per_paper.get('binary_merged', 0)}")
            print(f"    Hyperedge merges: {per_paper.get('hyperedge_merged', 0)}")
            print(f"    Total:            {per_paper.get('total', 0)}")
        if global_stats.get("dedup_map_size", 0) > 0:
            print("  [全局最终去重 (Global Final)]")
            print(f"    Entity merges:    {global_stats.get('entity_merged', 0)}")
            print(f"    Binary merges:    {global_stats.get('binary_merged', 0)}")
            print(f"    Hyperedge merges: {global_stats.get('hyperedge_merged', 0)}")
            print(f"    Total:            {global_stats.get('total', 0)}")
            print(f"    Merge groups:     {global_stats.get('merge_groups_count', 0)}")
            mgs = global_stats.get('merge_group_sizes', {})
            if mgs.get('avg', 0) > 0:
                print(f"    Avg group size:   {mgs.get('avg', 0):.2f}")
                print(f"    Max group size:   {mgs.get('max', 0)}")
        elif "merge_groups_count" in dedup:
            print("\n[Deduplication (legacy)]")
            print(f"  Merge groups: {dedup.get('merge_groups_count', 0)}")
            print(f"  Dedup map entries: {dedup.get('dedup_map_size', 0)}")

    local_resolved = meta.get("local_binary_conflicts_resolved", 0)
    local_merged = meta.get("local_binary_duplicates_merged", 0)
    if local_resolved > 0 or local_merged > 0:
        print("\n[Local Pre-Resolution (proactive fixes)]")
        print(f"  Binary conflicts resolved before global check: {local_resolved}")
        print(f"  Duplicates/同义词 merged: {local_merged}")

    print("\n" + "=" * 60)


def _run_one(kg_file: Path, log_path: Path, output_dir: Path) -> bool:
    """处理单个 KG，写入报告。返回是否成功。"""
    try:
        report = generate_full_report(kg_file, log_path)
        report_path = output_dir / f"report_{kg_file.stem}.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Report saved: {report_path}")
        return True
    except Exception as e:
        print(f"FAILED {kg_file.name}: {type(e).__name__}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Generate KG enrichment report")
    parser.add_argument("--kg", default="data/final/kg_global.json",
                        help="Path to KG JSON file (single-file mode)")
    parser.add_argument("--output", default="data/reports/full_report.json",
                        help="Output JSON path (single-file) or directory (batch)")
    parser.add_argument("--log", default="logs/pipeline.log",
                        help="Path to pipeline log")
    parser.add_argument("--batch", action="store_true",
                        help="Batch mode: iterate over all KGs in --dir")
    parser.add_argument("--dir", default="data/final/",
                        help="Directory containing KG JSON files (batch mode)")
    parser.add_argument("--pattern", default="kg_global_*.json",
                        help="Glob pattern for batch mode")
    args = parser.parse_args()

    log_path = ROOT_DIR / args.log

    if args.batch:
        dir_path = ROOT_DIR / args.dir
        if not dir_path.exists():
            print(f"Directory not found: {dir_path}")
            return 1

        files = sorted(dir_path.glob(args.pattern))
        if not files:
            print(f"No files matching {args.pattern} in {dir_path}")
            return 1

        output_dir = ROOT_DIR / args.output
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Batch mode: {len(files)} files -> {output_dir}")
        ok = 0
        for i, kg_file in enumerate(files, 1):
            print(f"\n[{i}/{len(files)}] {kg_file.name}")
            if _run_one(kg_file, log_path, output_dir):
                ok += 1
        print(f"\nDone: {ok}/{len(files)} succeeded")
        return 0 if ok == len(files) else 1

    # single-file mode
    kg_path = ROOT_DIR / args.kg
    if not kg_path.exists():
        print(f"KG file not found: {kg_path}")
        return 1

    report = generate_full_report(kg_path, log_path)
    print_full_report(report)

    report_path = ROOT_DIR / args.output
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())