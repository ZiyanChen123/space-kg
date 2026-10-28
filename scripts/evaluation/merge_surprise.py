"""合并惊奇度采样结果：已有 6 个方法的 summary + 新方法 HyperGraphRAG 的 surprise。

用法（集群）：
    python scripts/merge_surprise.py \
        --base output/table6/table6_comparison.json \
        --extra output/table6_hgrag/hypergraphrag_raw_surprise.json \
        --out output/table6/table6_comparison_surprise_all.json

产出的文件给 `scripts/evaluate_comparison.py --reuse-surprise-from` 用，
这样重算表 6 时只有 HyperGraphRAG 需要新的惊奇度采样。
"""
import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="已有 summary 的 JSON（table6_comparison.json）")
    ap.add_argument("--extra", required=True, help="新方法的 surprise JSON")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    extra = json.loads(Path(args.extra).read_text(encoding="utf-8"))
    summary = base.get("summary") or {}
    for method, entry in (extra.get("summary") or {}).items():
        summary.setdefault(method, {}).update(entry)
    out = {"summary": summary}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"merged -> {args.out}（方法：{', '.join(summary)}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
