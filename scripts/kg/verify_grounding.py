"""来源忠实度核验 CLI。实现见 ``agent.validation.grounding_verifier``。

    python scripts/kg/verify_grounding.py --kg data/final/kg_global_Q8.json --sample 12 \\
        --base-url http://gpu01:11434/v1 --model qwen3.5:9b --review 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.llm_factory import LLMEndpoint, add_llm_cli_args  # noqa: E402
from agent.validation.grounding_verifier import (  # noqa: E402
    GroundingConfig,
    run_grounding,
    summarize,
)
from src.kgstore import existing_kg_path, load_kg  # noqa: E402

ENV_FILE = ROOT / "config" / ".env"


def _dotenv() -> dict:
    out: dict = {}
    if not ENV_FILE.exists():
        return out
    for line in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _endpoint(args) -> LLMEndpoint:
    env = _dotenv()
    base = (
        args.base_url
        or env.get("SILICONFLOW_BASE_URL")
        or env.get("LLM_BASE_URL")
        or "http://gpu01:11434/v1"
    )
    key = args.api_key or env.get("SILICONFLOW_API_KEY") or env.get("LLM_API_KEY")
    model = args.model or env.get("SILICONFLOW_MODEL") or env.get("LLM_MODEL") or "qwen3.5:9b"
    return LLMEndpoint(base_url=base, api_key=key, model=model)


async def main_async(args) -> int:
    kg_path = Path(args.kg)
    if not kg_path.is_absolute():
        kg_path = ROOT / kg_path
    found = existing_kg_path(kg_path)
    if found is None:
        print(f"[ERR] KG 不存在: {kg_path}")
        return 2
    kg_path = found
    kg_data = load_kg(kg_path)
    cfg = GroundingConfig(
        sample=args.sample, seed=args.seed, types=tuple(args.types), concurrency=args.concurrency
    )
    endpoint = _endpoint(args)
    print(f"核验 {kg_path.name}  模型 {endpoint.model}  抽样 {cfg.sample}/类")

    out = Path(args.output) if args.output else None
    if out and out.exists() and not args.append:
        # 增量落盘是**追加**语义：直接往同一个路径重跑，新记录会接到旧记录后面、而摘要仍是旧的，
        # 文件就成了新旧混装（本会话已经栽过一次）。这里直接拒绝，逼调用方换路径或显式续跑。
        print(f"[ERR] 输出文件已存在：{out}")
        print("      本脚本的落盘是追加语义，直接重跑会与旧记录混装（摘要不更新）。")
        print("      请换一个输出路径（推荐带批次后缀，如 grounding_Q8_20261013.json），")
        print("      或确认在续跑后再加 --append。")
        return 1
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)

    def save(row: dict) -> None:
        """每条判完即落盘：整批被中断时不丢已完成的部分。"""
        if not out:
            return
        try:
            prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"records": []}
        except Exception:
            prev = {"records": []}
        prev.setdefault("records", []).append(row)
        prev["model"] = endpoint.model
        prev["partial"] = True
        out.write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")

    res = await run_grounding(
        kg_data, endpoint, cfg, chunk_suffix=args.chunk_suffix or None, on_record=save
    )
    s = summarize(res["records"])
    print("判定分布:", json.dumps(s["by_verdict"], ensure_ascii=False))
    print("按类型:", json.dumps(s["by_kind"], ensure_ascii=False))
    print("错误类型:", json.dumps(s["by_error_type"], ensure_ascii=False))
    print("四列计数:", json.dumps(s["counts"], ensure_ascii=False))
    print(
        f"支撑片段机械校验: {s['span_verified']['ok']}/{s['span_verified']['total']}"
        f"  无分块: {s['no_chunk']}"
    )

    if args.review:
        for r in res["records"][: args.review]:
            print(
                f"\n[{r['kind']}] {r['verdict']} | 错误类型={r['error_type'] or '-'} "
                f"| 片段校验={r['span_verified']}"
            )
            print(f"   单元: {r['unit'][:120]}")
            print(f"   理由: {r['reason'][:150]}")
            print(f"   片段: {r['span'][:110]}")
            print(f"   来源: {r['chunk_source']} #{r['chunk_index']} | 该条来源数 {r['n_sources']}")

    if out:
        payload = {
            **{k: v for k, v in res.items() if k != "records"},
            "summary": s,
            "records": res["records"],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"已写 {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="来源忠实度核验（贴分块、无工具）")
    ap.add_argument("--kg", required=True)
    ap.add_argument("--sample", type=int, default=12, help="每类抽样条数（0=全量）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--types", nargs="+", choices=["binary", "hyperedge"], default=["binary", "hyperedge"]
    )
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--review", type=int, default=0)
    ap.add_argument(
        "--append",
        action="store_true",
        help="允许写入已存在的输出文件（**续跑**用；默认拒绝，避免新旧记录混装）",
    )
    ap.add_argument(
        "--chunk-suffix",
        dest="chunk_suffix",
        default="",
        help="原文分块缓存的后缀（如 abl_Q8_agent）。**强烈建议显式给**：不同配置的分块边界"
        "不同（标注会插入标记字符），留空时 ChunkStore 只能猜，猜错会让整批条目"
        "对着错的原文块判定，结论全废",
    )
    ap.add_argument("--output", default="output/grounding_verify.json")
    add_llm_cli_args(ap)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
