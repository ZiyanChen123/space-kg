"""Generate hypotheses from numbered PPR units."""
from __future__ import annotations

from ..common import slug

import json
import re
from pathlib import Path

from .. import prompts
from ..llm import LLM

def _number(value: object) -> int | None:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n

def run_generate(direction: str, background: str, entities: list[str], subgraph: dict, *,
             n_hypotheses: int = 3, llm: LLM | None = None, max_tokens: int = 4000) -> dict:
    llm = llm or LLM()
    material = subgraph["material"]
    n_units = subgraph["n_units_kept"]
    entities_text = "\n".join(f"- {e}" for e in entities) if entities else "(none)"
    raw = llm.chat_json(
        prompts.HYPOTHESIS_SYSTEM,
        prompts.hypothesis_user(direction, background, entities_text, material,
                                n_hypotheses, n_units),
        max_tokens=max_tokens,
    )

    units = subgraph["units"]
    hyps = []
    for rec in raw.get("hypotheses") or []:
        used: list[int] = []
        for value in rec.get("units_used") or []:
            n = _number(value)
            if n is not None and 1 <= n <= len(units) and n not in used:
                used.append(n)
        hyps.append({
            "statement": str(rec.get("statement") or "").strip(),
            "mechanism": str(rec.get("mechanism") or "").strip(),
            "prediction": str(rec.get("prediction") or "").strip(),
            "units_used": used,
            "unit_ids": [units[n - 1]["unit_id"] for n in used],
            "n_units": len(used),
        })
    return {
        "direction": direction,
        "background": background,
        "seed": llm.seed,
        "entities": entities,
        "n_hypotheses": len(hyps),
        "hypotheses": hyps,
        "subgraph": {
            "seeds": subgraph["seeds"],
            "alpha": subgraph["alpha"],
            "n_units_total": subgraph["n_units_total"],
            "n_units_kept": n_units,
            "total_unit_mass": subgraph["total_unit_mass"],
            "units": units,
        },
    }

def save(record: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = slug(record["direction"])
    json_path = out_dir / f"{stem}.hypotheses.json"
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")

    sub = record["subgraph"]
    lines = [
        f"# {record['direction']}",
        "",
        f"- 子图：{sub['n_units_total']} 个正分单元 → 保留 {sub['n_units_kept']} 个"
        f"（PPR α={sub['alpha']}，种子 {len(sub['seeds'])} 个）",
        f"- 假说：{record['n_hypotheses']} 条",
        "",
        "## 背景",
        "",
        record["background"],
        "",
        "## 种子实体",
        "",
        "、".join(record.get("entities") or []),
        "",
        "## 假说",
        "",
    ]
    for i, h in enumerate(record["hypotheses"], 1):
        lines += [
            f"### {i}. {h['statement']}",
            "",
            f"机制：{h['mechanism']}",
            "",
            f"可反驳的预测：{h['prediction']}",
            "",
            f"依据单元：{'、'.join(f'#{n}' for n in h['units_used'])}",
            "",
        ]
    md_path = out_dir / f"{stem}.hypotheses.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path