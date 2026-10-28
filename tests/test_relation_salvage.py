"""关系抽取输出解析：模型跑飞时从截断的 JSON 里抢救 + 去重。

背景（实测）：本地 qwen3.5:9b 在 temp=0.0 下偶发**确定性重复循环** —— 同一条超边被
连续吐 8~16 遍，一路撞到 32k 上下文上限，JSON 尾巴被截断。走 with_structured_output
时 OpenAI SDK 直接抛 LengthFinishReasonError，原始文本拿不回来，整块关系作废、
还白等 2 次确定性复现的重试。这里锁死三条：
  1. 截断的输出仍能救回已完整闭合的元素；
  2. 重复项按内容去重后塌缩成一条；
  3. 多余字段/超长字符串不该让好记录被丢掉。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.core.relations import (  # noqa: E402
    BinaryRelationModel,
    HyperEdgeModel,
    iterate_complete_array_items,
    parse_relation_records,
)
from tests.checker import Checker  # noqa: E402

LOOPED = {
    "entities": [
        {"name": "aging", "type": "ENVIRONMENTAL_FACTOR"},
        {"name": "viral infections", "type": "ENVIRONMENTAL_FACTOR"},
        {"name": "chemotherapy", "type": "ENVIRONMENTAL_FACTOR"},
    ],
    "description": "contribute to thymus involution",
    "confidence": 0.95,
    "clarity": 1.0,
    "relevance": 0.9,
    "evidence_sentence": "Several factors contribute to thymus involution .",
}

OTHER = dict(
    LOOPED,
    description="thymic regeneration requires IL-22",
    evidence_sentence="IL-22 drives thymic regeneration .",
)


def main() -> int:
    c = Checker("关系抽取：截断抢救 + 内容去重")

    # --- 1. 正常完整输出 ---
    good = json.dumps({"hyperedges": [LOOPED, OTHER]})
    recs, status = parse_relation_records(good, "hyperedges", HyperEdgeModel, "hyper")
    c.check("完整 JSON 全部保留", len(recs) == 2, (len(recs), status))
    c.check("完整 JSON 状态为 ok", status == "ok", status)

    # --- 2. 跑飞：同一条重复 15 遍后被截断 ---
    body = '{"hyperedges": [' + ", ".join([json.dumps(LOOPED)] * 15) + ', {"entities": ['
    recs, status = parse_relation_records(body, "hyperedges", HyperEdgeModel, "hyper")
    c.check("截断输出能抢救出完整元素", len(recs) >= 1, (len(recs), status))
    c.check("重复 15 遍去重后只剩 1 条", len(recs) == 1, len(recs))
    c.check("抢救路径标记为 salvaged", status == "salvaged", status)
    c.check(
        "抢救出的内容正确",
        recs and recs[0]["description"] == LOOPED["description"],
        recs[0]["description"] if recs else None,
    )

    # --- 3. 截断发生在两条不同关系之后 ---
    body = '{"hyperedges": [' + json.dumps(LOOPED) + ", " + json.dumps(OTHER) + ', {"desc'
    recs, _ = parse_relation_records(body, "hyperedges", HyperEdgeModel, "hyper")
    c.check("两条不同关系都能救回", len(recs) == 2, len(recs))

    # --- 4. 完整但自身含重复（temp=0 下 finish=stop 也会出现）---
    dup = json.dumps({"hyperedges": [LOOPED] * 3})
    recs, status = parse_relation_records(dup, "hyperedges", HyperEdgeModel, "hyper")
    c.check("完整但重复也去重", len(recs) == 1, len(recs))
    c.check("去重后状态为 deduped", status == "deduped", status)

    # --- 5. 代码围栏 ---
    fenced = "```json\n" + json.dumps({"hyperedges": [LOOPED]}) + "\n```"
    recs, status = parse_relation_records(fenced, "hyperedges", HyperEdgeModel, "hyper")
    c.check("能剥掉 ```json 围栏", len(recs) == 1 and status == "ok", (len(recs), status))

    # --- 6. 多余字段 / 超长字符串不该丢掉整条 ---
    noisy = dict(LOOPED, chunk_index=7, extra_note="x", description="d" * 900)
    recs, _ = parse_relation_records(
        json.dumps({"hyperedges": [noisy]}), "hyperedges", HyperEdgeModel, "hyper"
    )
    c.check("多余字段被裁掉但不丢记录", len(recs) == 1, len(recs))
    c.check(
        "超长 description 被截到 500",
        recs and len(recs[0]["description"]) == 500,
        len(recs[0]["description"]) if recs else None,
    )

    # --- 7. 完全没救（一个完整对象都没有）---
    recs, status = parse_relation_records(
        '{"hyperedges": [{"entities": [', "hyperedges", HyperEdgeModel, "hyper"
    )
    c.check("毫无完整元素时返回空且标记 broken", recs == [] and status == "broken", (recs, status))

    # --- 8. 二分关系的 (source, relation, target) 去重 ---
    rel = {
        "source": "FAK",
        "source_type": "GENE",
        "target": "PI3K",
        "target_type": "GENE",
        "relation": "ACTIVATION",
        "confidence": 0.9,
        "clarity": 1.0,
        "relevance": 0.9,
        "evidence_sentence": "FAK activates PI3K .",
    }
    rel2 = dict(rel, target="ERK")
    recs, status = parse_relation_records(
        json.dumps({"relations": [rel] * 4 + [rel2]}), "relations", BinaryRelationModel, "binary"
    )
    c.check("二分关系按三元组去重", len(recs) == 2, len(recs))

    # --- 9. 括号配平：字符串里的 } 不该被当成对象结束 ---
    tricky = {
        "entities": [
            {"name": "a}b", "type": "GENE"},
            {"name": "c", "type": "GENE"},
            {"name": "d", "type": "GENE"},
        ],
        "description": "brace } inside string",
        "confidence": 0.5,
        "clarity": 0.5,
        "relevance": 0.5,
        "evidence_sentence": "x}",
    }
    body = '{"hyperedges": [' + json.dumps(tricky) + ', {"trunc'
    items = iterate_complete_array_items(body, "hyperedges")
    c.check("字符串里的花括号不会错切对象", len(items) == 1, len(items))

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
