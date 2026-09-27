"""核验口径只有一处定义（`agent/validation/protocol.py`）。

只测真正会算错指标的三件事：有效性口径、判定词表来源、核验是否"自己在查"。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402


def main() -> int:
    c = Checker("核验协议唯一来源")

    from agent.validation import protocol as P
    import agent.validation.external_verifier as ev

    # 判定词表与默认参数只在 protocol 里定义一次
    c.check("判定词表集中在 protocol",
            P.JUDGMENTS_SUPPORT == ("supported", "unsupported")
            and set(P.JUDGMENTS_EXTRACTION) == {"correct", "partial", "incorrect", "unknown"})
    c.check("核验器从 protocol 取词表，不另立一份",
            ev.SUPPORT_JUDGMENTS == P.JUDGMENTS_SUPPORT
            and ev.MODE_SUPPORT == P.MODE_SUPPORT)

    # 有效性口径：空端点、超边成员不足都不计入统计（曾经算错过支持率）
    c.check("有效性口径集中在 protocol 且判得对",
            P.is_valid_unit("binary", {"head": "a", "tail": ""}) is False
            and P.is_valid_unit("hyperedge", {"entities": ["a", "b"],
                                              "description": "d"}) is False
            and P.is_valid_unit("hyperedge", {"entities": ["a", "b", "c"],
                                              "description": "d"}) is True)
    exec_src = (ROOT / "agent" / "reasoning" / "executor.py").read_text(encoding="utf-8")
    gen_src = (ROOT / "agent" / "reasoning" / "generator_agent.py").read_text(encoding="utf-8")
    c.check("执行器与解析阶段都调用它，而不是各写一套",
            "is_valid_assertion(" in exec_src and "is_valid_assertion(" in gen_src
            and "len([e for e in (h.entities or []) if str(e).strip()]) < 3" not in exec_src)

    # 核验必须是"智能体自己查"：默认不注入证据；不查就打回一次并如实上报
    v_src = (ROOT / "agent" / "validation" / "external_verifier.py").read_text(encoding="utf-8")
    c.check("核验器不再走『预取注入』的默认路径（只有对照脚本用它）",
            "prefetch: bool" not in v_src and "prefetch_unit" in v_src)
    c.check("零工具调用会被打回一次，并要求先检索",
            P.DEFAULT_NO_TOOL_CALL_RETRY == 1
            and "Do not answer from memory without tool output." in P.NO_TOOL_CALL_RETRY_PROMPT
            and "no_tool_call_retry" in v_src)
    c.check("汇总里报出「无工具调用率」",
            "no_tool_call_rate" in ev.ExternalAssertionVerifier.summarize([]))

    # 外部证据不得带自造分数
    src = (ROOT / "agent" / "validation" / "sources.py").read_text(encoding="utf-8")
    c.check("不再给证据硬塞自造置信度",
            '"confidence": 0.75' not in src and '"confidence": 0.8' not in src
            and '"confidence": 0.9' not in src and not (ROOT / "agent" / "validation" / "tuning.py").exists())

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
