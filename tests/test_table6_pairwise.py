"""Table 6 后处理：pairwise 四维度胜率。

锁两件容易静默出错的事：

1. ``_pairwise_one`` 返回的胜者 token 必须归一成 ``A`` / ``B`` / ``tie`` / ``error``。
   模型回的是小写 ``"a"``，而调用方按 ``"A"`` 分支——一旦两边大小写对不上，
   每一次判定都会落进 ``error``，胜率矩阵全空却看不出哪里错了（本模块的 smoke
   产物就曾经是 8/8 error 与 8/8 tie）。
2. ``--concurrency`` 必须真的并发（原先在循环里逐次 ``await``，参数形同虚设），
   且随机交换 A/B 后要把胜者还原回原本的方法名。
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import table6_postprocess as tp  # noqa: E402
from tests.checker import Checker  # noqa: E402

GOOD = "GOOD-ANSWER"
BAD = "BAD-ANSWER"


class _StubLLM:
    """按「哪一侧的答案里带 GOOD」决定胜者——用来验证胜者还原逻辑。"""

    def __init__(self, counters):
        self.counters = counters

    async def ainvoke(self, prompt):
        self.counters["cur"] += 1
        self.counters["max"] = max(self.counters["max"], self.counters["cur"])
        await asyncio.sleep(0.02)
        self.counters["cur"] -= 1
        body = prompt.split("Question:", 1)[-1]
        a_text = body.split("Answer A:", 1)[-1].split("Answer B:", 1)[0]
        b_text = body.split("Answer B:", 1)[-1]
        if GOOD in a_text:
            return types.SimpleNamespace(content='{"winner": "a"}')
        if GOOD in b_text:
            return types.SimpleNamespace(content='{"winner": "B"}')
        return types.SimpleNamespace(content='{"winner": "tie"}')


class _StubFactory:
    llm_model = "stub"

    def __init__(self, counters):
        self.counters = counters

    def create(self, **kw):
        return _StubLLM(self.counters)


def _raw(n_q: int = 3):
    def rec(method, i):
        text = f"{GOOD} {method} {i}" if method == "hyper" else f"{BAD} {method} {i}"
        return {"query": f"q{i}", "answer": text, "nl_summary": text}

    return {m: [rec(m, i) for i in range(n_q)] for m in ("none", "binary", "hyper")}


def main() -> int:
    c = Checker("Table 6 pairwise 四维度胜率")

    # ---- 1. 胜者 token 归一 ----
    async def token_of(content):
        llm = types.SimpleNamespace(ainvoke=lambda prompt, _c=content: _ret(_c))
        return await tp._pairwise_one(llm, "Overall", "def", "q", "a", "b", asyncio.Semaphore(1))

    async def _ret(content):
        return types.SimpleNamespace(content=content)

    cases = [
        ('{"winner": "A"}', "A"),
        ('{"winner": "a"}', "A"),
        ('{"winner": "B"}', "B"),
        ('{"winner": "b"}', "B"),
        ('{"winner": "tie"}', "tie"),
        ('{"winner": "Tie"}', "tie"),
        ('{"winner": "??"}', "error"),
        ("not json", "error"),
    ]
    got = [asyncio.run(token_of(text)) for text, _ in cases]
    c.check(
        "胜者 token 归一为 A/B/tie/error（大小写不敏感）",
        got == [want for _, want in cases],
        list(zip(got, [w for _, w in cases])),
    )

    # ---- 2. 端到端：并发 + 胜者还原 ----
    counters = {"cur": 0, "max": 0}
    tmp = Path(tempfile.mkdtemp(prefix="pairwise_"))
    inp = tmp / "raw.json"
    out = tmp / "win.json"
    inp.write_text(json.dumps(_raw()), encoding="utf-8")

    tp._load_llm_factory = lambda args: _StubFactory(counters)
    args = types.SimpleNamespace(
        input=inp,
        output=out,
        base_url=None,
        api_key=None,
        model=None,
        concurrency=6,
        max_answer_length=8000,
        seed=42,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        rc = asyncio.run(tp.cmd_pairwise(args))
    c.check("端到端正常退出", rc == 0, rc)

    blob = json.loads(out.read_text(encoding="utf-8"))
    details = blob["details"]
    n_pairs, n_dim = 3, 4
    c.check("明细条数 = 方法对 × 题数 × 维度", len(details) == n_pairs * 3 * n_dim, len(details))
    c.check(
        "明细按 (题号, 方法对, 维度) 排序（并发后仍可复现）",
        details
        == sorted(
            details, key=lambda d: (d["question"], d["method_a"], d["method_b"], d["dimension"])
        ),
    )
    c.check(
        "没有一条判定落进 error",
        all(d["winner"] != "error" for d in details),
        sorted({d["winner"] for d in details}),
    )
    c.check("--concurrency 真的并发（观测到的最大并发 > 1）", counters["max"] > 1, counters["max"])

    c.check(
        "胜者已还原回原始方法名：hyper 参与的两对全胜、none vs binary 全平",
        all(
            blob["summary"]["dimensions"][dim]["matrix"]["none_vs_hyper"]["B_wins"] == 3
            and blob["summary"]["dimensions"][dim]["matrix"]["binary_vs_hyper"]["B_wins"] == 3
            and blob["summary"]["dimensions"][dim]["matrix"]["none_vs_binary"]["tie"] == 3
            for dim in ("Comprehensiveness", "Diversity", "Empowerment", "Overall")
        ),
        {dim: blob["summary"]["dimensions"][dim]["matrix"] for dim in ("Comprehensiveness",)},
    )

    c.check(
        "胜率只在 A/B 之间归一（x/(A+B)），平局不进分子",
        blob["summary"]["dimensions"]["Overall"]["matrix"]["none_vs_hyper"]["win_rate_B"] == 1.0,
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
