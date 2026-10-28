"""贝叶斯惊奇度：没有材料时必须判定为「不适用」，不能编出一个数。

背景
----
表 6 里「无检索」一列曾出现 0.388 的惊奇度，而该方法的 125 条记录 material 全为空。
原因是 ``score`` 会把空材料替换成一句 "(the generator had no material)"，
于是先验与后验看到的是同一组信息，差值纯属提示框架差异与采样噪声——
那不是证据引起的信念更新，不能当作测量结果。

本测试锁住这个约束：空材料 -> items 为空、mean 为 None。
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.validation.bayesian_surprise import compute_context_surprise  # noqa: E402
from tests.checker import Checker  # noqa: E402


class _NoCallScorer:
    """不应被调用：若被调用说明空材料仍然走到了模型。"""

    def __init__(self):
        self.calls = 0

    async def score(self, **kw):  # noqa: ANN003
        self.calls += 1
        raise AssertionError("空材料不应触发模型调用")


def main() -> int:
    c = Checker("surprise_requires_material")

    scorer = _NoCallScorer()
    out = asyncio.run(
        compute_context_surprise(scorer, ["(a) --[R]--> (b)"], "", question="q", concurrency=2)
    )
    c.check("空材料 -> n=0", out.get("n") == 0, str(out.get("n")))
    c.check(
        "空材料 -> mean 为 None",
        out.get("mean_normalized_surprise") is None,
        str(out.get("mean_normalized_surprise")),
    )
    c.check("空材料 -> items 为空", not out.get("items"), str(out.get("items")))
    c.check("空材料 -> 未调用模型", scorer.calls == 0, f"calls={scorer.calls}")
    c.check("空材料 -> note 说明不适用", "不适用" in str(out.get("note")), str(out.get("note")))

    # 只有空白字符同样视为没有材料
    scorer2 = _NoCallScorer()
    out2 = asyncio.run(
        compute_context_surprise(
            scorer2, ["(a) --[R]--> (b)"], "   \n\t ", question="q", concurrency=2
        )
    )
    c.check(
        "纯空白材料同样不适用",
        out2.get("mean_normalized_surprise") is None and scorer2.calls == 0,
        str(out2.get("note")),
    )

    # 没有断言时依旧返回空（原有行为不变）
    scorer3 = _NoCallScorer()
    out3 = asyncio.run(
        compute_context_surprise(scorer3, [], "some material", question="q", concurrency=2)
    )
    c.check("无断言 -> n=0", out3.get("n") == 0, str(out3.get("n")))

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
