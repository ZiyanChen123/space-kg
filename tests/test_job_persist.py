"""任务结果落盘 / 重启恢复。

起因：``/api/reason``、``/api/comparison`` 这些接口**只在内存里返回结果、不落盘**，
服务端一重启结果就全没了 —— ``/api/jobs`` 里查不到，前端「查看结果」也点不开。

这里锁死五件事：
  1. 提交时先落一条"已提交"，任务被 kill 也看得出曾经有过；
  2. 结束时用终态覆盖它，结果为 dict 的任务能原样读回来；
  3. 重启后 ``restore()`` 把最近若干条读回内存（``/api/jobs/{id}`` 因此照常可用）；
  4. 上次进程死在半路的任务（文件里还是 running）要如实标成"服务重启，任务中断"，
     不能永远挂在 running 装作还在跑；
  5. 中止：跑着的任务要能停下，落盘成 cancelled（不是 failed）；对已结束或不存在的
     任务 cancel 只返回 False，不抛异常。
另外「清空已结束」只移走归档文件（到 ``_cleared/``），不销毁。
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402
from web.jobs import JobManager, JobStatus  # noqa: E402


async def _make_job(mgr: JobManager, kind: str, result: dict) -> str:
    async def work(ctx):
        ctx.log("干活中")
        return result

    job = mgr.submit(kind, work, params={"q": "x"})
    # 等任务跑完
    for _ in range(200):
        await asyncio.sleep(0.01)
        if job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED):
            break
    return job.job_id


def main() -> int:
    c = Checker("任务结果落盘与重启恢复")

    tmp = Path(tempfile.mkdtemp(prefix="kgjobtest_"))
    mgr = JobManager(persist_dir=tmp)

    jid = asyncio.run(_make_job(mgr, "reason", {"answer": 42, "n": 7}))
    files = list(tmp.glob("*.json"))
    c.check(
        "任务结束后在落盘目录里产生了一份记录", len(files) == 1, [f.name for f in tmp.iterdir()]
    )
    c.check(
        "文件名含时间_类型_id，便于排序与辨认",
        files and files[0].name.endswith(f"_reason_{jid}.json"),
        files and files[0].name,
    )

    saved = json.loads(files[0].read_text(encoding="utf-8")) if files else {}
    c.check(
        "记录里有完整 result（不是只存个 id）",
        saved.get("result") == {"answer": 42, "n": 7},
        saved.get("result"),
    )
    c.check(
        "记录里有 kind / status / params / 日志",
        saved.get("kind") == "reason"
        and saved.get("status") == "succeeded"
        and saved.get("params") == {"q": "x"}
        and any("干活中" in (lg.get("msg") or "") for lg in (saved.get("logs") or [])),
        {k: saved.get(k) for k in ("kind", "status", "params")},
    )
    c.check(
        "没有留下 .tmp 半成品（原子替换）",
        not list(tmp.glob("*.tmp")),
        [f.name for f in tmp.glob("*.tmp")],
    )

    # ---- 模拟服务重启：新建一个 manager，指向同一个目录 ----
    mgr2 = JobManager(persist_dir=tmp)
    got = mgr2.get(jid)
    c.check("重启后能按 job_id 取回任务", got is not None, got)
    if got:
        c.check(
            "重启后 result 原样可用（前端「查看结果」靠它）",
            got.result == {"answer": 42, "n": 7},
            got.result,
        )
        c.check(
            "重启后状态/耗时字段可用",
            got.status == JobStatus.SUCCEEDED and got.finished_at is not None,
            (got.status, got.finished_at),
        )
    c.check(
        "重启后任务出现在列表里（/api/jobs 能列出来）",
        any(x["job_id"] == jid for x in mgr2.list_jobs()),
        mgr2.list_jobs(),
    )

    # ---- 上次进程死在半路 ----
    dead = tmp / "9999999999_reason_deadbeef.json"
    dead.write_text(
        json.dumps(
            {
                "job_id": "deadbeef",
                "kind": "reason",
                "status": "running",
                "progress": 0.15,
                "message": "迭代…",
                "created_at": 1,
                "started_at": 1,
                "finished_at": None,
                "params": {},
                "logs": [],
                "result": None,
                "error": None,
            }
        ),
        encoding="utf-8",
    )
    mgr3 = JobManager(persist_dir=tmp)
    d = mgr3.get("deadbeef")
    c.check(
        "被重启打断的任务标成失败而不是永远 running",
        d is not None and d.status == JobStatus.FAILED,
        d and d.status,
    )
    c.check("中断原因写清楚", d is not None and "中断" in (d.error or ""), d and d.error)

    # ---- 清空已结束：列表干净，但归档文件不能销毁 ----
    removed = mgr2.clear_finished()
    c.check("清空已结束返回移除数量", removed["removed"] >= 1, removed)
    c.check("清空后列表里没有它了", mgr2.get(jid) is None)
    cleared = list((tmp / "_cleared").glob("*.json"))
    c.check(
        "归档文件被移到 _cleared/ 而不是删掉（留档不能静默销毁）",
        len(cleared) == 1 and jid in cleared[0].name,
        [f.name for f in cleared],
    )
    c.check(
        "移走之后不会再被读回内存（恢复到干净状态）", JobManager(persist_dir=tmp).get(jid) is None
    )

    # ---- 单条读失败不能拖垮整个恢复 ----
    (tmp / "8888888888_reason_badjson.json").write_text("{ 这不是 JSON", encoding="utf-8")
    mgr4 = JobManager(persist_dir=tmp)
    c.check("坏文件被跳过，其余记录照常恢复", mgr4.get("deadbeef") is not None, mgr4.list_jobs())

    # ---- 落盘失败不能让任务失败 ----
    blocker = tmp / "afile"
    blocker.write_text("x", encoding="utf-8")
    mgr5 = JobManager(persist_dir=blocker)  # 把目录指成一个文件 -> mkdir 必失败
    jid5 = asyncio.run(_make_job(mgr5, "reason", {"ok": True}))
    c.check(
        "落盘目录不可用时任务照样成功（留档只是副业）",
        mgr5.get(jid5).status == JobStatus.SUCCEEDED,
        mgr5.get(jid5).status,
    )

    # ---- result 里混着 dataclass 对象也必须能落盘 ----
    # 真实事故：reason 任务的结果里装的是 BinaryHypothesis / HyperedgeHypothesis
    # 这些 dataclass，json.dumps 直接抛 "not JSON serializable"，于是终态覆盖失败——
    # 文件停在提交时的 queued，下次重启还被 restore() 误判成"任务中断"。
    @dataclass
    class _Hyp:
        head: str
        relation: str
        tail: str

    tmp2 = Path(tempfile.mkdtemp(prefix="kgjobtest2_"))
    mgr6 = JobManager(persist_dir=tmp2)
    jid6 = asyncio.run(
        _make_job(
            mgr6, "reason", {"hypothesis": {"binary_relations": [_Hyp("a", "CAUSATION", "b")]}}
        )
    )
    f6 = list(tmp2.glob("*.json"))
    c.check(
        "结果是 dataclass 对象时也写得进去（jsonable_encoder）",
        len(f6) == 1,
        [x.name for x in tmp2.iterdir()],
    )
    saved6 = json.loads(f6[0].read_text(encoding="utf-8")) if f6 else {}
    c.check(
        "dataclass 被编码成普通对象而不是丢掉",
        saved6.get("result", {}).get("hypothesis", {}).get("binary_relations")
        == [{"head": "a", "relation": "CAUSATION", "tail": "b"}],
        saved6.get("result"),
    )
    c.check(
        "终态覆盖成功（不是停在提交时的 queued）",
        saved6.get("status") == "succeeded",
        saved6.get("status"),
    )
    mgr7 = JobManager(persist_dir=tmp2)
    c.check(
        "重新读回来也不会被误判成中断",
        mgr7.get(jid6) is not None and mgr7.get(jid6).status == JobStatus.SUCCEEDED,
        mgr7.get(jid6) and mgr7.get(jid6).status,
    )

    # ---- 中止：跑着的任务要能停下来，且落盘成 cancelled 而不是 failed ----
    tmp3 = Path(tempfile.mkdtemp(prefix="kgjobtest3_"))

    async def _cancel_case():
        mgr8 = JobManager(persist_dir=tmp3)
        started = asyncio.Event()

        async def long_work(ctx):
            started.set()
            await asyncio.sleep(30)  # 模拟一条要跑十几分钟的推理
            return {"never": True}

        job = mgr8.submit("reason", long_work, params={})
        await started.wait()
        ok = mgr8.cancel(job.job_id)
        for _ in range(200):
            await asyncio.sleep(0.01)
            if job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED):
                break
        # 再取消一次应当返回 False（已经结束），不能抛异常
        again = mgr8.cancel(job.job_id)
        return mgr8, job, ok, again

    mgr8, job8, ok8, again8 = asyncio.run(_cancel_case())
    c.check("cancel() 对运行中的任务返回 True", ok8)
    c.check(
        "被中止的任务状态是 cancelled（不是 failed）",
        job8.status == JobStatus.CANCELLED,
        job8.status,
    )
    c.check("对已结束的任务再 cancel 返回 False 而不是抛异常", again8 is False)
    c.check("cancel 一个不存在的任务返回 False", mgr8.cancel("no-such-job") is False)

    f8 = list(tmp3.glob("*.json"))
    saved8 = json.loads(f8[0].read_text(encoding="utf-8")) if f8 else {}
    c.check(
        "中止状态也落盘（重启后不会显示成还在跑）",
        saved8.get("status") == "cancelled",
        saved8.get("status"),
    )
    c.check(
        "重启后读回来仍是 cancelled，不会被标成「服务重启，任务中断」",
        JobManager(persist_dir=tmp3).get(job8.job_id).status == JobStatus.CANCELLED,
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
