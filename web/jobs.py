"""web/jobs.py — 后台任务管理器。

任务结果会落盘到 ``output/web_jobs/``：``/api/reason``、``/api/comparison`` 这类只在
内存里返回结果的接口，服务端一重启就全丢了。落盘后 ``/api/jobs/{id}`` 与前端
「查看结果」照常可用，被重启打断的任务也能如实标成中断而不是凭空消失。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import traceback
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

from agent.logging_utils import redact_secrets

logger = logging.getLogger(__name__)

#: 落盘目录（``web/`` 的上一级就是工程根）
DEFAULT_PERSIST_DIR = Path(__file__).resolve().parent.parent / "output" / "web_jobs"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Job:
    job_id: str
    kind: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    message: str = ""
    logs: list = field(default_factory=list)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_result: bool = True) -> Dict[str, Any]:
        d = {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status.value,
            "progress": round(self.progress, 4),
            "message": self.message,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed": round(
                (self.finished_at or time.time()) - (self.started_at or self.created_at), 2
            ),
            "params": self.params,
            "logs": self.logs[-200:],
        }
        if include_result:
            d["result"] = self.result
        return d


class JobManager:
    _MAX_JOBS = 200
    #: 启动时最多把多少个历史任务读回内存。单个 result 可能几百 KB，
    #: 200 个全读回来要上百 MB；更老的留在磁盘上，需要时自己翻。
    _MAX_RESTORE = 30

    def __init__(self, persist_dir: Optional[Path] = None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        # 这里故意没有锁：所有 _jobs/_tasks 的增删都在事件循环里同步完成
        # （没有任何 await 夹在中间），而 asyncio 单线程不会在同步代码中间切换任务。
        self._persist_dir: Optional[Path] = (
            Path(persist_dir) if persist_dir is not None else DEFAULT_PERSIST_DIR
        )
        self.restore()

    def _persist_path(self, job: Job) -> Path:
        # 时间戳前缀必须保持可排序：restore() 依赖文件名排序取最近记录
        return self._persist_dir / f"{int(job.created_at)}_{job.kind}_{job.job_id}.json"

    def _persist(self, job: Job) -> None:
        """把任务写进 ``output/web_jobs/``。

        写失败绝不能让任务本身失败（落盘只是留档），所以这里只记一条 warning。
        必须先过 ``jsonable_encoder``：任务结果里混着 dataclass 对象，裸 ``json.dumps``
        会抛 TypeError，于是接口正常、归档却停在提交时那条 ``queued``，重启后还会被
        restore() 误判成服务重启中断；用同一个编码器也保证归档与接口返回值一致。
        """
        if not self._persist_dir:
            return
        try:
            payload = job.to_dict()
            try:
                from fastapi.encoders import jsonable_encoder
                payload = jsonable_encoder(payload)
            except Exception:
                pass    # 没有 fastapi（单测环境）就退回原样
            text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            path = self._persist_path(job)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)   # 原子替换：写一半崩掉也不会留下半个 JSON
        except Exception as exc:
            logger.warning("[Job %s] 落盘失败: %s", job.job_id, exc)

    def restore(self) -> int:
        """启动时把最近的记录读回内存，返回读回的数量。"""
        if not self._persist_dir or not self._persist_dir.exists():
            return 0
        files = sorted(self._persist_dir.glob("*.json"), reverse=True)[: self._MAX_RESTORE]
        n = 0
        for f in files:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                job = Job(job_id=d["job_id"], kind=d.get("kind", ""),
                          params=d.get("params") or {})
                job.status = JobStatus(d.get("status", "failed"))
                job.progress = float(d.get("progress") or 0.0)
                job.message = d.get("message") or ""
                job.logs = d.get("logs") or []
                job.result = d.get("result")
                job.error = d.get("error")
                job.created_at = float(d.get("created_at") or time.time())
                job.started_at = d.get("started_at")
                job.finished_at = d.get("finished_at")
            except Exception as exc:
                logger.warning("[Jobs] 读取历史任务失败 %s: %s", f.name, exc)
                continue
            # 文件里仍是 running/queued 说明上个进程死在半路，如实标成中断
            if job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                job.status = JobStatus.FAILED
                job.error = ((job.error + "；") if job.error else "") + "服务重启，任务中断"
                job.message = "服务重启，任务中断"
                job.finished_at = job.finished_at or time.time()
            self._jobs[job.job_id] = job
            n += 1
        if n:
            logger.info("[Jobs] 已从 %s 恢复 %d 个历史任务", self._persist_dir, n)
        return n

    def submit(
        self,
        kind: str,
        coro_factory: Callable[["JobContext"], Awaitable[Dict[str, Any]]],
        params: Optional[Dict[str, Any]] = None,
    ) -> Job:
        # 打码放在这一处而不是各个路由：8 个提交点都走这里，漏一个就会漏一个密钥。
        job = Job(job_id=uuid.uuid4().hex[:12], kind=kind,
                  params=redact_secrets(params or {}))
        self._jobs[job.job_id] = job
        self._evict_old()
        self._persist(job)      # 先落一条"已提交"，进程被 kill 也能看出有过这个任务
        ctx = JobContext(job)
        task = asyncio.create_task(self._run(job, ctx, coro_factory))
        self._tasks[job.job_id] = task
        task.add_done_callback(lambda _t, jid=job.job_id: self._tasks.pop(jid, None))
        return job

    async def _run(
        self,
        job: Job,
        ctx: "JobContext",
        coro_factory: Callable[["JobContext"], Awaitable[Dict[str, Any]]],
    ) -> None:
        if job.status is JobStatus.CANCELLED:
            # cancel() 在任务还没开始时就把它标成已取消并落盘了，这里不要复活成 RUNNING
            return
        job.status = JobStatus.RUNNING
        job.started_at = time.time()
        job.message = "任务已开始"
        try:
            result = await coro_factory(ctx)
            job.result = result if isinstance(result, dict) else {"value": result}
            job.status = JobStatus.SUCCEEDED
            job.progress = 1.0
            job.message = "任务完成"
        except asyncio.CancelledError:
            job.status = JobStatus.CANCELLED
            job.message = "任务已取消"
            logger.info("[Job %s] 已取消", job.job_id)
        except Exception as exc:
            job.status = JobStatus.FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            job.message = "任务失败"
            logger.error("[Job %s] 失败: %s\n%s", job.job_id, exc, traceback.format_exc())
        finally:
            job.finished_at = time.time()
            self._persist(job)   # 结束状态（成功/失败/取消）覆盖掉开头那条"已提交"

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 40) -> list:
        jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [j.to_dict(include_result=False) for j in jobs[:limit]]

    def cancel(self, job_id: str) -> bool:
        task = self._tasks.get(job_id)
        job = self._jobs.get(job_id)
        if task is None or task.done():
            return False
        # 任务可能还排在事件循环里没轮到跑：那种情况 task.cancel() 会让协程体一行都不
        # 执行，而 _run 的 try/finally 是唯一会写 CANCELLED 的地方，任务就永远停在
        # QUEUED。所以这里自己先把终态写好。
        task.cancel()
        if job is not None and job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            job.status = JobStatus.CANCELLED
            job.message = "任务已取消"
            job.finished_at = time.time()
            self._persist(job)
        return True

    def clear_finished(self) -> Dict[str, int]:
        """清掉所有已结束（成功/失败/取消）的任务记录，返回 ``{"removed": n, "kept_running": m}``。

        正在跑的一律保留：删掉运行中任务的记录只会让前端失去进度条和日志，任务本身
        还在后台跑。归档文件不删而是移到 ``_cleared/``：列表要干净，但留档不该静默
        销毁；恢复时只扫顶层，移走后不会再被读回内存。
        """
        done = [jid for jid, j in self._jobs.items()
                if j.status in (JobStatus.SUCCEEDED, JobStatus.FAILED,
                                JobStatus.CANCELLED)]
        for jid in done:
            job = self._jobs.pop(jid, None)
            self._tasks.pop(jid, None)
            if job is not None and self._persist_dir:
                try:
                    src = self._persist_path(job)
                    if src.exists():
                        dst_dir = self._persist_dir / "_cleared"
                        dst_dir.mkdir(parents=True, exist_ok=True)
                        os.replace(src, dst_dir / src.name)
                except Exception as exc:
                    logger.warning("[Job %s] 归档已清空任务失败: %s", jid, exc)
        running = sum(1 for j in self._jobs.values()
                      if j.status in (JobStatus.QUEUED, JobStatus.RUNNING))
        return {"removed": len(done), "kept_running": running}

    def _evict_old(self) -> None:
        if len(self._jobs) <= self._MAX_JOBS:
            return
        finished = sorted(
            (j for j in self._jobs.values()
             if j.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED)),
            key=lambda j: j.created_at,
        )
        for j in finished[: max(0, len(self._jobs) - self._MAX_JOBS)]:
            self._jobs.pop(j.job_id, None)


class JobContext:
    def __init__(self, job: Job):
        self.job = job

    def set_progress(self, value: float, message: str = "") -> None:
        self.job.progress = max(0.0, min(1.0, float(value)))
        if message:
            self.job.message = message

    def log(self, message: str) -> None:
        self.job.logs.append({"t": time.time(), "msg": str(message)[:600]})
        if len(self.job.logs) > 500:
            del self.job.logs[:200]


_manager: Optional[JobManager] = None


def get_job_manager(persist_dir: Optional[Path] = None) -> JobManager:
    global _manager
    if _manager is None:
        _manager = JobManager(persist_dir=persist_dir)
    return _manager


__all__ = ["JobManager", "Job", "JobStatus", "JobContext", "get_job_manager",
           "DEFAULT_PERSIST_DIR"]