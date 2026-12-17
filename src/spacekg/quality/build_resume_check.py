#!/usr/bin/env python
"""build 续跑分支自检：确认需要重建的篇目一定进入 todo。"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

import spacekg.kg.build as B

class _Record:
    """最小 BuildRecord 替身：只保留续跑判定与统计汇总用到的字段。"""

    def __init__(self, build_fp: str, paper_fp: str) -> None:
        self.source_sha256 = "sha"
        self.statistics = {"build_fingerprint": build_fp, "paper_fingerprint": paper_fp}
        self.entities = []
        self.binary_relations = []
        self.hyperedges = []
        self.partial = False

class _Store:
    def __init__(self, out_dir: Path, records: dict) -> None:
        self.out_dir = out_dir
        self.records = records
        self.saved = []
        self.summary = None

    def path_for(self, stem: str) -> Path:
        return self.out_dir / f"{stem}.json"

    def load(self, stem: str):
        return self.records[stem]

    def save(self, stem: str, rec) -> None:
        self.saved.append(stem)
        self.records[stem] = rec

    def iter_records(self):
        return list(self.records.values())

    def write_summary(self, summary) -> None:
        self.summary = summary

class _Pipeline:
    build_fingerprint = "FP1"
    extraction_fingerprint = "EF1"
    annotator = True
    summarizer = True
    iterative = True
    reuse_extraction = False
    extraction_cache_dir = ""

    def __init__(self, built):
        self.built = built

    def _paper_fingerprint(self, path, _sha: str) -> str:
        return "PF-ok" if path.stem == "a" else "PF-new"

    def _pubtator_fingerprint(self, _path) -> str:
        return "PU-new"

    async def run_paper(self, path):
        self.built.append(path.stem)
        rec = _Record("FP1", "PF-new")
        rec.statistics.update({
            "total_tokens": 10, "prompt_tokens": 6, "completion_tokens": 4,
            "processing_time_seconds": 1.0, "extraction_cache": "miss",
        })
        return rec

def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        inp = tmp / "md"
        out = tmp / "raw" / "P1"
        inp.mkdir(parents=True)
        out.mkdir(parents=True)
        names = ("a", "b", "c", "d")
        for name in names:
            (inp / f"{name}.md").write_text("text", encoding="utf-8")
            (out / f"{name}.json").write_text("{}", encoding="utf-8")

        records = {
            "a": _Record("FP1", "PF-ok"),
            "b": _Record("FP1", "PF-old"),
            "c": _Record("FP1", "PF-ok"),
            "d": _Record("FP0", "PF-ok"),
        }
        store = _Store(out, records)
        B.RawStore = lambda _out: store
        B.sha256_file = lambda _path: "sha"
        B.record_partial_reasons = lambda rec: (
            ["chunk_missing"] if rec is records["c"] else []
        )

        built = []
        summary = asyncio.run(B.BuildPipeline.run_batch(
            _Pipeline(built), inp, out, papers_concurrency=1
        ))

    expected = ["b", "c", "d"]
    problems = []
    if built != expected:
        problems.append(f"应当重建 {expected}，实际 {built}")
    if summary["skipped"] != 1:
        problems.append(f"应当跳过 1 篇，实际 {summary['skipped']}")
    if summary["completed"] != 3:
        problems.append(f"应当完成 3 篇，实际 {summary['completed']}")

    if problems:
        for item in problems:
            print(f"[FAIL] {item}")
        return 1
    print("[ok] 完整篇目跳过，PubTator 变化/残缺/管线变化三类都进入重建")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
