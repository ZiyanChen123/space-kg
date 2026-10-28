#!/usr/bin/env python
"""跑全部测试：`python tests/run_all.py`

不依赖 pytest，也不依赖 data/ output/ 里的真实产物（上下文全部现造）。

关于"缺依赖"：开发机通常只装纯逻辑依赖，跑 pipeline 的集群才装 langchain /
fastapi 那一套。所以本脚本把**因缺少可选运行时依赖**而无法导入的模块记为
`SKIP`（计入未验证，不算通过也不算失败），并在末尾大声提示。任何其它异常
仍然是实打实的 FAIL —— 别把真问题混进 SKIP 里。
"""

from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: 只有装了这些才能导入的模块。开发机上没有是正常的，集群上必须有。
OPTIONAL_RUNTIME = {
    "langchain_core",
    "langchain_openai",
    "langgraph",
    "openai",
    "fastapi",
    "uvicorn",
    "starlette",
    "pydantic",
    "matplotlib",
    "scipy",
    "numpy",
    "curl_cffi",
    "PyPDF2",
    "tqdm",
    "dotenv",
    "yaml",
    "httpx",
    "requests",
}

MODULES = [
    "tests.test_source_schema",
    "tests.test_migration",
    "tests.test_web_chunks",
    "tests.test_cache_shortcircuit",
    "tests.test_summary_remap",
    "tests.test_relation_salvage",
    "tests.test_kg_stats",
    "tests.test_tool_protocol",
    "tests.test_stats_routes",
    "tests.test_static_cache",
    "tests.test_frontend_wiring",
    "tests.test_bayesian_surprise",
    "tests.test_table6_surprise",
    "tests.test_table6_pairwise",
    "tests.test_table6_reaggregate",
    "tests.test_baseline_comparison",
    "tests.test_pretty_name",
    "tests.test_pipeline_progress",
    "tests.test_job_persist",
    "tests.test_hypothesis_validation",
    "tests.test_verify_protocol",
    "tests.test_dedup_name_merge",
    "tests.test_lightrag_wiring",
    "tests.test_assemble_only",
    "tests.test_entity_type_guard",
    "tests.test_global_kg_provenance",
    "tests.test_id_census",
    "tests.test_grounding_repeats",
    "tests.test_console_encoding",
    "tests.test_figure_significance_summary",
    "tests.test_audit_source_guard",
    "tests.test_kg_gen_baseline",
    "tests.test_surprise_requires_material",
    "tests.test_kgstore",
]


def main() -> int:
    results: dict[str, int] = {}
    skipped: dict[str, str] = {}

    for name in MODULES:
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        try:
            mod = importlib.import_module(name)
            results[name] = mod.main()
        except ModuleNotFoundError as e:
            root_pkg = (e.name or "").split(".")[0]
            if root_pkg in OPTIONAL_RUNTIME:
                skipped[name] = root_pkg
                print(f"SKIP 缺少可选依赖 `{root_pkg}`，本机跑不了（集群上必跑）")
                continue
            traceback.print_exc()
            results[name] = 1
        except Exception:
            traceback.print_exc()
            results[name] = 1

    print(f"\n{'=' * 60}\n汇总\n{'=' * 60}")
    for name in MODULES:
        if name in skipped:
            print(f"  SKIP  {name}   (缺 {skipped[name]})")
        else:
            print(f"  {'PASS' if results.get(name) == 0 else 'FAIL'}  {name}")

    failed = [n for n, rc in results.items() if rc != 0]
    passed = [n for n, rc in results.items() if rc == 0]
    print(
        f"\n{len(passed)}/{len(MODULES)} 通过"
        + (f"，{len(failed)} 失败" if failed else "，0 失败")
        + (f"，{len(skipped)} 未验证（缺依赖）" if skipped else "")
    )

    if skipped:
        print("\n[!] 以下模块本机**没有验证过**，别当成已通过：")
        for n, p in skipped.items():
            print(f"     {n}  <- 缺 {p}")
        print("   几乎总是解释器选错了：依赖装在 conda 环境 `langgraph_env` 里。")
        print(r"     本地: C:\Users\123\.conda\envs\langgraph_env\python.exe tests\run_all.py")
        print("     集群: /home/czy/miniconda3/envs/langgraph_env/bin/python tests/run_all.py")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
