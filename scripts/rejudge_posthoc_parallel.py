"""兼容入口：实现已迁移到 :mod:`scripts.kg.rejudge_posthoc_parallel`。

保留两种旧用法：

* ``python scripts/kg/rejudge_posthoc_parallel.py ...``
* ``from scripts.rejudge_posthoc_parallel import <name>``

新代码请直接使用 ``scripts.kg.rejudge_posthoc_parallel``。
"""

from __future__ import annotations

import runpy
import sys
from importlib import import_module
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_TARGET = "scripts.kg.rejudge_posthoc_parallel"

if __name__ == "__main__":
    runpy.run_module(_TARGET, run_name="__main__", alter_sys=True)
else:
    _impl = import_module(_TARGET)
    sys.modules[__name__] = _impl
