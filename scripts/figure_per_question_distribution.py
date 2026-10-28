"""兼容入口：实现已迁移到 :mod:`scripts.figures.figure_per_question_distribution`。

保留两种旧用法：

* ``python scripts/figures/figure_per_question_distribution.py ...``
* ``from scripts.figure_per_question_distribution import <name>``

新代码请直接使用 ``scripts.figures.figure_per_question_distribution``。
"""

from __future__ import annotations

import runpy
import sys
from importlib import import_module
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_TARGET = "scripts.figures.figure_per_question_distribution"

if __name__ == "__main__":
    runpy.run_module(_TARGET, run_name="__main__", alter_sys=True)
else:
    _impl = import_module(_TARGET)
    sys.modules[__name__] = _impl
