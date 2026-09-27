"""最小断言辅助（不引入 pytest 依赖，普通 python 即可运行）。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.logging_utils import enable_utf8_console  # noqa: E402

enable_utf8_console()


class Checker:
    def __init__(self, title: str = ""):
        self.title = title
        self.failures: List[str] = []
        if title:
            print(f"===== {title} =====")

    def check(self, name: str, cond: bool, detail: object = "") -> bool:
        if cond:
            print(f"OK   {name}")
        else:
            print(f"FAIL {name}  <- {detail}")
            self.failures.append(name)
        return bool(cond)

    def report(self) -> int:
        print()
        if self.failures:
            print(f"FAILURES ({len(self.failures)}): " + ", ".join(self.failures))
            return 1
        print("ALL CHECKS PASSED")
        return 0
