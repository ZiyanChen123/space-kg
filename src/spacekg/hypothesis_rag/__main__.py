"""`python -m spacekg.hypothesis <子命令>`；实现见 :mod:`spacekg.hypothesis.cli`。"""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
