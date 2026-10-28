"""Windows 中文控制台的编码护栏。

`print()` / `logger.*()` 里只要出现一个 GBK 编不了的字符（`−` U+2212、`⚠` U+26A0、
`✓`/`✗`、`✅`/`❌`、`↔`、`▸`、`↳` …），在中文 Windows 上就会直接抛
``UnicodeEncodeError`` 把脚本打断 —— 本仓库已经栽过一次：``figure_ablation_overview.py``
图都存好了，结尾打印 `Q8 − without the module` 时崩掉，退出码 1，还在输出目录里留了个
半成品临时文件。

约定：给终端看的文本只用 ASCII。要好看的花样走 ``agent/logging_utils``（那边本来也写着
「无 emoji、无花哨边框」）。``data/SpaceOmicsBench/`` 是 vendored 第三方代码，不在管辖范围。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.checker import Checker  # noqa: E402

#: 只管仓库自己拥有的代码。``data/`` 下可能散落着一次性的临时脚本（实测集群
#: ``data/raw/merge_csv.py`` 就带 emoji），那是数据目录、不进版本库，不该由这条
#: 护栏来管；``SpaceOmicsBench`` 是 vendored 第三方代码。
CODE_ROOTS = ("agent", "scripts", "src", "tests", "web", "karma")
OUT_CALLS = {"print", "info", "warning", "error", "debug", "critical", "exception"}


def _bad_chars(text: str):
    for ch in text:
        try:
            ch.encode("gbk")
        except UnicodeEncodeError:
            yield ch


def _iter_sources():
    for rel in CODE_ROOTS:
        base = ROOT / rel
        if base.is_dir():
            for p in sorted(base.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                yield p
    for p in sorted(ROOT.glob("*.py")):
        yield p


def scan() -> list:
    hits = []
    for p in _iter_sources():
        rel = p.relative_to(ROOT).as_posix()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if name not in OUT_CALLS:
                continue
            for a in node.args:
                for s in [
                    n
                    for n in ast.walk(a)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                ]:
                    for ch in _bad_chars(s.value):
                        hits.append((rel, s.lineno, f"U+{ord(ch):04X}"))
                        break
    return hits


def main() -> int:
    c = Checker("终端输出只用 ASCII（中文 Windows 护栏）")
    hits = scan()
    c.check("print / logger 里没有 GBK 编不了的字符", not hits, hits[:12])
    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
