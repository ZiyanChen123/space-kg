"""Repository root and data paths shared by all modules."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RESULTS = ROOT / "results"
# Deprecated and experimental data, kept separate from canonical outputs.
DEPRECATED = DATA / "deprecated"
# Canonical resolved-graph artefacts.
GRAPH_RESOLVED = DATA / "graph" / "resolved"


def path(*parts: str) -> Path:
    """仓库根下的路径。"""
    return ROOT.joinpath(*parts)


def data(*parts: str) -> Path:
    """data/ 下的路径。"""
    return DATA.joinpath(*parts)


__all__ = ["ROOT", "DATA", "RESULTS", "DEPRECATED", "GRAPH_RESOLVED", "path", "data"]
