"""Pairwise blind judging and inter-judge agreement statistics."""

from __future__ import annotations

SUBCOMMANDS: dict[str, str] = {
    "pairwise_judge": "成对盲评：A/B 双序、不一致记平、bootstrap CI 与符号检验",
    "agreement_kappa": "人工与裁判一致性：人—人 / 裁判—人 / 裁判—多数票 κ",
    "runs": "runs/ 目录的 list / show / index",
}

__all__ = ["SUBCOMMANDS"]