"""agent/reasoning/json_utils.py — re-export of the shared JSON extractor.

This module used to hold a byte-identical copy of ``agent/json_utils.py``, so any
fix had to be applied twice (and the copy in ``agent/json_utils.py`` even claimed
the two shared an implementation when they did not). The implementation now lives
in ``agent/json_utils.py`` only; this shim keeps the existing import paths working.
"""

from __future__ import annotations

from ..json_utils import (
    extract_json_object,
    repair_json_text,
    strip_code_fence,
    strip_reasoning_blocks,
)

__all__ = ["extract_json_object", "repair_json_text", "strip_code_fence", "strip_reasoning_blocks"]
