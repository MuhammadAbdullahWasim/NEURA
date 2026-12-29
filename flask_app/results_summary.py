"""
results_summary.py: headline test-set numbers for the web pages.

Reads the CSVs written by `python -m evaluation.comparison`, so the About and
home pages always show what the evaluation last produced instead of numbers
typed into a template.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Optional

import config

REGIONS = ("WT", "TC", "ET")


def _means(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    out = {"n": len(rows)}
    for col in rows[0]:
        if col == "patient":
            continue
        vals = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
        if vals:
            out[col] = sum(vals) / len(vals)
    return out


@lru_cache(maxsize=1)
def summary() -> dict:
    """
    {"main": {...}, "extended": {...} or None, "first_version": {...}} where each dict
    maps CSV column names (e.g. baseline_WT_dice) to the mean over patients.
    """
    logs = Path(config.LOG_DIR)
    return {
        "main": _means(logs / "model_comparison.csv"),
        "extended": _means(logs / "model_comparison_extended.csv"),
        "first_version": _means(logs / "model_comparison_centre_patch.csv"),
        "main_original": _means(logs / "model_comparison_original_weights.csv"),
        "extended_original": _means(logs / "model_comparison_extended_original_weights.csv"),
    }
