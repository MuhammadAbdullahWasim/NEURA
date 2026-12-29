"""
run_preprocessing.py: wrapper around nnUNetv2_plan_and_preprocess.

Runs fingerprint extraction and plan generation for Dataset001_BraTS2021.
Requires format_dataset.py to have already populated imagesTr/ and labelsTr/.
config.py sets the three nnU-Net environment variables at import time via
os.environ.setdefault().
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

_proj = Path(__file__).resolve().parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

import config  # noqa: F401  # sets nnUNet_raw/preprocessed/results env vars at import

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_preprocessing")


def run_plan_and_preprocess(
    dataset_id: str = config.NNUNET_DATASET_ID,
    verify_integrity: bool = False,
    plans_only: bool = False,
) -> int:
    """
    Call nnUNetv2_plan_and_preprocess for the given dataset.

    Parameters
    ----------
    dataset_id       : 3-digit string e.g. '001'.
    verify_integrity : pass --verify_dataset_integrity to nnUNetv2.
    plans_only       : pass --no_pp to skip the actual preprocessing step.

    Returns
    -------
    Return code from the subprocess (0 = success).
    """
    cmd = [
        "nnUNetv2_plan_and_preprocess",
        "-d", dataset_id,
        "--clean",          # removes stale preprocessed data before reprocessing
    ]
    if verify_integrity:
        cmd.append("--verify_dataset_integrity")
    if plans_only:
        cmd.append("--no_pp")

    logger.info("Running: %s", " ".join(cmd))

    # nnU-Net output streams directly to the terminal
    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        logger.error("nnUNetv2_plan_and_preprocess failed (code %d)", result.returncode)
    else:
        logger.info("Preprocessing complete.")

    return result.returncode


# ── CLI ────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run nnUNetv2_plan_and_preprocess for Dataset001_BraTS2021."
    )
    p.add_argument(
        "--verify", action="store_true",
        help="Add --verify_dataset_integrity (slower but catches corrupted files)",
    )
    p.add_argument(
        "--plans_only", action="store_true",
        help="Generate plans without running preprocessing (--no_pp)",
    )
    return p


def main() -> int:
    args = _build_parser().parse_args()
    return run_plan_and_preprocess(
        verify_integrity=args.verify,
        plans_only=args.plans_only,
    )


if __name__ == "__main__":
    sys.exit(main())
