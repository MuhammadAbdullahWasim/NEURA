"""
run_training.py: wrapper around nnUNetv2_train CLI.

Supports both 2D (local RTX 2050) and 3D fullres (Kaggle T4) plans.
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
logger = logging.getLogger("run_training")

VALID_PLANS = {"2d", "3d_fullres", "3d_lowres", "3d_cascade_fullres"}


def run_training(
    dataset_id: str = config.NNUNET_DATASET_ID,
    plan: str = "2d",
    fold: int = 0,
    continue_training: bool = False,
    export_val_logits: bool = False,
) -> int:
    """
    Call nnUNetv2_train for the given plan and fold.

    Parameters
    ----------
    dataset_id        : 3-digit string e.g. '001'.
    plan              : one of '2d', '3d_fullres', '3d_lowres'.
    fold              : cross-validation fold index (0–4; use 0 for single run).
    continue_training : pass -c flag to resume an interrupted run.
    export_val_logits : pass --npz to save softmax predictions for validation.

    Returns
    -------
    Return code from the subprocess (0 = success).
    """
    if plan not in VALID_PLANS:
        raise ValueError(f"plan must be one of {VALID_PLANS}, got '{plan}'")

    cmd = [
        "nnUNetv2_train",
        dataset_id,
        plan,
        str(fold),
    ]
    if continue_training:
        cmd.append("-c")
    if export_val_logits:
        cmd.append("--npz")

    logger.info(
        "Training Dataset%s  plan=%s  fold=%d",
        dataset_id, plan, fold,
    )
    logger.info("Command: %s", " ".join(cmd))

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        logger.error("nnUNetv2_train failed (code %d)", result.returncode)
    else:
        logger.info("Training complete. Checkpoint at: %s", _checkpoint_path(plan))

    return result.returncode


def _checkpoint_path(plan: str) -> Path:
    """Return the expected best checkpoint path for the given plan."""
    if plan == "3d_fullres":
        return config.NNUNET_3D_CHECKPOINT
    return config.NNUNET_2D_CHECKPOINT


# ── CLI ────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run nnUNetv2_train for Dataset001_BraTS2021."
    )
    p.add_argument(
        "--plan", choices=sorted(VALID_PLANS), default="2d",
        help="nnU-Net plan to train (default: 2d)",
    )
    p.add_argument(
        "--fold", type=int, default=0,
        help="Cross-validation fold (default: 0)",
    )
    p.add_argument(
        "--continue_training", action="store_true",
        help="Resume an interrupted training run (-c flag)",
    )
    p.add_argument(
        "--npz", dest="export_val_logits", action="store_true",
        help="Export validation softmax predictions as .npz (--npz flag)",
    )
    return p


def main() -> int:
    args = _build_parser().parse_args()
    return run_training(
        plan=args.plan,
        fold=args.fold,
        continue_training=args.continue_training,
        export_val_logits=args.export_val_logits,
    )


if __name__ == "__main__":
    sys.exit(main())
