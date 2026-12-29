"""
pipeline.py: end-to-end preprocessing pipeline for BraTS 2021.

Chain applied to each patient:
    load -> zscore_normalize -> remap_labels -> (optional augment) -> one_hot_encode

Usable as a module (imported by training/dataset.py) or as a CLI script to cache
preprocessed volumes to disk.
"""

import sys
import argparse
import logging
import numpy as np
from pathlib import Path

# Ensure the project root is on sys.path when this module is run directly
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config import DATA_ROOT, SUBSET, MODALITIES, LOG_DIR
from preprocessing.loader import load_patient, list_patient_dirs
from preprocessing.normalizer import zscore_normalize
from preprocessing.encoder import remap_labels, one_hot_encode


# ── Logging setup ─────────────────────────────────────────────────────────────

def _get_logger(log_dir: Path) -> logging.Logger:
    """Return a logger that writes to both console and a log file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "preprocessing.log"

    logger = logging.getLogger("preprocessing.pipeline")
    if logger.handlers:
        return logger   # already configured

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(levelname)s  %(message)s",
                             datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ── Core pipeline function ────────────────────────────────────────────────────

def preprocess_patient(
    patient_dir: Path,
    augment: bool = False,
) -> dict:
    """
    Run the full preprocessing pipeline for one BraTS 2021 patient.

    Steps (in order):
        1. Load 4 modality volumes + raw segmentation mask (nibabel).
        2. Z-score normalise each modality independently (brain-masked).
        3. Remap segmentation labels: 4 -> 3  (makes indices contiguous {0,1,2,3}).
        4. Optionally apply random augmentation via torchio (training only).
        5. One-hot encode the (possibly augmented) remapped mask.

    Parameters:
        patient_dir : Path to the patient folder, e.g. .../BraTS2021_00000/
        augment     : if True, apply random flips + affine transforms.
                      Should be True only during training, never at inference.

    Returns:
        dict with keys:
            'patient_id'  : str
            'images'      : float32 ndarray (C, H, W, D) -- normalised modalities
            'seg_raw'     : int32  ndarray (H, W, D)     -- raw labels {0,1,2,4}
            'seg_remapped': int32  ndarray (H, W, D)     -- contiguous {0,1,2,3}
            'seg_onehot'  : uint8  ndarray (4, H, W, D)  -- one-hot encoded

    Example:
        from preprocessing.pipeline import preprocess_patient
        from pathlib import Path
        result = preprocess_patient(Path('data/BraTS2021_Training_Data/BraTS2021_00000'))
        print(result['images'].shape)       # (4, 240, 240, 155)
        print(result['seg_remapped'].shape) # (240, 240, 155)
        print(result['seg_onehot'].shape)   # (4, 240, 240, 155)
    """
    # Step 1: Load
    images, seg_raw = load_patient(patient_dir, MODALITIES)

    # Step 2: Normalise
    images = zscore_normalize(images)

    # Step 3: Remap labels 4 -> 3 for contiguous indexing
    seg_remapped = remap_labels(seg_raw)

    # Step 4: Augment (training only); operates on already-remapped labels
    if augment:
        from preprocessing.augmentation import augment_patient
        images, seg_remapped = augment_patient(images, seg_remapped)

    # Step 5: One-hot encode the (possibly augmented) remapped mask
    seg_onehot = one_hot_encode(seg_remapped)

    return {
        "patient_id":   patient_dir.name,
        "images":       images,
        "seg_raw":      seg_raw,
        "seg_remapped": seg_remapped,
        "seg_onehot":   seg_onehot,
    }


# ── CLI entry point ───────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Preprocess BraTS 2021 patients and optionally cache results to disk. "
            "Outputs one .npz file per patient containing normalised images and "
            "the remapped segmentation mask."
        )
    )
    p.add_argument(
        "--subset", type=int, default=SUBSET,
        help=(
            f"Number of patients to process "
            f"(default: {SUBSET} from config.py; pass 0 or omit for all patients)"
        ),
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=str(_project_root / "checkpoints" / "preprocessed_cache"),
        help="Directory for .npz output files",
    )
    p.add_argument(
        "--augment",
        action="store_true",
        help="Apply random augmentation (for testing the augmentation pipeline)",
    )
    p.add_argument(
        "--validate",
        action="store_true",
        default=True,
        help="Run shape/label assertions on each result (default: enabled)",
    )
    return p


def main() -> int:
    """
    CLI: preprocess a subset of BraTS 2021 patients and save as .npz files.

    Returns:
        0 on success, 1 if any patient failed.
    """
    args   = _build_parser().parse_args()
    logger = _get_logger(LOG_DIR)

    subset     = args.subset if args.subset and args.subset > 0 else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    patient_dirs = list_patient_dirs(DATA_ROOT, subset=subset)

    logger.info("=" * 60)
    logger.info("BraTS 2021 Preprocessing Pipeline")
    logger.info(f"  Data root    : {DATA_ROOT}")
    logger.info(f"  Patients     : {len(patient_dirs)}")
    logger.info(f"  Augment      : {args.augment}")
    logger.info(f"  Output dir   : {output_dir}")
    logger.info("=" * 60)

    try:
        from tqdm import tqdm
        iterator = tqdm(patient_dirs, desc="Preprocessing", unit="patient")
    except ImportError:
        iterator = patient_dirs

    errors: list = []

    for patient_dir in iterator:
        pid = patient_dir.name
        try:
            result = preprocess_patient(patient_dir, augment=args.augment)

            if args.validate:
                from preprocessing.encoder import validate_preprocessing_output
                validate_preprocessing_output(result)

            # Save normalised images and remapped mask; seg_raw and one-hot are
            # omitted to save disk space (one-hot is recomputed from seg_remapped)
            out_path = output_dir / f"{pid}.npz"
            np.savez_compressed(
                str(out_path),
                images      =result["images"],
                seg_remapped=result["seg_remapped"],
            )

        except Exception as exc:
            logger.error(f"Failed to process {pid}: {exc}")
            errors.append((pid, str(exc)))

    total  = len(patient_dirs)
    failed = len(errors)
    logger.info(f"Done: {total - failed}/{total} patients succeeded.")

    if errors:
        logger.warning(f"{failed} patient(s) failed:")
        for pid, msg in errors:
            logger.warning(f"  {pid}: {msg}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
