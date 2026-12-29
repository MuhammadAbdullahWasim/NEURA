"""
format_dataset.py: convert BraTS 2021 patient folders to nnU-Net Dataset structure.

nnU-Net expects the following layout under nnUNet_raw/:
    Dataset001_BraTS2021/
        imagesTr/
            BraTS2021_00000_0000.nii.gz   (FLAIR)
            BraTS2021_00000_0001.nii.gz   (T1)
            BraTS2021_00000_0002.nii.gz   (T1ce)
            BraTS2021_00000_0003.nii.gz   (T2)
            ...
        labelsTr/
            BraTS2021_00000.nii.gz        (remapped seg mask: label 4 -> 3)
        dataset.json

Raw label 4 is remapped to label 3 so that the nnU-Net trainer's softmax output
(class indices 0-3) aligns with the stored mask values.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np

_proj = Path(__file__).resolve().parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

import config
from preprocessing.loader import list_patient_dirs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("format_dataset")

# nnU-Net channel suffix → source file suffix
_MODALITY_MAP = {
    "_0000": "_flair",
    "_0001": "_t1",
    "_0002": "_t1ce",
    "_0003": "_t2",
}


def _remap_seg(seg_data: np.ndarray) -> np.ndarray:
    """Remap label 4 → 3 in-place on a copy (labels 0,1,2 unchanged)."""
    out = seg_data.copy()
    out[out == 4] = 3
    return out


def format_dataset(
    data_root: Path = config.DATA_ROOT,
    output_root: Path = config.NNUNET_RAW,
    dataset_name: str = config.NNUNET_DATASET_NAME,
    subset: Optional[int] = config.SUBSET,
    overwrite: bool = False,
) -> Path:
    """
    Build the nnU-Net Dataset folder from BraTS 2021 patient directories.

    Parameters
    ----------
    data_root   : root directory containing BraTS2021_XXXXX patient folders.
    output_root : nnUNet_raw directory (env var nnUNet_raw).
    dataset_name: e.g. 'Dataset001_BraTS2021'.
    subset      : if set, only process the first N patients.
    overwrite   : if True, delete and recreate imagesTr/ and labelsTr/.

    Returns
    -------
    Path to the created dataset directory (output_root / dataset_name).
    """
    dataset_dir = output_root / dataset_name
    images_dir  = dataset_dir / "imagesTr"
    labels_dir  = dataset_dir / "labelsTr"

    if overwrite:
        shutil.rmtree(images_dir, ignore_errors=True)
        shutil.rmtree(labels_dir, ignore_errors=True)

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    patient_dirs = list_patient_dirs(data_root, subset=subset)
    logger.info(
        "Formatting %d patients → %s",
        len(patient_dirs),
        dataset_dir,
    )

    for patient_dir in patient_dirs:
        pid = patient_dir.name  # e.g. BraTS2021_00000

        # ── Copy modality files ──────────────────────────────────────────────
        for nnunet_suffix, brats_suffix in _MODALITY_MAP.items():
            src = patient_dir / f"{pid}{brats_suffix}.nii.gz"
            dst = images_dir  / f"{pid}{nnunet_suffix}.nii.gz"
            if not dst.exists():
                shutil.copy2(str(src), str(dst))

        # ── Remap segmentation mask ──────────────────────────────────────────
        seg_src = patient_dir / f"{pid}_seg.nii.gz"
        seg_dst = labels_dir  / f"{pid}.nii.gz"

        if not seg_dst.exists():
            nii     = nib.load(str(seg_src))
            raw_seg = np.asanyarray(nii.dataobj).astype(np.uint8)
            new_seg = _remap_seg(raw_seg)
            nib.save(
                nib.Nifti1Image(new_seg, nii.affine, nii.header),
                str(seg_dst),
            )

    logger.info("Modality files and remapped labels written.")

    # ── Write dataset.json ───────────────────────────────────────────────────
    _write_dataset_json(dataset_dir, len(patient_dirs))

    logger.info("dataset.json written.  Dataset ready at: %s", dataset_dir)
    return dataset_dir


def _write_dataset_json(dataset_dir: Path, num_training: int) -> None:
    """Write nnU-Net v2 compatible dataset.json."""
    meta = {
        "channel_names": {
            "0": "FLAIR",
            "1": "T1",
            "2": "T1ce",
            "3": "T2",
        },
        "labels": {
            "background": 0,
            "NCR":        1,
            "ED":         2,
            "ET":         3,
        },
        "numTraining":    num_training,
        "file_ending":    ".nii.gz",
        "name":           config.NNUNET_DATASET_NAME,
        "description":    "BraTS 2021 Task 1: Brain Tumor Segmentation",
        "reference":      "https://www.synapse.org/brats2021",
        "licence":        "CC-BY-NC 4.0",
        "release":        "1.0.0",
        "overwrite_image_reader_writer": "NibabelIOWithReorient",
    }
    out_path = dataset_dir / "dataset.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)


# ── CLI ────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert BraTS 2021 data to nnU-Net Dataset001_BraTS2021 layout."
    )
    p.add_argument(
        "--subset", type=int, default=config.SUBSET,
        help=f"Number of patients to format (default: {config.SUBSET}; 0=all)",
    )
    p.add_argument(
        "--overwrite", action="store_true",
        help="Delete and recreate imagesTr/ and labelsTr/ before formatting",
    )
    return p


def main() -> int:
    args   = _build_parser().parse_args()
    subset = args.subset if args.subset and args.subset > 0 else None
    format_dataset(subset=subset, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
