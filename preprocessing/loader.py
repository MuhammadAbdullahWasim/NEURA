"""
loader.py: NIfTI file loading for BraTS 2021 patients.

Loads all 4 modality volumes (FLAIR, T1, T1ce, T2) and the segmentation mask
for a single patient folder, returning them as numpy arrays.

Shape convention (used throughout the project):
    images : float32  (C, H, W, D) = (4, 240, 240, 155)
    seg    : int32    (H, W, D)    = (240, 240, 155)
             values are raw BraTS labels {0, 1, 2, 4} -- no label 3

BraTS 2021 file-naming pattern inside each patient folder:
    BraTS2021_XXXXX_flair.nii.gz
    BraTS2021_XXXXX_t1.nii.gz
    BraTS2021_XXXXX_t1ce.nii.gz
    BraTS2021_XXXXX_t2.nii.gz
    BraTS2021_XXXXX_seg.nii.gz
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from typing import List, Optional, Tuple


def load_patient(
    patient_dir: Path,
    modalities: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load modality volumes and segmentation mask for one BraTS 2021 patient.

    Parameters:
        patient_dir : Path to the patient folder (e.g. .../BraTS2021_00000/)
        modalities  : ordered list of modality suffixes to load.
                      Defaults to ['flair', 't1', 't1ce', 't2'] (config order).

    Returns:
        images : float32 ndarray shape (C, H, W, D)
        seg    : int32  ndarray shape (H, W, D) with raw labels {0, 1, 2, 4}

    Raises:
        FileNotFoundError: if any expected .nii.gz file is missing.

    Example:
        images, seg = load_patient(Path('data/BraTS2021_Training_Data/BraTS2021_00000'))
        assert images.shape == (4, 240, 240, 155)
        assert seg.shape   == (240, 240, 155)
    """
    if modalities is None:
        # Deferred import avoids circular dependency when config is not yet on sys.path
        from config import MODALITIES
        modalities = MODALITIES

    patient_id = patient_dir.name
    channels: List[np.ndarray] = []

    for mod in modalities:
        path = patient_dir / f"{patient_id}_{mod}.nii.gz"
        if not path.exists():
            raise FileNotFoundError(
                f"Modality file not found: {path}\n"
                f"Check that '{patient_dir}' is a valid BraTS 2021 patient folder."
            )
        vol = nib.load(str(path)).get_fdata(dtype=np.float32)
        channels.append(vol)

    images = np.stack(channels, axis=0)  # (C, H, W, D)

    seg_path = patient_dir / f"{patient_id}_seg.nii.gz"
    if not seg_path.exists():
        raise FileNotFoundError(f"Segmentation file not found: {seg_path}")

    seg = nib.load(str(seg_path)).get_fdata(dtype=np.float32).astype(np.int32)

    return images, seg


def list_patient_dirs(
    data_root: Path,
    subset: Optional[int] = None,
) -> List[Path]:
    """
    Return a sorted list of patient directories from the BraTS dataset root.

    Parameters:
        data_root : root directory containing one sub-folder per patient.
        subset    : if given, return only the first N patients (for local runs).

    Returns:
        list of Path objects, one per patient, sorted by folder name.

    Example:
        dirs = list_patient_dirs(config.DATA_ROOT, subset=20)
        print(len(dirs))   # 20 on local, 1251 on Kaggle
    """
    dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    if subset is not None:
        dirs = dirs[:subset]
    return dirs
