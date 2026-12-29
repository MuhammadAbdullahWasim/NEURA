"""
dataset.py: PyTorch Dataset for BraTS 2021 patch-based training.

Each __getitem__ call:
    1. Loads one patient (from raw .nii.gz files or a pre-cached .npz file).
    2. Runs preprocessing (normalise + remap) if loading from raw files.
    3. Extracts one random 3D patch of size PATCH_SIZE.
    4. One-hot encodes the patch segmentation mask.
    5. Returns (images_patch, label_patch, onehot_patch).

Pre-cached .npz files (produced by preprocessing.pipeline CLI) skip the slow
NIfTI loading step and typically give 3-5x speedup per epoch.

Windows: num_workers=0 is required in DataLoader. PyTorch multiprocessing on
Windows requires a freeze_support() guard that complicates script entry points.
"""

from __future__ import annotations

import random
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Optional, Tuple


class BraTSDataset(Dataset):
    """
    Patch-based Dataset for BraTS 2021 training and validation.

    Parameters:
        patient_dirs : list of Path objects, one per patient folder.
        patch_size   : 3-tuple (pH, pW, pD) for the spatial crop.
                       (64, 64, 64) fits 4 GB VRAM at batch=1.
        augment      : if True, apply random torchio augmentations (train only).
        cache_dir    : optional Path to a folder of pre-cached .npz files
                       produced by preprocessing.pipeline CLI.  Falls back to
                       on-the-fly NIfTI loading if a file is missing.

    Returns per item:
        images_patch : float32 tensor  (C, pH, pW, pD)
        label_patch  : int64   tensor  (pH, pW, pD)   -- for CrossEntropyLoss
        onehot_patch : float32 tensor  (C, pH, pW, pD) -- for DiceLoss

    Example:
        dirs   = list_patient_dirs(config.DATA_ROOT, subset=20)
        train_ds = BraTSDataset(dirs[:16], patch_size=(64,64,64), augment=True)
        loader   = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
        images, labels, onehot = next(iter(loader))
        # images.shape == (1, 4, 64, 64, 64)
    """

    def __init__(
        self,
        patient_dirs: List[Path],
        patch_size: Tuple[int, int, int] = (64, 64, 64),
        augment: bool = False,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.patient_dirs = [Path(d) for d in patient_dirs]
        self.patch_size   = patch_size
        self.augment      = augment
        self.cache_dir    = Path(cache_dir) if cache_dir else None

    def __len__(self) -> int:
        return len(self.patient_dirs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        patient_dir = self.patient_dirs[idx]
        images, seg_remapped = self._load(patient_dir)

        images_patch, seg_patch = self._random_patch(images, seg_remapped)

        from preprocessing.encoder import one_hot_encode
        onehot_patch = one_hot_encode(seg_patch)  # uint8 (C, pH, pW, pD)

        return (
            torch.from_numpy(images_patch),               # float32 (C, pH, pW, pD)
            torch.from_numpy(seg_patch).long(),            # int64   (pH, pW, pD)
            torch.from_numpy(onehot_patch).float(),        # float32 (C, pH, pW, pD)
        )

    # ── Private helpers ────────────────────────────────────────────────────────

    def _load(self, patient_dir: Path):
        """Load preprocessed arrays, using .npz cache if available."""
        pid = patient_dir.name

        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"{pid}.npz"
            if cache_file.exists():
                data         = np.load(str(cache_file))
                images       = data["images"].astype(np.float32)      # (C, H, W, D)
                seg_remapped = data["seg_remapped"].astype(np.int32)  # (H, W, D)
                if self.augment:
                    from preprocessing.augmentation import augment_patient
                    images, seg_remapped = augment_patient(images, seg_remapped)
                return images, seg_remapped

        # Fallback: load from raw NIfTI files
        from preprocessing.pipeline import preprocess_patient
        result = preprocess_patient(patient_dir, augment=self.augment)
        return result["images"], result["seg_remapped"]

    def _random_patch(
        self,
        images: np.ndarray,
        seg_remapped: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract one random 3D patch ensuring it stays within the volume bounds.

        If the volume is smaller than the patch size along any axis, the full
        volume extent is used along that axis (BraTS volumes are always
        240x240x155, which is larger than the 64x64x64 patch in all dimensions).
        """
        _, H, W, D = images.shape
        pH, pW, pD = self.patch_size

        h0 = random.randint(0, max(0, H - pH))
        w0 = random.randint(0, max(0, W - pW))
        d0 = random.randint(0, max(0, D - pD))

        img_patch = images[:, h0:h0 + pH, w0:w0 + pW, d0:d0 + pD]
        seg_patch = seg_remapped[h0:h0 + pH, w0:w0 + pW, d0:d0 + pD]

        return img_patch, seg_patch

    def _center_patch(
        self,
        images: np.ndarray,
        seg_remapped: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract the centre patch; used during validation for determinism."""
        _, H, W, D = images.shape
        pH, pW, pD = self.patch_size

        h0 = (H - pH) // 2
        w0 = (W - pW) // 2
        d0 = (D - pD) // 2

        img_patch = images[:, h0:h0 + pH, w0:w0 + pW, d0:d0 + pD]
        seg_patch = seg_remapped[h0:h0 + pH, w0:w0 + pW, d0:d0 + pD]

        return img_patch, seg_patch


class BraTSValDataset(BraTSDataset):
    """
    Validation-time Dataset: returns the centre patch deterministically.
    Inherits everything from BraTSDataset; only __getitem__ differs.

    Example:
        val_ds = BraTSValDataset(val_dirs, patch_size=(64,64,64))
        loader  = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    """

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        patient_dir  = self.patient_dirs[idx]
        images, seg_remapped = self._load(patient_dir)

        images_patch, seg_patch = self._center_patch(images, seg_remapped)

        from preprocessing.encoder import one_hot_encode
        onehot_patch = one_hot_encode(seg_patch)

        return (
            torch.from_numpy(images_patch),
            torch.from_numpy(seg_patch).long(),
            torch.from_numpy(onehot_patch).float(),
        )
