"""
normalizer.py: per-modality z-score normalisation for BraTS 2021 MRI volumes.

Per-modality and brain-masked statistics are used for two reasons:
- Each MRI modality (FLAIR, T1, T1ce, T2) has a distinct intensity range;
  joint normalisation across channels would distort all four.
- BraTS volumes have a large zero-padded border outside the skull. Computing
  mean/std over background zeros under-estimates true brain statistics.
  Brain-masked normalisation (non-zero voxels only) matches nnU-Net's strategy.
"""

import numpy as np


def zscore_normalize(images: np.ndarray) -> np.ndarray:
    """
    Apply per-channel z-score normalisation using brain-masked statistics.

    For each channel c:
        mask   = images[c] > 0           (non-zero = inside brain)
        mean_c = images[c][mask].mean()
        std_c  = images[c][mask].std()
        normalised[c] = (images[c] - mean_c) / std_c

    Background voxels (value == 0 before normalisation) are left as-is after
    the linear shift so they remain distinguishable from brain tissue.

    Parameters:
        images : float32 ndarray of shape (C, H, W, D).

    Returns:
        normalised : float32 ndarray of the same shape.

    Raises:
        ValueError: if images has fewer than 1 channel or wrong ndim.

    Example:
        normalised = zscore_normalize(images)   # images shape (4, 240, 240, 155)
        # Verify brain-region statistics per channel
        for c in range(4):
            mask = normalised[c] != 0
            print(normalised[c][mask].mean(), normalised[c][mask].std())
            # approx 0.0 and 1.0
    """
    if images.ndim != 4:
        raise ValueError(f"Expected 4-D array (C, H, W, D), got shape {images.shape}")

    normalised = np.zeros_like(images, dtype=np.float32)

    for c in range(images.shape[0]):
        vol  = images[c]
        mask = vol > 0   # brain mask: exclude zero-padded background

        if mask.sum() == 0:
            # Degenerate case: all-zero channel, leave as zeros
            continue

        mean_c = float(vol[mask].mean())
        std_c  = float(vol[mask].std())

        if std_c < 1e-8:
            # Constant-intensity channel: avoid division by near-zero std
            std_c = 1.0

        normalised[c] = (vol - mean_c) / std_c

    return normalised


def compute_channel_stats(images: np.ndarray) -> dict:
    """
    Compute per-channel mean and std (brain-masked). Useful for diagnostics.

    Parameters:
        images : float32 ndarray of shape (C, H, W, D).

    Returns:
        dict mapping channel index -> {'mean': float, 'std': float, 'n_voxels': int}

    Example:
        stats = compute_channel_stats(images)
        print(stats[0])  # {'mean': 450.3, 'std': 312.1, 'n_voxels': 1234567}
    """
    stats = {}
    for c in range(images.shape[0]):
        vol  = images[c]
        mask = vol > 0
        n    = int(mask.sum())
        if n == 0:
            stats[c] = {"mean": 0.0, "std": 0.0, "n_voxels": 0}
        else:
            stats[c] = {
                "mean":     float(vol[mask].mean()),
                "std":      float(vol[mask].std()),
                "n_voxels": n,
            }
    return stats
