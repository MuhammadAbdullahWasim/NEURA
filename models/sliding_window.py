"""
sliding_window.py: full-volume inference for the baseline 3D U-Net.

The baseline is trained on 64^3 patches because a full 240x240x155 volume does
not fit in 4 GB of VRAM during backpropagation. Inference has no backward pass,
so the same patch can be slid across the whole volume and the overlapping
predictions blended. This is the strategy nnU-Net uses, and it lets the
baseline predict every voxel instead of a single centre box.

Overlapping patches are blended with a Gaussian importance map, so voxels near
a patch centre (where the network has the most context) count for more than
voxels near a patch edge.
"""

from __future__ import annotations

from itertools import product
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch


def _gaussian_importance_map(patch_size: Tuple[int, int, int], sigma_scale: float = 0.125) -> np.ndarray:
    """Return a (pH, pW, pD) float32 weight map peaking at the patch centre."""
    axes = []
    for s in patch_size:
        coords = np.arange(s, dtype=np.float32) - (s - 1) / 2.0
        sigma = s * sigma_scale
        axes.append(np.exp(-0.5 * (coords / sigma) ** 2))
    g = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    g = g / g.max()
    # Keep edge weights above zero so every voxel gets a defined average
    g = np.maximum(g, g[g > 0].min(), dtype=np.float32)
    return g.astype(np.float32)


def _starts(size: int, patch: int, step: int) -> List[int]:
    """Patch start indices along one axis, always ending flush with the volume edge."""
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, step))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def brain_mask_from_normalised(images: np.ndarray) -> np.ndarray:
    """
    Recover the brain mask from z-score normalised images.

    zscore_normalize maps the zero background of each channel to one constant
    value, which is that channel's minimum. A voxel is brain if any channel is
    above its background value.
    """
    mins = images.reshape(images.shape[0], -1).min(axis=1)
    return (images > mins[:, None, None, None]).any(axis=0)


def filter_tumour_components(pred: np.ndarray, core_fraction: float = 0.1) -> np.ndarray:
    """
    Drop detached whole-tumour blobs that carry little or no tumour core.

    With full-volume coverage the baseline finds the real tumour (WT recall
    above 0.96 on the test set) but also marks isolated edema-like blobs far
    from it. A connected component of the whole-tumour mask is kept only if its
    core voxel count (NCR or ET) is at least core_fraction of the largest core
    count among all components. If no component has any core, the largest
    component is kept.

    The 0.1 threshold was chosen on 15 held-out patients that are disjoint from
    the 10-patient test set.
    """
    from scipy import ndimage

    lab, n = ndimage.label(pred > 0)
    if n <= 1:
        return pred
    core = np.isin(pred, (1, 3))
    core_counts = np.bincount(lab[core], minlength=n + 1)
    core_counts[0] = 0
    if core_counts.max() == 0:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        keep = np.array([sizes.argmax()])
    else:
        keep = np.where(core_counts >= core_fraction * core_counts.max())[0]
    out = pred.copy()
    out[~np.isin(lab, keep)] = 0
    return out


@torch.no_grad()
def sliding_window_predict(
    model: torch.nn.Module,
    images: np.ndarray,
    device: torch.device,
    patch_size: Tuple[int, int, int] = (64, 64, 64),
    overlap: float = 0.5,
    batch_size: int = 4,
    mask_outside_brain: bool = True,
    return_probs: bool = False,
    progress: Optional[Callable[[float], None]] = None,
):
    """
    Predict a full volume by sliding a patch across it and blending the outputs.

    Parameters
    ----------
    model              : network in eval mode, input (B, C, pH, pW, pD).
    images             : float32 array (C, H, W, D), already normalised.
    device             : torch device.
    patch_size         : patch size used during training.
    overlap            : fraction of overlap between neighbouring patches.
    batch_size         : patches per forward pass.
    mask_outside_brain : force background where every modality is background.
    return_probs       : also return the (K, H, W, D) softmax probabilities.
    progress           : optional callback receiving the fraction of patches done.

    Returns
    -------
    int32 array (H, W, D) with labels {0,1,2,3}, or (labels, probs).
    """
    model.eval()
    C, H, W, D = images.shape
    pH, pW, pD = patch_size
    steps = [max(1, int(round(p * (1.0 - overlap)))) for p in patch_size]

    weight = _gaussian_importance_map(patch_size)
    weight_t = torch.from_numpy(weight).to(device)

    coords = list(product(
        _starts(H, pH, steps[0]),
        _starts(W, pW, steps[1]),
        _starts(D, pD, steps[2]),
    ))

    probs_acc: Optional[torch.Tensor] = None
    weight_acc = torch.zeros((H, W, D), dtype=torch.float32, device=device)
    vol = torch.from_numpy(np.ascontiguousarray(images)).to(device)

    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = torch.stack([vol[:, h:h + pH, w:w + pW, d:d + pD] for h, w, d in chunk])
        probs = torch.softmax(model(batch).float(), dim=1)
        if probs_acc is None:
            probs_acc = torch.zeros((probs.shape[1], H, W, D), dtype=torch.float32, device=device)
        for (h, w, d), p in zip(chunk, probs):
            probs_acc[:, h:h + pH, w:w + pW, d:d + pD] += p * weight_t
            weight_acc[h:h + pH, w:w + pW, d:d + pD] += weight_t
        if progress is not None:
            progress(min(1.0, (i + len(chunk)) / len(coords)))

    probs_acc /= weight_acc.clamp_min(1e-8)
    labels = probs_acc.argmax(dim=0).cpu().numpy().astype(np.int32)

    if mask_outside_brain:
        labels[~brain_mask_from_normalised(images)] = 0

    if return_probs:
        return labels, probs_acc.cpu().numpy()
    return labels
