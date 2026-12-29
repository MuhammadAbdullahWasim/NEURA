"""
metrics.py: Dice coefficient and IoU for WT / TC / ET tumour regions.

All functions operate on numpy arrays containing REMAPPED label values
{0=background, 1=NCR, 2=ED, 3=ET} (raw label 4 has been renamed to 3).

Region definitions (from config.REGION_LABELS):
    WT (Whole Tumor)     = {1, 2, 3}   [original 1+2+4]
    TC (Tumor Core)      = {1, 3}       [original 1+4]
    ET (Enhancing Tumor) = {3}          [original 4]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable

import numpy as np

_proj = Path(__file__).resolve().parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

from config import REGION_LABELS


def compute_region_mask(
    mask: np.ndarray,
    label_set: Iterable[int],
) -> np.ndarray:
    """Return a boolean mask that is True where mask value is in label_set."""
    binary = np.zeros_like(mask, dtype=bool)
    for lbl in label_set:
        binary |= (mask == lbl)
    return binary


def dice_coefficient(
    pred_binary: np.ndarray,
    gt_binary: np.ndarray,
    smooth: float = 1e-6,
) -> float:
    """
    Binary Dice coefficient.

    Parameters
    ----------
    pred_binary : boolean array (H, W, D), predicted region.
    gt_binary   : boolean array (H, W, D), ground-truth region.
    smooth      : numerical stability term.

    Returns
    -------
    Dice score in [0, 1].
    """
    pred = pred_binary.astype(np.float32)
    gt   = gt_binary.astype(np.float32)
    intersection = (pred * gt).sum()
    return float((2.0 * intersection + smooth) / (pred.sum() + gt.sum() + smooth))


def iou_score(
    pred_binary: np.ndarray,
    gt_binary: np.ndarray,
    smooth: float = 1e-6,
) -> float:
    """
    Intersection-over-Union (Jaccard index).

    Parameters
    ----------
    pred_binary : boolean array.
    gt_binary   : boolean array.
    smooth      : numerical stability term.

    Returns
    -------
    IoU score in [0, 1].
    """
    pred = pred_binary.astype(np.float32)
    gt   = gt_binary.astype(np.float32)
    intersection = (pred * gt).sum()
    union        = pred.sum() + gt.sum() - intersection
    return float((intersection + smooth) / (union + smooth))


# BraTS convention when exactly one of prediction / ground truth is empty:
# the diagonal of the 240 x 240 x 155 volume in mm.
HD95_EMPTY_PENALTY = 373.1287


def hd95(
    pred_binary: np.ndarray,
    gt_binary: np.ndarray,
    spacing: tuple = (1.0, 1.0, 1.0),
) -> float:
    """
    95th percentile symmetric Hausdorff distance between two binary masks, in mm.

    Distances are measured between the surface voxels of each mask. Both
    empty gives 0; exactly one empty gives HD95_EMPTY_PENALTY, as in the
    BraTS evaluation.
    """
    from scipy import ndimage

    pred_binary = pred_binary.astype(bool)
    gt_binary = gt_binary.astype(bool)
    if not pred_binary.any() and not gt_binary.any():
        return 0.0
    if not pred_binary.any() or not gt_binary.any():
        return HD95_EMPTY_PENALTY

    # Crop to the union bounding box (plus margin) to keep the transforms small
    idx = np.argwhere(pred_binary | gt_binary)
    lo = np.maximum(idx.min(axis=0) - 2, 0)
    hi = idx.max(axis=0) + 3
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    a, b = pred_binary[sl], gt_binary[sl]

    a_surf = a & ~ndimage.binary_erosion(a)
    b_surf = b & ~ndimage.binary_erosion(b)
    dist_to_b = ndimage.distance_transform_edt(~b_surf, sampling=spacing)
    dist_to_a = ndimage.distance_transform_edt(~a_surf, sampling=spacing)
    d = np.concatenate([dist_to_b[a_surf], dist_to_a[b_surf]])
    return float(np.percentile(d, 95))


def compute_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    region_labels: Dict[str, list] = REGION_LABELS,
    smooth: float = 1e-6,
    include_hd95: bool = False,
) -> Dict[str, float]:
    """
    Compute Dice and IoU for each tumour region.

    Parameters
    ----------
    pred          : integer array (H, W, D) with remapped values {0,1,2,3}.
    gt            : integer array (H, W, D) with remapped values {0,1,2,3}.
    region_labels : dict mapping region name to list of label values.
                    Defaults to config.REGION_LABELS.
    smooth        : numerical stability term.

    Returns
    -------
    dict with keys: {<region>_dice, <region>_iou} for each region, plus
    {<region>_hd95} (mm) when include_hd95 is True.

    Example
    -------
    metrics = compute_metrics(pred, gt)
    # {'WT_dice': 0.87, 'TC_dice': 0.82, 'ET_dice': 0.75,
    #  'WT_iou':  0.77, 'TC_iou':  0.70, 'ET_iou':  0.60}
    """
    results: Dict[str, float] = {}
    for region_name, labels in region_labels.items():
        pred_mask = compute_region_mask(pred, labels)
        gt_mask   = compute_region_mask(gt,   labels)
        results[f"{region_name}_dice"] = dice_coefficient(pred_mask, gt_mask, smooth)
        results[f"{region_name}_iou"]  = iou_score(pred_mask, gt_mask, smooth)
        if include_hd95:
            results[f"{region_name}_hd95"] = hd95(pred_mask, gt_mask)
    return results


def mean_metrics(metrics_list: list[Dict[str, float]]) -> Dict[str, float]:
    """
    Average a list of per-patient metric dicts into one summary dict.

    Parameters
    ----------
    metrics_list : list of dicts returned by compute_metrics().

    Returns
    -------
    Dict with the same keys, values averaged across patients.
    """
    if not metrics_list:
        return {}
    keys = metrics_list[0].keys()
    return {k: float(np.mean([m[k] for m in metrics_list])) for k in keys}
