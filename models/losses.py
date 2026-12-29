"""
losses.py: Dice Loss and combined Dice + Cross-Entropy loss for 3D segmentation.

Training objective:
    total_loss = DICE_CE_RATIO * dice_loss + (1 - DICE_CE_RATIO) * ce_loss
             = 0.5 * dice_loss + 0.5 * cross_entropy_loss   (default from config)

Rationale for the combined objective:
- Dice Loss is region-overlap based and insensitive to class imbalance (background
  overwhelms tumour voxels by ~300:1). It directly optimises the evaluation metric.
- Cross-Entropy provides dense per-voxel gradient signal that stabilises early
  training and prevents the model from collapsing to all-background predictions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class DiceLoss(nn.Module):
    """
    Soft Dice Loss for multi-class 3D segmentation.

    Operates on raw logits (applies softmax internally).
    Dice is computed per class independently, then averaged.

    Parameters:
        smooth      : Laplace smoothing added to numerator and denominator
                      to avoid 0/0 when a class is absent in a patch.
        skip_bg     : if True (default), exclude class-0 (background) from
                      the per-class Dice average so the loss focuses on tumour.

    Example:
        criterion = DiceLoss(skip_bg=True)
        loss = criterion(pred_logits, target_onehot)
        # pred_logits  : (B, 4, H, W, D) raw logits
        # target_onehot: (B, 4, H, W, D) float one-hot
    """

    def __init__(self, smooth: float = 1.0, skip_bg: bool = True) -> None:
        super().__init__()
        self.smooth  = smooth
        self.skip_bg = skip_bg

    def forward(
        self,
        pred_logits: torch.Tensor,
        target_onehot: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters:
            pred_logits   : (B, C, H, W, D) raw model output (before softmax).
            target_onehot : (B, C, H, W, D) float one-hot ground truth.

        Returns:
            scalar Dice loss in [0, 1].
        """
        pred_probs = torch.softmax(pred_logits, dim=1)          # (B, C, H, W, D)

        # Flatten spatial dims for dot-product computation
        B, C = pred_probs.shape[:2]
        pred_flat   = pred_probs.view(B, C, -1)                 # (B, C, N)
        target_flat = target_onehot.view(B, C, -1)              # (B, C, N)

        intersection = (pred_flat * target_flat).sum(dim=-1)    # (B, C)
        cardinality  = pred_flat.sum(dim=-1) + target_flat.sum(dim=-1)  # (B, C)

        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        start = 1 if self.skip_bg else 0
        return 1.0 - dice_per_class[:, start:].mean()


def combined_loss(
    pred_logits: torch.Tensor,
    target_onehot: torch.Tensor,
    target_label: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    ratio: float = 0.5,
    dice_smooth: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Combined Dice + Cross-Entropy loss.

    total = ratio * dice_loss + (1 - ratio) * ce_loss

    Parameters:
        pred_logits   : (B, C, H, W, D) raw model output.
        target_onehot : (B, C, H, W, D) float one-hot ground truth (for Dice).
        target_label  : (B, H, W, D)    long integer labels (for CE).
        class_weights : (C,) optional tensor on the correct device.
                        Inverse class frequency weights to up-weight rare classes.
        ratio         : weight for Dice loss; 1-ratio for CE loss.
        dice_smooth   : smoothing term for DiceLoss.

    Returns:
        (total_loss, dice_loss, ce_loss) all scalar tensors.

    Example:
        total, dl, ce = combined_loss(pred, onehot, labels,
                                       class_weights=weights.to(device))
        total.backward()
    """
    dice_fn   = DiceLoss(smooth=dice_smooth, skip_bg=True)
    dice_loss = dice_fn(pred_logits, target_onehot)

    ce_loss = F.cross_entropy(pred_logits, target_label, weight=class_weights)

    total = ratio * dice_loss + (1.0 - ratio) * ce_loss
    return total, dice_loss, ce_loss


def compute_class_weights(
    patient_dirs: list,
    sample_n: int = 5,
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights from a sample of patients.

    Uses the raw segmentation masks and applies LABEL_REMAP internally.
    Background weight is capped at 0.1 so it doesn't dominate.

    Parameters:
        patient_dirs : list of Path objects pointing to patient folders.
        sample_n     : number of patients to sample for frequency estimation.

    Returns:
        weights : float32 tensor of shape (NUM_CLASSES,).

    Example:
        weights = compute_class_weights(train_dirs, sample_n=5)
        # Pass to combined_loss as class_weights=weights.to(device)
    """
    import numpy as np
    from pathlib import Path
    from config import LABEL_REMAP, NUM_CLASSES
    from preprocessing.loader import load_patient

    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    n      = min(sample_n, len(patient_dirs))

    for pid_dir in patient_dirs[:n]:
        _, seg = load_patient(Path(pid_dir))
        for raw_lbl, new_lbl in LABEL_REMAP.items():
            counts[new_lbl] += float((seg == raw_lbl).sum())

    # Inverse-frequency, normalised so weights sum to NUM_CLASSES
    total  = counts.sum()
    freq   = counts / (total + 1e-8)
    weights = 1.0 / (freq + 1e-8)

    # Cap background weight to avoid over-penalising background errors
    weights[0] = min(weights[0], weights[1:].min() * 0.5)

    weights = weights / weights.sum() * NUM_CLASSES   # normalise
    return torch.tensor(weights, dtype=torch.float32)
