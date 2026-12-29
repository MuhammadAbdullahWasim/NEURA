"""
trainer.py: training loop, checkpointing, and metric tracking for the baseline U-Net.

The Trainer class wraps:
    - One training epoch (forward + backward over a DataLoader)
    - One validation epoch (forward only, mean Dice over tumour classes)
    - Checkpoint save/load (best model by validation Dice)
    - Logging to console and file

Dice metric used for checkpointing:
    Mean soft-Dice over classes 1, 2, 3 (NCR, ED, ET) on validation patches.
    Background (class 0) is excluded to focus on tumour coverage.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

# Project root on sys.path so config is importable when run directly
_proj = Path(__file__).resolve().parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

from config import LOG_DIR, DICE_CE_RATIO
from models.losses import combined_loss


def _remap_checkpoint_keys(state_dict: dict) -> dict:
    """
    Translate Kaggle-notebook checkpoint keys to current model attribute names.

    Kaggle self-contained UNet3D used shorter names:
        e1/e2/e3/e4  → enc1/enc2/enc3/enc4
        bn           → bottleneck
        d1/d2/d3/d4  → dec1/dec2/dec3/dec4
        .b.          → .block.   (ConvBlock's Sequential attribute)
        out          → out_conv
    """
    prefix_map = {
        "e1.": "enc1.", "e2.": "enc2.", "e3.": "enc3.", "e4.": "enc4.",
        "bn.": "bottleneck.",
        "d4.": "dec4.", "d3.": "dec3.", "d2.": "dec2.", "d1.": "dec1.",
        "out.": "out_conv.",
    }
    new_sd = {}
    for k, v in state_dict.items():
        new_k = k
        for old_pfx, new_pfx in prefix_map.items():
            if new_k.startswith(old_pfx):
                new_k = new_pfx + new_k[len(old_pfx):]
                break
        new_k = new_k.replace(".b.", ".block.")
        new_sd[new_k] = v
    return new_sd


# ── Logger ────────────────────────────────────────────────────────────────────

def _build_logger(log_dir: Path, name: str = "trainer") -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s",
                             datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_dir / "baseline_training.log", encoding="utf-8")
    ch = logging.StreamHandler(sys.stdout)
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ── Metric helpers ────────────────────────────────────────────────────────────

def _mean_dice_from_logits(
    pred_logits: torch.Tensor,
    seg_onehot: torch.Tensor,
    skip_bg: bool = True,
    smooth: float = 1e-6,
) -> float:
    """
    Compute mean soft-Dice from raw logits vs one-hot ground truth.

    Returns a single scalar (Python float) averaged over tumour classes.

    Parameters:
        pred_logits : (B, C, H, W, D) raw model output.
        seg_onehot  : (B, C, H, W, D) float one-hot ground truth.
        skip_bg     : if True, exclude class-0 from the mean.
        smooth      : numerical stability term.
    """
    pred_probs = torch.softmax(pred_logits, dim=1)
    B, C       = pred_probs.shape[:2]
    pred_flat  = pred_probs.view(B, C, -1)
    gt_flat    = seg_onehot.view(B, C, -1)

    inter = (pred_flat * gt_flat).sum(dim=-1)       # (B, C)
    union = pred_flat.sum(dim=-1) + gt_flat.sum(dim=-1)
    dice  = (2 * inter + smooth) / (union + smooth)  # (B, C)

    start = 1 if skip_bg else 0
    return float(dice[:, start:].mean().item())


# ── Trainer ────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Manages training, validation, checkpointing and logging for UNet3D.

    Parameters:
        model          : the UNet3D model (already moved to device if needed).
        train_loader   : DataLoader for training set.
        val_loader     : DataLoader for validation set.
        device         : torch.device to use ('cuda' or 'cpu').
        checkpoint_dir : where to write best_model.pth.
        epochs         : total training epochs.
        lr             : initial learning rate for AdamW.
        weight_decay   : L2 regularisation for AdamW.
        dice_ce_ratio  : weight for Dice loss in combined_loss.
        class_weights  : optional (NUM_CLASSES,) tensor for CE loss weighting.

    Example:
        trainer = Trainer(model, train_loader, val_loader,
                          device=torch.device('cuda'),
                          checkpoint_dir=config.OUTPUT_DIR / 'baseline_unet')
        history = trainer.fit()
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        checkpoint_dir: Path,
        epochs: int = 50,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        dice_ce_ratio: float = DICE_CE_RATIO,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        self.model          = model.to(device)
        self.train_loader   = train_loader
        self.val_loader     = val_loader
        self.device         = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.epochs         = epochs
        self.dice_ce_ratio  = dice_ce_ratio
        self.class_weights  = class_weights.to(device) if class_weights is not None else None

        self.optimizer = AdamW(model.parameters(), lr=lr,
                                weight_decay=weight_decay)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs,
                                            eta_min=lr * 0.01)

        self.best_val_dice = 0.0
        self.start_epoch   = 0
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_dice_loss": [], "train_ce_loss": [],
            "val_dice": [],
        }

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.logger = _build_logger(LOG_DIR, name="baseline.trainer")

    # ── Public API ─────────────────────────────────────────────────────────────

    def fit(self) -> Dict[str, List[float]]:
        """
        Run the full training loop for self.epochs epochs.

        Returns:
            history dict with lists: train_loss, train_dice_loss, train_ce_loss, val_dice.
        """
        self.logger.info("=" * 65)
        self.logger.info("Baseline 3D U-Net Training")
        params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"  Model params  : {params:,}")
        self.logger.info(f"  Device        : {self.device}")
        self.logger.info(f"  Epochs        : {self.epochs}")
        self.logger.info(f"  Train batches : {len(self.train_loader)}")
        self.logger.info(f"  Val batches   : {len(self.val_loader)}")
        self.logger.info(f"  Checkpoint    : {self.checkpoint_dir / 'best_model.pth'}")
        self.logger.info("=" * 65)

        for epoch in range(self.start_epoch, self.epochs):
            t0 = time.time()

            train_loss, dl, ce = self._train_epoch(epoch)
            val_dice            = self._val_epoch(epoch)
            self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["train_dice_loss"].append(dl)
            self.history["train_ce_loss"].append(ce)
            self.history["val_dice"].append(val_dice)

            elapsed = time.time() - t0
            self.logger.info(
                f"Epoch {epoch + 1:03d}/{self.epochs}  "
                f"train_loss={train_loss:.4f}  "
                f"dice_loss={dl:.4f}  "
                f"ce_loss={ce:.4f}  "
                f"val_dice={val_dice:.4f}  "
                f"lr={self.scheduler.get_last_lr()[0]:.2e}  "
                f"[{elapsed:.0f}s]"
            )

            if val_dice > self.best_val_dice:
                self.best_val_dice = val_dice
                self._save_checkpoint(epoch, val_dice)
                self.logger.info(
                    f"  *** New best val Dice = {val_dice:.4f}  "
                    f"checkpoint saved ***"
                )

        self.logger.info(f"Training complete. Best val Dice = {self.best_val_dice:.4f}")
        return self.history

    def load_best_checkpoint(self) -> None:
        """Load the best checkpoint saved during fit()."""
        ckpt_path = self.checkpoint_dir / "best_model.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"No checkpoint found at {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.logger.info(
            f"Loaded checkpoint from epoch {ckpt['epoch']} "
            f"(val_dice={ckpt['val_dice']:.4f})"
        )

    # ── Private: epoch loops ───────────────────────────────────────────────────

    def _train_epoch(self, epoch: int):
        """One full pass over the training DataLoader."""
        self.model.train()
        losses, dice_losses, ce_losses = [], [], []

        try:
            from tqdm import tqdm
            iterator = tqdm(self.train_loader, desc=f"Train E{epoch+1:03d}",
                            leave=False, unit="batch")
        except ImportError:
            iterator = self.train_loader

        for images, seg_label, seg_onehot in iterator:
            images     = images.to(self.device)
            seg_label  = seg_label.to(self.device)
            seg_onehot = seg_onehot.to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(images)

            loss, dl, ce = combined_loss(
                pred, seg_onehot, seg_label,
                class_weights=self.class_weights,
                ratio=self.dice_ce_ratio,
            )
            loss.backward()
            self.optimizer.step()

            losses.append(loss.item())
            dice_losses.append(dl.item())
            ce_losses.append(ce.item())

        return (float(np.mean(losses)),
                float(np.mean(dice_losses)),
                float(np.mean(ce_losses)))

    def _val_epoch(self, epoch: int) -> float:
        """One full pass over the validation DataLoader, returns mean Dice."""
        self.model.eval()
        dice_scores = []

        try:
            from tqdm import tqdm
            iterator = tqdm(self.val_loader, desc=f"Val   E{epoch+1:03d}",
                            leave=False, unit="batch")
        except ImportError:
            iterator = self.val_loader

        with torch.no_grad():
            for images, _seg_label, seg_onehot in iterator:
                images     = images.to(self.device)
                seg_onehot = seg_onehot.to(self.device)
                pred       = self.model(images)
                dice_scores.append(_mean_dice_from_logits(pred, seg_onehot))

        return float(np.mean(dice_scores)) if dice_scores else 0.0

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, val_dice: float) -> None:
        ckpt = {
            "epoch":             epoch + 1,
            "val_dice":          val_dice,
            "model_state_dict":  self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "history":           self.history,
        }
        torch.save(ckpt, str(self.checkpoint_dir / "best_model.pth"))

    @classmethod
    def load_model_from_checkpoint(
        cls,
        ckpt_path: Path,
        model: nn.Module,
        device: torch.device,
    ) -> nn.Module:
        """
        Class-method convenience loader for model weights only.

        Parameters:
            ckpt_path : path to best_model.pth
            model     : an unloaded UNet3D instance (correct architecture).
            device    : torch device to map tensors to.

        Returns:
            model with loaded weights, set to eval mode.

        Example:
            model = UNet3D()
            model = Trainer.load_model_from_checkpoint(ckpt, model, device)
        """
        # Load on the CPU first so GPU-saved checkpoints open on CPU-only machines
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"]
        if any(k.startswith("e1.") for k in state_dict):
            state_dict = _remap_checkpoint_keys(state_dict)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model
