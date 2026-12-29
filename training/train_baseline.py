"""
train_baseline.py: CLI entry point for training the baseline 3D U-Net.

The notebook (03_baseline_unet_training.ipynb) calls run_training() directly
rather than via argparse, so Kaggle notebooks bypass the CLI layer.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_proj = Path(__file__).resolve().parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

import config
from preprocessing.loader import list_patient_dirs
from models.unet3d import UNet3D
from models.losses import compute_class_weights
from training.dataset import BraTSDataset, BraTSValDataset
from training.trainer import Trainer


def _set_seed(seed: int = config.RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_training(
    subset: int | None = config.SUBSET,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    patch_size: tuple = config.PATCH_SIZE,
    use_class_weights: bool = True,
    cache_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
    resume: bool = False,
) -> dict:
    """
    Build model, datasets, and trainer, then run training.

    Callable from the CLI (via main()) or directly from a notebook.

    Parameters:
        subset            : number of patients to use (None = all).
        epochs            : number of training epochs.
        batch_size        : DataLoader batch size.
        lr                : initial learning rate.
        weight_decay      : AdamW L2 regularisation.
        patch_size        : 3-tuple spatial crop size.
        use_class_weights : compute and apply inverse-frequency CE weights.
        cache_dir         : optional path to pre-cached .npz files.
        checkpoint_dir    : where to save best_model.pth.
        resume            : if True, load existing checkpoint before training.

    Returns:
        history dict from Trainer.fit()

    Example:
        history = run_training(subset=20, epochs=5, batch_size=1)
    """
    _set_seed()

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
        print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Data split ────────────────────────────────────────────────────────────
    all_dirs = list_patient_dirs(config.DATA_ROOT, subset=subset)
    n_val    = max(1, int(len(all_dirs) * config.VAL_SPLIT))
    train_dirs = all_dirs[n_val:]
    val_dirs   = all_dirs[:n_val]

    print(f"\nDataset split : {len(train_dirs)} train / {len(val_dirs)} val")
    print(f"Patch size    : {patch_size}")

    # ── Datasets & DataLoaders ────────────────────────────────────────────────
    train_ds = BraTSDataset(
        train_dirs, patch_size=patch_size, augment=True, cache_dir=cache_dir
    )
    val_ds = BraTSValDataset(
        val_dirs, patch_size=patch_size, augment=False, cache_dir=cache_dir
    )

    # num_workers=0: required on Windows; persistent_workers unnecessary at batch=1
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)

    # ── Class weights ─────────────────────────────────────────────────────────
    class_weights = None
    if use_class_weights:
        print("\nComputing class weights from training data sample...")
        class_weights = compute_class_weights(train_dirs, sample_n=5)
        print(f"Class weights : {class_weights.numpy().round(3)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = UNet3D(
        in_channels=config.NUM_MODALITIES,
        num_classes=config.NUM_CLASSES,
        base_channels=config.UNET_BASE_CHANNELS,
    )
    print(f"\nModel params  : {model.count_parameters():,}")

    # ── Checkpoint dir ────────────────────────────────────────────────────────
    if checkpoint_dir is None:
        checkpoint_dir = config.OUTPUT_DIR / "baseline_unet"
    checkpoint_dir = Path(checkpoint_dir)

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=checkpoint_dir,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        class_weights=class_weights,
    )

    if resume:
        ckpt_path = checkpoint_dir / "best_model.pth"
        if ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            trainer.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            trainer.best_val_dice = ckpt["val_dice"]
            trainer.start_epoch   = ckpt["epoch"]
            trainer.history       = ckpt.get("history", trainer.history)
            print(f"\nResuming from epoch {trainer.start_epoch} "
                  f"(best val Dice = {trainer.best_val_dice:.4f})")
        else:
            print(f"\nNo checkpoint at {ckpt_path}; starting from scratch.")

    history = trainer.fit()
    return history


# ── CLI ────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the baseline 3D U-Net on BraTS 2021.")
    p.add_argument("--subset",       type=int,   default=config.SUBSET,
                   help=f"Patients to use (default: {config.SUBSET}; 0=all)")
    p.add_argument("--epochs",       type=int,   default=config.EPOCHS,
                   help=f"Training epochs (default: {config.EPOCHS})")
    p.add_argument("--batch_size",   type=int,   default=config.BATCH_SIZE,
                   help=f"Batch size (default: {config.BATCH_SIZE})")
    p.add_argument("--lr",           type=float, default=config.LEARNING_RATE,
                   help=f"Learning rate (default: {config.LEARNING_RATE})")
    p.add_argument("--cache_dir",    type=str,   default=None,
                   help="Path to pre-cached .npz files from preprocessing.pipeline")
    p.add_argument("--checkpoint_dir", type=str, default=None,
                   help="Override checkpoint output directory")
    p.add_argument("--use_class_weights", action="store_true", default=True,
                   help="Compute and apply class weights for CE loss (default: on)")
    p.add_argument("--no_class_weights",  action="store_false",
                   dest="use_class_weights",
                   help="Disable class weights")
    p.add_argument("--resume",       action="store_true",
                   help="Resume from existing checkpoint in checkpoint_dir")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    subset = args.subset if args.subset and args.subset > 0 else None

    history = run_training(
        subset            = subset,
        epochs            = args.epochs,
        batch_size        = args.batch_size,
        lr                = args.lr,
        use_class_weights = args.use_class_weights,
        cache_dir         = Path(args.cache_dir) if args.cache_dir else None,
        checkpoint_dir    = Path(args.checkpoint_dir) if args.checkpoint_dir else None,
        resume            = args.resume,
    )

    best_val = max(history["val_dice"]) if history["val_dice"] else 0.0
    print(f"\nBest validation Dice: {best_val:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
