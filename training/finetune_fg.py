"""
finetune_fg.py: fine-tune the baseline 3D U-Net with tumour-focused patch sampling.

The original baseline drew 64^3 patches uniformly at random, so most patches
held no tumour, and used heavily weighted cross-entropy to compensate. That
weighting pushed the network to over-call edema far from the real tumour.

This script starts from the trained checkpoint and continues training with
the nnU-Net recipe adapted to a 4 GB GPU:

* fg_prob of patches are centred on a random tumour voxel (class chosen
  uniformly among the classes present), the rest are uniform random crops
* unweighted cross-entropy + soft Dice (background excluded)
* random flips on all three axes, per-channel intensity scale and shift
* mixed precision, AdamW, cosine learning-rate decay
* model selection on full-volume sliding-window Dice over validation patients
  (not on a single centre patch, which is what the original run reported)

The train/validation split is the original one: first 350 patients sorted by
name, the first 70 for validation and the remaining 280 for training.

Usage:
    python -m training.cache --out <cache> --n 350
    python -m training.finetune_fg --cache <cache> --epochs 40
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from evaluation.metrics import compute_metrics
from models.losses import DiceLoss
from models.sliding_window import filter_tumour_components, sliding_window_predict
from models.unet3d import UNet3D
from preprocessing.loader import list_patient_dirs
from training.trainer import Trainer

N_TRAIN_POOL = 350
N_VAL = 70


class PatchSampler:
    """Draws (image, label) patch batches from the cache with foreground oversampling."""

    def __init__(self, cache: Path, pids: list[str], patch: tuple[int, int, int],
                 fg_prob: float, rng: np.random.Generator) -> None:
        self.cache, self.pids, self.patch, self.fg_prob, self.rng = cache, pids, patch, fg_prob, rng
        self.fg = {}
        for pid in pids:
            with np.load(cache / f"{pid}_fg.npz") as z:
                self.fg[pid] = {k: z[k] for k in z.files if len(z[k])}

    def _load(self, pid: str):
        img = np.load(self.cache / f"{pid}_img.npy", mmap_mode="r")
        seg = np.load(self.cache / f"{pid}_seg.npy", mmap_mode="r")
        return img, seg

    def sample(self, pid: str):
        img, seg = self._load(pid)
        shape = np.array(seg.shape)
        p = np.array(self.patch)
        fg = self.fg[pid]
        if fg and self.rng.random() < self.fg_prob:
            pts = fg[self.rng.choice(sorted(fg))]
            centre = pts[self.rng.integers(len(pts))].astype(int)
            start = centre - p // 2 + self.rng.integers(-p // 4, p // 4 + 1, size=3)
        else:
            start = np.array([self.rng.integers(0, max(1, s - q + 1)) for s, q in zip(shape, p)])
        start = np.clip(start, 0, np.maximum(shape - p, 0))
        sl = tuple(slice(a, a + q) for a, q in zip(start, p))
        x = np.asarray(img[(slice(None),) + sl], dtype=np.float32)
        y = np.asarray(seg[sl], dtype=np.int64)

        # Pad when the cropped brain is smaller than the patch along an axis
        pad = [(0, q - s) for s, q in zip(y.shape, p)]
        if any(b for _, b in pad):
            bg = img.reshape(img.shape[0], -1).min(axis=1).astype(np.float32)
            x = np.stack([np.pad(x[c], pad, constant_values=bg[c]) for c in range(x.shape[0])])
            y = np.pad(y, pad, constant_values=0)

        for ax in range(3):
            if self.rng.random() < 0.5:
                x = np.flip(x, axis=ax + 1)
                y = np.flip(y, axis=ax)
        scale = self.rng.uniform(0.9, 1.1, size=(x.shape[0], 1, 1, 1)).astype(np.float32)
        shift = self.rng.uniform(-0.1, 0.1, size=(x.shape[0], 1, 1, 1)).astype(np.float32)
        x = x * scale + shift
        return np.ascontiguousarray(x), np.ascontiguousarray(y)


def evaluate(model, val_dirs, device) -> dict:
    from preprocessing.pipeline import preprocess_patient

    model.eval()
    scores = []
    for d in val_dirs:
        r = preprocess_patient(d, augment=False)
        pred = filter_tumour_components(
            sliding_window_predict(model, r["images"], device, config.PATCH_SIZE)
        )
        scores.append(compute_metrics(pred, r["seg_remapped"]))
    mean = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
    mean["mean_dice"] = float(np.mean([mean["WT_dice"], mean["TC_dice"], mean["ET_dice"]]))
    return mean


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--init", default=str(config.ORIGINAL_BASELINE_CHECKPOINT),
                    help="Checkpoint to start from (default: the original 150-epoch weights)")
    ap.add_argument("--out", default=str(config.PROJECT_ROOT / "checkpoints" / "baseline_unet_fg"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patches-per-patient", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fg-prob", type=float, default=0.5)
    ap.add_argument("--val-every", type=int, default=4)
    ap.add_argument("--val-n", type=int, default=20, help="Validation patients used for model selection")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(out / "finetune.log"), logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger("finetune")

    torch.manual_seed(config.RANDOM_SEED)
    rng = np.random.default_rng(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dirs = list_patient_dirs(config.DATA_ROOT, subset=None)[:N_TRAIN_POOL]
    val_dirs = dirs[:N_VAL][: args.val_n]
    train_pids = [d.name for d in dirs[N_VAL:]]
    sampler = PatchSampler(Path(args.cache), train_pids, config.PATCH_SIZE, args.fg_prob, rng)

    model = UNet3D(in_channels=config.NUM_MODALITIES, num_classes=config.NUM_CLASSES,
                   base_channels=config.UNET_BASE_CHANNELS)
    model = Trainer.load_model_from_checkpoint(Path(args.init), model, device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_pids) * args.patches_per_patient / args.batch)
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: max(0.01, 0.5 * (1 + math.cos(math.pi * s / total_steps))))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    dice_fn = DiceLoss(smooth=1.0, skip_bg=True)

    log.info("train patients %d, val patients %d, %d steps/epoch, fg_prob %.2f",
             len(train_pids), len(val_dirs), steps_per_epoch, args.fg_prob)
    best = evaluate(model, val_dirs, device)
    log.info("epoch 0 (initial checkpoint) val %s", json.dumps({k: round(v, 4) for k, v in best.items()}))
    best_score, history = best["mean_dice"], [{"epoch": 0, **best}]

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        order = rng.permutation(np.repeat(train_pids, args.patches_per_patient))
        for i in range(0, len(order), args.batch):
            xs, ys = zip(*(sampler.sample(pid) for pid in order[i:i + args.batch]))
            x = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
            y = torch.from_numpy(np.stack(ys)).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            logits = logits.float()
            onehot = F.one_hot(y, config.NUM_CLASSES).permute(0, 4, 1, 2, 3).float()
            loss = 0.5 * dice_fn(logits, onehot) + 0.5 * F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        log.info("epoch %03d loss %.4f lr %.2e [%ds]", epoch, np.mean(losses),
                 sched.get_last_lr()[0], time.time() - t0)

        if epoch % args.val_every == 0 or epoch == args.epochs:
            m = evaluate(model, val_dirs, device)
            history.append({"epoch": epoch, **m})
            log.info("epoch %03d val %s", epoch, json.dumps({k: round(v, 4) for k, v in m.items()}))
            if m["mean_dice"] > best_score:
                best_score = m["mean_dice"]
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                            "val_dice": best_score, "val_metrics": m, "args": vars(args)},
                           out / "best_model.pth")
                log.info("saved new best (mean val Dice %.4f)", best_score)
        (out / "history.json").write_text(json.dumps(history, indent=1))

    log.info("done. best mean val Dice %.4f", best_score)
    return 0


if __name__ == "__main__":
    sys.exit(main())
