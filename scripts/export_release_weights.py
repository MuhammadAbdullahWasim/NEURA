"""
export_release_weights.py: build the files attached to a GitHub release.

Training checkpoints carry optimizer and scheduler state, which inference does
not need. This writes weights-only copies plus a SHA256SUMS file to
release/, ready to upload with:

    gh release create v1.0 release/* --title "NEURA v1.0 weights"

Usage:
    python scripts/export_release_weights.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

OUT = ROOT / "release"

SOURCES = {
    "baseline_unet.pth": ROOT / "checkpoints" / "baseline_unet" / "best_model.pth",
    "baseline_unet_fg.pth": ROOT / "checkpoints" / "baseline_unet_fg" / "best_model.pth",
    "nnunet_3d_fullres_fold0.pth": config.NNUNET_3D_CHECKPOINT,
}


def _slim(src: Path, dst: Path) -> None:
    ckpt = torch.load(str(src), map_location="cpu", weights_only=False)
    if "network_weights" in ckpt:
        # nnU-Net: its predictor reads these keys, so keep them and drop the optimizer
        keep = ("network_weights", "init_args", "trainer_name", "inference_allowed_mirroring_axes")
        slim = {k: ckpt[k] for k in keep if k in ckpt}
    else:
        slim = {k: ckpt[k] for k in ("model_state_dict", "epoch", "val_dice", "val_metrics") if k in ckpt}
    torch.save(slim, str(dst))


def main() -> int:
    OUT.mkdir(exist_ok=True)
    lines = []
    for name, src in SOURCES.items():
        if not src.exists():
            print(f"skip {name}: {src} not found")
            continue
        dst = OUT / name
        _slim(src, dst)
        digest = hashlib.sha256(dst.read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
        print(f"{name}: {dst.stat().st_size / 1e6:.1f} MB")
    (OUT / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
