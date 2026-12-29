"""
cache.py: preprocess BraTS patients once and store them as uncompressed arrays.

Reading five .nii.gz files and z-scoring them costs about 1.5 s per patient,
which made a local epoch over 280 patients take about 9 minutes. The cache
stores each patient cropped to the brain bounding box:

    <cache>/<pid>_img.npy   float16 (4, h, w, d), brain-masked z-score
    <cache>/<pid>_seg.npy   uint8   (h, w, d), labels {0,1,2,3}
    <cache>/<pid>_fg.npz    int16 voxel coordinates per tumour class, used to
                            centre patches on tumour (foreground oversampling)

Usage:
    python -m training.cache --out D:/cache/brats --n 350
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from models.sliding_window import brain_mask_from_normalised
from preprocessing.loader import list_patient_dirs
from preprocessing.pipeline import preprocess_patient

MAX_FG_POINTS = 20000


def cache_patient(patient_dir: Path, out_dir: Path, rng: np.random.Generator) -> None:
    pid = patient_dir.name
    if (out_dir / f"{pid}_fg.npz").exists():
        return
    r = preprocess_patient(patient_dir, augment=False)
    img, seg = r["images"], r["seg_remapped"].astype(np.uint8)

    brain = brain_mask_from_normalised(img)
    idx = np.argwhere(brain)
    lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    img_c = img[(slice(None),) + sl].astype(np.float16)
    seg_c = seg[sl]

    fg = {}
    for c in (1, 2, 3):
        pts = np.argwhere(seg_c == c)
        if len(pts) > MAX_FG_POINTS:
            pts = pts[rng.choice(len(pts), MAX_FG_POINTS, replace=False)]
        fg[f"c{c}"] = pts.astype(np.int16)

    np.save(out_dir / f"{pid}_img.npy", img_c)
    np.save(out_dir / f"{pid}_seg.npy", seg_c)
    np.savez(out_dir / f"{pid}_fg.npz", **fg)


def main() -> int:
    p = argparse.ArgumentParser(description="Build the preprocessed training cache.")
    p.add_argument("--out", required=True, help="Cache directory")
    p.add_argument("--n", type=int, default=350, help="First N patients (sorted) to cache")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = list_patient_dirs(config.DATA_ROOT, subset=None)[: args.n]
    rng = np.random.default_rng(config.RANDOM_SEED)
    for i, d in enumerate(dirs, 1):
        cache_patient(d, out, rng)
        if i % 25 == 0 or i == len(dirs):
            print(f"cached {i}/{len(dirs)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
