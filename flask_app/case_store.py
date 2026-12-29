"""
case_store.py: per-case files on disk for the 3D viewer and downloads.

Each upload gets a folder under config.RESULTS_DIR/<upload_id>/:

    inputs/<pid>_{flair,t1,t1ce,t2}.nii.gz   the scans, renamed consistently
    inputs/<pid>_seg.nii.gz                  ground truth, when provided
    view/{flair,t1,t1ce,t2,gt}.nii.gz        same files under fixed names for the viewer
    view/pred_<model>.nii.gz                 predicted masks (int16, scan affine)

Keeping the files lets results, the viewer and NIfTI downloads survive a
server restart. The admin panel's delete button removes the folder.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import numpy as np

import config

VIEW_NAMES = ("flair", "t1", "t1ce", "t2", "gt",
              "pred_baseline", "pred_nnunet")


def case_dir(upload_id: int) -> Path:
    return Path(config.RESULTS_DIR) / str(upload_id)


def inputs_dir(upload_id: int) -> Path:
    return case_dir(upload_id) / "inputs"


def view_path(upload_id: int, name: str) -> Path:
    if name not in VIEW_NAMES:
        raise ValueError(f"Unknown view file: {name}")
    return case_dir(upload_id) / "view" / f"{name}.nii.gz"


def store_inputs(upload_id: int, src_dir: Path, patient_id: str) -> Path:
    """Copy one patient's scans (and ground truth, if present) into the case folder."""
    dst = inputs_dir(upload_id)
    dst.mkdir(parents=True, exist_ok=True)
    view = case_dir(upload_id) / "view"
    view.mkdir(parents=True, exist_ok=True)
    for suffix, view_name in (("flair", "flair"), ("t1", "t1"), ("t1ce", "t1ce"),
                              ("t2", "t2"), ("seg", "gt")):
        src = Path(src_dir) / f"{patient_id}_{suffix}.nii.gz"
        if src.exists():
            shutil.copyfile(src, dst / src.name)
            shutil.copyfile(src, view / f"{view_name}.nii.gz")
    return dst


def save_mask(upload_id: int, model: str, mask: Optional[np.ndarray],
              affine: Optional[np.ndarray] = None) -> Optional[Path]:
    """Write a predicted label map next to the scans, in the scans' own space."""
    if mask is None:
        return None
    import nibabel as nib

    out = view_path(upload_id, f"pred_{model}")
    out.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(mask).astype(np.int16),
                          affine if affine is not None else np.eye(4))
    img.header.set_intent("label")
    nib.save(img, str(out))
    return out


def load_mask(upload_id: int, model: str) -> Optional[np.ndarray]:
    p = view_path(upload_id, f"pred_{model}")
    if not p.exists():
        return None
    import nibabel as nib
    return np.asanyarray(nib.load(str(p)).dataobj).astype(np.int32)


LABEL_RGB = {1: (33, 150, 243), 2: (76, 175, 80), 3: (244, 67, 54)}


def thumbnail_path(upload_id: int) -> Path:
    return case_dir(upload_id) / "view" / "thumb.png"


def make_thumbnail(upload_id: int, size: int = 360) -> Optional[Path]:
    """
    Axial FLAIR slice through the largest tumour cross-section with the
    prediction blended on top, cropped to the brain. Used in case lists.
    """
    import nibabel as nib
    from PIL import Image

    flair_p = view_path(upload_id, "flair")
    mask = None
    for model in ("nnunet", "baseline"):
        mask = load_mask(upload_id, model)
        if mask is not None:
            break
    if not flair_p.exists() or mask is None:
        return None
    flair = np.asanyarray(nib.load(str(flair_p)).dataobj).astype(np.float32)
    z = int(np.argmax((mask > 0).sum(axis=(0, 1)))) if (mask > 0).any() else flair.shape[2] // 2
    sl, lab = flair[:, :, z], mask[:, :, z]
    brain = sl > 0
    if brain.any():
        lo, hi = np.percentile(sl[brain], (1, 99.5))
    else:
        lo, hi = 0.0, 1.0
    g = np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    rgb = np.repeat(g[..., None], 3, axis=2)
    for k, c in LABEL_RGB.items():
        m = lab == k
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(c, np.float32)
    # Crop to the brain with a margin, then orient like the viewer (front of the head up, left on the left)
    if brain.any():
        ij = np.argwhere(brain)
        (i0, j0), (i1, j1) = ij.min(0), ij.max(0) + 1
        pad = 6
        rgb = rgb[max(i0 - pad, 0):i1 + pad, max(j0 - pad, 0):j1 + pad]
    rgb = rgb.transpose(1, 0, 2)[:, ::-1].astype(np.uint8)
    img = Image.fromarray(np.ascontiguousarray(rgb))
    scale = (size - 16) / max(img.width, img.height)
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    out = thumbnail_path(upload_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    return out


def available(upload_id: int) -> dict:
    """Which viewer files exist for this case."""
    return {name: view_path(upload_id, name).exists() for name in VIEW_NAMES}


def delete_case(upload_id: int) -> None:
    shutil.rmtree(case_dir(upload_id), ignore_errors=True)
