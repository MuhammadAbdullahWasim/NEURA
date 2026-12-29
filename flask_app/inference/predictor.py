"""
predictor.py: inference layer for the BraTS Flask web app.

Loads the baseline U-Net or nnU-Net checkpoint and runs inference on uploaded NIfTI files.
The ground-truth panel is included only when a *_seg.nii.gz file is present in upload_dir;
otherwise the third panel renders an empty black image.

Public API
----------
run_inference(upload_dir, patient_id, ...) -> dict
    Loads 4 .nii.gz modality files, runs preprocessing and model inference,
    returns metrics and base64-encoded PNG strings for the results page.

run_comparison_inference(upload_dir, patient_id, ...) -> dict
    Runs both models on the same input and returns side-by-side outputs.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

_proj = Path(__file__).resolve().parent.parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

import config
from evaluation.visualizer import volume_to_b64_png, seg_volume_to_b64_png, overlay_to_b64_png, multiview_overlay_to_b64_png, comparison_overview_to_b64_png, comparison_multiview_to_b64_png
from evaluation.metrics import compute_metrics
from preprocessing.normalizer import zscore_normalize
from preprocessing.encoder import remap_labels

logger = logging.getLogger("predictor")

ProgressFn = Optional[Callable[[str, float], None]]


def _nnunet_stage(device: torch.device) -> str:
    if device.type == "cuda":
        return "Segmenting with nnU-Net (about 20 seconds)"
    return "Segmenting with nnU-Net (about a minute without a GPU)"


def _report(progress: ProgressFn, stage: str, fraction: float) -> None:
    """Send a stage name and completion fraction (0 to 1) to the job runner."""
    if progress is not None:
        progress(stage, fraction)

# ── Lazy model caches ─────────────────────────────────────────────────────────
_model_cache: dict = {}          # key: checkpoint path → UNet3D
_nnunet_cache: dict = {}         # key: checkpoint dir  → nnUNetPredictor


def _get_model(device: torch.device):
    """Load (and cache) the baseline UNet3D checkpoint."""
    from models.unet3d import UNet3D
    from training.trainer import Trainer

    ckpt_path = config.BASELINE_CHECKPOINT
    key       = str(ckpt_path)

    if key not in _model_cache:
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Baseline checkpoint not found: {ckpt_path}\n"
                "Train the model first: python -m training.train_baseline"
            )
        model = UNet3D(
            in_channels=config.NUM_MODALITIES,
            num_classes=config.NUM_CLASSES,
            base_channels=config.UNET_BASE_CHANNELS,
        )
        model = Trainer.load_model_from_checkpoint(ckpt_path, model, device)
        _model_cache[key] = model
        logger.info("Loaded baseline U-Net from %s", ckpt_path)

    return _model_cache[key]


def _apply_numpy_core_shim() -> None:
    """Map numpy._core → numpy.core so NumPy-2.x pickles load on NumPy 1.x."""
    if hasattr(np, '_core'):
        return
    import importlib
    sys.modules['numpy._core'] = np.core
    for _sub in ('multiarray', 'numeric', 'umath', 'fromnumeric',
                 'function_base', 'shape_base', '_multiarray_umath', '_ufunc_config'):
        try:
            sys.modules[f'numpy._core.{_sub}'] = importlib.import_module(f'numpy.core.{_sub}')
        except ImportError:
            pass


def _get_nnunet_predictor(device: torch.device):
    """Load (and cache) the nnUNetPredictor from the best available checkpoint."""
    _apply_numpy_core_shim()
    for variant, ckpt_path in config.NNUNET_CHECKPOINT_PRIORITY:
        if not ckpt_path.exists():
            continue
        ckpt_dir = str(ckpt_path.parent.parent)   # fold_0/../ = trainer folder
        if ckpt_dir not in _nnunet_cache:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
            predictor = nnUNetPredictor(
                tile_step_size=0.5,
                use_gaussian=True,
                use_mirroring=False,      # mirroring doubles inference time; omitted in web app
                perform_everything_on_device=True,
                device=device,
                verbose=False,
            )
            predictor.initialize_from_trained_model_folder(
                ckpt_dir,
                use_folds=(0,),
                checkpoint_name="checkpoint_best.pth",
            )
            _nnunet_cache[ckpt_dir] = (variant, predictor)
            logger.info("Loaded nnU-Net (%s) from %s", variant, ckpt_dir)
        return _nnunet_cache[ckpt_dir]   # (variant_str, nnUNetPredictor)
    raise FileNotFoundError("No nnU-Net checkpoint found. Check NNUNET_CHECKPOINT_PRIORITY.")


# ── Inference pipeline ─────────────────────────────────────────────────────────

def run_inference(
    upload_dir: Path,
    patient_id: str,
    device: Optional[torch.device] = None,
    model_choice: str = "baseline",   # "baseline" | "nnunet"
    progress: ProgressFn = None,
) -> dict:
    """
    Run end-to-end inference on uploaded NIfTI files.

    Expected files in upload_dir:
        {patient_id}_flair.nii.gz
        {patient_id}_t1.nii.gz
        {patient_id}_t1ce.nii.gz
        {patient_id}_t2.nii.gz
        {patient_id}_seg.nii.gz    (optional, for ground truth panel)

    Parameters
    ----------
    upload_dir   : directory containing the uploaded .nii.gz files.
    patient_id   : patient prefix (e.g. 'BraTS2021_00000').
    device       : torch device; autodetected if None.
    model_choice : 'baseline' uses the 3D U-Net (sliding window, ~10 s on a 4 GB GPU).
                   'nnunet' uses the nnUNetPredictor sliding-window (slow, 1–3 min).

    Returns
    -------
    dict with keys:
        'mri_b64'    : base64 PNG of FLAIR axial slice.
        'pred_b64'   : base64 PNG of predicted segmentation.
        'gt_b64'     : base64 PNG of ground truth (or empty black image).
        'has_gt'     : bool, whether ground truth was available.
        'metrics'    : dict of Dice/IoU per region (empty if no GT).
        'model_name' : str, name of the model used.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")

    upload_dir = Path(upload_dir)

    # ── Load modalities ──────────────────────────────────────────────────────
    modality_paths = {
        "flair": upload_dir / f"{patient_id}_flair.nii.gz",
        "t1":    upload_dir / f"{patient_id}_t1.nii.gz",
        "t1ce":  upload_dir / f"{patient_id}_t1ce.nii.gz",
        "t2":    upload_dir / f"{patient_id}_t2.nii.gz",
    }
    for name, p in modality_paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing modality file: {p}")

    _report(progress, "Loading the four MRI scans", 0.05)
    import nibabel as nib
    volumes = []
    for mod in config.MODALITIES:
        nii  = nib.load(str(modality_paths[mod]))
        data = np.asanyarray(nii.dataobj).astype(np.float32)
        volumes.append(data)
    affine = nib.load(str(modality_paths["flair"])).affine
    images_raw = np.stack(volumes, axis=0)  # (4, H, W, D)

    # Baseline requires normalised input; nnU-Net normalises internally
    images = zscore_normalize(images_raw)   # z-score per channel, brain-masked
    _, H, W, D = images.shape

    # ── Model inference ───────────────────────────────────────────────────────
    if model_choice == "nnunet":
        _report(progress, _nnunet_stage(device), 0.15)
        pred_full, model_name = _run_nnunet(upload_dir, patient_id, device, H, W, D)
    else:
        _report(progress, "Segmenting with the 3D U-Net", 0.15)
        pred_full, model_name = _run_baseline(
            images, device, H, W, D,
            on_patch=lambda f: _report(progress, "Segmenting with the 3D U-Net", 0.15 + 0.6 * f))
    _report(progress, "Measuring against the ground truth", 0.8)

    # ── Ground truth (optional) ───────────────────────────────────────────────
    import nibabel as nib
    seg_path = upload_dir / f"{patient_id}_seg.nii.gz"
    has_gt   = seg_path.exists()
    if has_gt:
        seg_nii  = nib.load(str(seg_path))
        seg_raw  = np.asanyarray(seg_nii.dataobj).astype(np.int32)
        gt_full  = remap_labels(seg_raw)
        metrics  = compute_metrics(pred_full, gt_full, include_hd95=True)
    else:
        gt_full = np.zeros((H, W, D), dtype=np.int32)
        metrics = {}

    # ── Encode panels as base64 PNG ───────────────────────────────────────────
    _report(progress, "Rendering preview images", 0.9)
    flair_vol    = images[0]                               # (H, W, D)
    mri_b64      = volume_to_b64_png(flair_vol, cmap="gray")
    pred_b64     = overlay_to_b64_png(flair_vol, pred_full)
    gt_b64       = overlay_to_b64_png(flair_vol, gt_full) if has_gt else _empty_b64_png()
    multiview_b64 = multiview_overlay_to_b64_png(flair_vol, pred_full, gt=gt_full, has_gt=has_gt)

    return {
        "mri_b64":       mri_b64,
        "pred_b64":      pred_b64,
        "gt_b64":        gt_b64,
        "has_gt":        has_gt,
        "metrics":       metrics,
        "model_name":    model_name,
        "pred_array":    pred_full,      # raw (H,W,D) int32, kept in memory for download
        "multiview_b64": multiview_b64,  # axial/coronal/sagittal overlay
        "affine":        affine,         # FLAIR affine, so saved masks align with the scans
    }


def _empty_b64_png(figsize: tuple = (4, 4), dpi: int = 100) -> str:
    """Return a base64-encoded solid black PNG (used when no GT is available)."""
    import io, base64
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    ax.imshow(np.zeros((10, 10)), cmap="gray", vmin=0, vmax=1)
    ax.set_title("No ground truth uploaded", color="white", fontsize=8)
    ax.axis("off")
    fig.patch.set_facecolor("black")
    fig.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="black", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# ── Morphological post-processing ────────────────────────────────────────────

def _apply_morphological_postprocessing(pred: np.ndarray, min_size: int = 50) -> np.ndarray:
    """
    Refine segmentation by removing tiny isolated fragments and filling enclosed holes.

    Steps:
      1. Per-label: discard connected components smaller than min_size voxels.
      2. Whole-tumor: fill enclosed background holes, assigning each filled voxel
         the label of its nearest non-background neighbour (preserves nested structure).
    """
    try:
        from scipy import ndimage
        from skimage.morphology import remove_small_objects
    except ImportError:
        logger.warning("scipy/skimage unavailable; skipping morphological post-processing")
        return pred

    # ET (label 3) can be genuinely small; use a much lower threshold so
    # real small enhancing tumour regions are not incorrectly removed.
    min_size_per_label = {1: min_size, 2: min_size, 3: 10}

    result = np.zeros_like(pred)
    for label in (1, 2, 3):
        mask = pred == label
        if not mask.any():
            continue
        mask = remove_small_objects(mask, min_size=min_size_per_label[label])
        result[mask] = label

    # fill enclosed background holes inside the whole-tumour region
    wt_mask = result > 0
    filled  = ndimage.binary_fill_holes(wt_mask)
    holes   = filled & ~wt_mask
    if holes.any():
        _, nearest_coords = ndimage.distance_transform_edt(result == 0, return_indices=True)
        ni = nearest_coords[0][holes]
        nj = nearest_coords[1][holes]
        nk = nearest_coords[2][holes]
        result[holes] = result[ni, nj, nk]

    return result.astype(np.int32)


# ── Private inference backends ────────────────────────────────────────────────

def _run_baseline(
    images: np.ndarray,
    device: torch.device,
    H: int, W: int, D: int,
    on_patch: Optional[Callable[[float], None]] = None,
) -> tuple[np.ndarray, str]:
    """
    Full-volume sliding-window inference with the baseline 3D U-Net.

    The 64^3 training patch is slid across the whole volume with 50 percent
    overlap and the outputs are Gaussian-blended, so every voxel is predicted.
    Detached blobs with no tumour core are then dropped, followed by the same
    morphological clean-up the nnU-Net output gets.
    """
    from models.sliding_window import sliding_window_predict, filter_tumour_components

    model = _get_model(device)
    pred_full = sliding_window_predict(model, images, device, config.PATCH_SIZE, progress=on_patch)
    pred_full = filter_tumour_components(pred_full)
    pred_full = _apply_morphological_postprocessing(pred_full)
    return pred_full, "baseline_unet"


def _run_nnunet(
    upload_dir: Path,
    patient_id: str,
    device: torch.device,
    H: int, W: int, D: int,
) -> tuple[np.ndarray, str]:
    """
    Sequential inference via predict_from_files_sequential.

    predict_from_files spawns a multiprocessing.Pool that crashes on Windows inside
    Flask due to the spawn start-method conflict. predict_from_files_sequential runs
    entirely in the calling process with no child processes or background threads.
    """
    import tempfile
    import nibabel as nib

    variant, predictor = _get_nnunet_predictor(device)

    files = [
        [
            str(upload_dir / f"{patient_id}_flair.nii.gz"),
            str(upload_dir / f"{patient_id}_t1.nii.gz"),
            str(upload_dir / f"{patient_id}_t1ce.nii.gz"),
            str(upload_dir / f"{patient_id}_t2.nii.gz"),
        ]
    ]

    with tempfile.TemporaryDirectory() as tmp_out:
        predictor.predict_from_files_sequential(
            files,
            tmp_out,
            save_probabilities=False,
            overwrite=True,
        )
        out_files = list(Path(tmp_out).glob("*.nii.gz"))
        if not out_files:
            raise RuntimeError("nnU-Net produced no output file.")
        seg = np.asanyarray(nib.load(str(out_files[0])).dataobj).astype(np.int32)

    seg = _apply_morphological_postprocessing(seg)
    return seg, f"nnunet_{variant}"


def run_comparison_inference(
    upload_dir: Path,
    patient_id: str,
    device: Optional[torch.device] = None,
    progress: ProgressFn = None,
) -> dict:
    """
    Run baseline U-Net AND nnU-Net on the same input for FR17 model comparison.

    Returns
    -------
    dict with keys:
        'mri_b64'               : FLAIR axial overlay
        'pred_baseline_b64'     : baseline prediction overlay
        'pred_nnunet_b64'       : nnU-Net prediction overlay
        'gt_b64'                : ground truth overlay (or black image)
        'has_gt'                : bool
        'metrics_baseline'      : Dice/IoU per region for baseline
        'metrics_nnunet'        : Dice/IoU per region for nnU-Net
        'model_name_baseline'   : str
        'model_name_nnunet'     : str
        'multiview_baseline_b64': 3-view strip for baseline
        'multiview_nnunet_b64'  : 3-view strip for nnU-Net
        'pred_baseline_array'   : raw int32 ndarray (for download)
        'pred_nnunet_array'     : raw int32 ndarray (for download)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")

    upload_dir = Path(upload_dir)

    modality_paths = {
        "flair": upload_dir / f"{patient_id}_flair.nii.gz",
        "t1":    upload_dir / f"{patient_id}_t1.nii.gz",
        "t1ce":  upload_dir / f"{patient_id}_t1ce.nii.gz",
        "t2":    upload_dir / f"{patient_id}_t2.nii.gz",
    }
    for name, p in modality_paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing modality file: {p}")

    _report(progress, "Loading the four MRI scans", 0.05)
    import nibabel as nib
    volumes = []
    for mod in config.MODALITIES:
        nii  = nib.load(str(modality_paths[mod]))
        data = np.asanyarray(nii.dataobj).astype(np.float32)
        volumes.append(data)
    affine = nib.load(str(modality_paths["flair"])).affine
    images_raw = np.stack(volumes, axis=0)
    images = zscore_normalize(images_raw)
    _, H, W, D = images.shape

    _report(progress, "Segmenting with the 3D U-Net", 0.1)
    pred_baseline, name_baseline = _run_baseline(
        images, device, H, W, D,
        on_patch=lambda f: _report(progress, "Segmenting with the 3D U-Net", 0.1 + 0.15 * f))
    _report(progress, _nnunet_stage(device), 0.25)
    pred_nnunet,   name_nnunet   = _run_nnunet(upload_dir, patient_id, device, H, W, D)
    _report(progress, "Measuring against the ground truth", 0.8)

    seg_path = upload_dir / f"{patient_id}_seg.nii.gz"
    has_gt   = seg_path.exists()
    if has_gt:
        gt_full          = remap_labels(np.asanyarray(nib.load(str(seg_path)).dataobj).astype(np.int32))
        metrics_baseline = compute_metrics(pred_baseline, gt_full, include_hd95=True)
        metrics_nnunet   = compute_metrics(pred_nnunet,   gt_full, include_hd95=True)
    else:
        gt_full          = np.zeros((H, W, D), dtype=np.int32)
        metrics_baseline = {}
        metrics_nnunet   = {}

    _report(progress, "Rendering preview images", 0.9)
    flair_vol = images[0]

    return {
        "affine":                affine,
        "mri_b64":               volume_to_b64_png(flair_vol, cmap="gray"),
        "pred_baseline_b64":     overlay_to_b64_png(flair_vol, pred_baseline),
        "pred_nnunet_b64":       overlay_to_b64_png(flair_vol, pred_nnunet),
        "gt_b64":                overlay_to_b64_png(flair_vol, gt_full) if has_gt else _empty_b64_png(),
        "has_gt":                has_gt,
        "metrics_baseline":      metrics_baseline,
        "metrics_nnunet":        metrics_nnunet,
        "model_name_baseline":   name_baseline,
        "model_name_nnunet":     name_nnunet,
        "multiview_baseline_b64":    multiview_overlay_to_b64_png(flair_vol, pred_baseline),
        "multiview_nnunet_b64":      multiview_overlay_to_b64_png(flair_vol, pred_nnunet),
        "multiview_compare_b64":     comparison_multiview_to_b64_png(flair_vol, pred_baseline, pred_nnunet, gt_full, has_gt=has_gt),
        "comparison_overview_b64":   comparison_overview_to_b64_png(flair_vol, pred_baseline, pred_nnunet, gt_full),
        "pred_baseline_array":       pred_baseline,
        "pred_nnunet_array":         pred_nnunet,
    }


# Re-export so flask_app.routes can import from one place
__all__ = [
    "run_inference", "run_comparison_inference",
    "volume_to_b64_png", "seg_volume_to_b64_png",
    "overlay_to_b64_png", "multiview_overlay_to_b64_png",
    "comparison_overview_to_b64_png",
]
