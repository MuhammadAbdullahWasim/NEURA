"""
comparison.py: side-by-side evaluation of baseline U-Net vs nnU-Net.

Iterates NNUNET_CHECKPOINT_PRIORITY from config.py and loads the first
checkpoint that exists on disk (3d_fullres preferred; 2d as fallback).
The loaded variant name is written to the log before evaluation begins.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

_proj = Path(__file__).resolve().parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

import config
from preprocessing.loader import list_patient_dirs
from preprocessing.pipeline import preprocess_patient
from models.unet3d import UNet3D
from models.sliding_window import sliding_window_predict, filter_tumour_components
from training.trainer import Trainer
from evaluation.metrics import compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("comparison")


# ── Baseline U-Net inference ───────────────────────────────────────────────────

def _load_baseline(
    device: torch.device,
    ckpt_path: Optional[Path] = None,
) -> Optional[UNet3D]:
    """Load baseline UNet3D from best_model.pth if it exists."""
    ckpt_path = Path(ckpt_path) if ckpt_path else config.BASELINE_CHECKPOINT
    if not ckpt_path.exists():
        logger.warning("Baseline checkpoint not found: %s", ckpt_path)
        return None

    model = UNet3D(
        in_channels=config.NUM_MODALITIES,
        num_classes=config.NUM_CLASSES,
        base_channels=config.UNET_BASE_CHANNELS,
    )
    model = Trainer.load_model_from_checkpoint(ckpt_path, model, device)
    logger.info("[INFO] Loaded baseline U-Net from: %s", ckpt_path)
    return model


def _baseline_predict(
    model: UNet3D,
    images: np.ndarray,
    device: torch.device,
    patch_size: tuple = config.PATCH_SIZE,
    strategy: str = "sliding",
) -> np.ndarray:
    """
    Run the baseline U-Net on a full volume.

    strategy="sliding" (default) slides the training patch across the whole
    volume with 50 percent overlap, blends the overlapping softmax outputs with
    a Gaussian weight map, then drops detached blobs with no tumour core.

    strategy="centre" reproduces the original submission: one patch from the
    centre of the volume, with every voxel outside it left as background. That
    box covers about 3 percent of the scan and caps WT Dice near 0.30 even for
    a perfect network, so it is kept only to reproduce the old numbers.

    Parameters
    ----------
    model      : UNet3D in eval mode.
    images     : float32 array (C, H, W, D).
    device     : torch device.
    patch_size : (pH, pW, pD), matches training crop size.
    strategy   : "sliding" or "centre".

    Returns
    -------
    int32 array (H, W, D) with remapped label values {0,1,2,3}.
    """
    if strategy == "sliding":
        pred = sliding_window_predict(model, images, device, patch_size)
        return filter_tumour_components(pred)
    if strategy != "centre":
        raise ValueError(f"Unknown strategy: {strategy!r}")

    _, H, W, D = images.shape
    pH, pW, pD = patch_size

    h0 = (H - pH) // 2
    w0 = (W - pW) // 2
    d0 = (D - pD) // 2

    patch = images[:, h0:h0+pH, w0:w0+pW, d0:d0+pD]
    tensor = torch.from_numpy(patch).unsqueeze(0).to(device)  # (1, C, pH, pW, pD)

    with torch.no_grad():
        logits = model(tensor)                                 # (1, 4, pH, pW, pD)
    pred_patch = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int32)

    full_pred = np.zeros((H, W, D), dtype=np.int32)
    full_pred[h0:h0+pH, w0:w0+pW, d0:d0+pD] = pred_patch
    return full_pred


# ── nnU-Net inference ──────────────────────────────────────────────────────────

def _apply_numpy_core_shim() -> None:
    """Map numpy._core → numpy.core so NumPy-2.x pickles load on NumPy 1.x."""
    if hasattr(np, '_core'):
        return  # NumPy 2.x, no shim needed
    import importlib
    sys.modules['numpy._core'] = np.core
    for _sub in ('multiarray', 'numeric', 'umath', 'fromnumeric',
                 'function_base', 'shape_base', '_multiarray_umath', '_ufunc_config'):
        try:
            sys.modules[f'numpy._core.{_sub}'] = importlib.import_module(f'numpy.core.{_sub}')
        except ImportError:
            pass


def _load_nnunet(device: torch.device) -> Optional[Tuple[str, object]]:
    """
    Load the first available nnU-Net checkpoint from NNUNET_CHECKPOINT_PRIORITY.

    Returns (variant_name, predictor) or None if no checkpoint exists.
    Prints '[INFO] Loaded nnU-Net variant: <name>' to the log.
    """
    _apply_numpy_core_shim()
    for variant, ckpt_path in config.NNUNET_CHECKPOINT_PRIORITY:
        if ckpt_path.exists():
            logger.info("[INFO] Loaded nnU-Net variant: %s", variant)
            logger.info("       Checkpoint: %s", ckpt_path)
            try:
                from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
                predictor = nnUNetPredictor(
                    tile_step_size=0.5,
                    use_gaussian=True,
                    use_mirroring=True,
                    perform_everything_on_device=True,
                    device=device,
                    verbose=False,
                )
                predictor.initialize_from_trained_model_folder(
                    str(ckpt_path.parent.parent),
                    use_folds=(0,),
                    checkpoint_name="checkpoint_best.pth",
                )
                return variant, predictor
            except Exception as exc:
                logger.warning("Failed to load nnU-Net predictor: %s", exc)
                return variant, None

    logger.warning("No nnU-Net checkpoint found. Skipping nnU-Net evaluation.")
    return None


def _nnunet_predict(
    predictor,
    patient_dir: Path,
) -> Optional[np.ndarray]:
    """
    Run nnU-Net predictor on a single patient directory.

    Returns int32 array (H, W, D) with remapped labels, or None on failure.
    """
    import tempfile
    pid   = patient_dir.name
    files = [
        str(patient_dir / f"{pid}_flair.nii.gz"),
        str(patient_dir / f"{pid}_t1.nii.gz"),
        str(patient_dir / f"{pid}_t1ce.nii.gz"),
        str(patient_dir / f"{pid}_t2.nii.gz"),
    ]
    try:
        with tempfile.TemporaryDirectory() as tmp_out:
            predictor.predict_from_files(
                [files],
                tmp_out,
                save_probabilities=False,
                overwrite=True,
                num_processes_preprocessing=1,
                num_processes_segmentation_export=1,
            )
            import nibabel as nib
            out_files = list(Path(tmp_out).glob("*.nii.gz"))
            if not out_files:
                return None
            seg = np.asanyarray(nib.load(str(out_files[0])).dataobj).astype(np.int32)
            return seg
    except Exception as exc:
        logger.warning("nnU-Net inference failed for %s: %s", pid, exc)
        return None


# ── Main comparison loop ───────────────────────────────────────────────────────

def run_comparison(
    patient_dirs: List[Path],
    output_csv: Path = config.LOG_DIR / "model_comparison.csv",
    device: Optional[torch.device] = None,
    baseline_strategy: str = "sliding",
    run_nnunet: bool = True,
    include_hd95: bool = False,
    baseline_checkpoint: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Evaluate baseline U-Net and nnU-Net on the given patient directories.

    Parameters
    ----------
    patient_dirs : list of patient folder paths (test/held-out cases).
    output_csv   : where to save the comparison table.
    device       : torch device (autodetected if None).
    baseline_strategy : "sliding" (full volume) or "centre" (original
                        single centre patch, kept to reproduce old numbers).
    run_nnunet   : set False to evaluate only the baseline.
    include_hd95 : also report the 95th percentile Hausdorff distance (mm).
    baseline_checkpoint : baseline weights to use (default: config).

    Returns
    -------
    DataFrame with one row per patient and columns for each model's metrics.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 65)
    logger.info("Model Comparison Evaluation")
    logger.info("  Device    : %s", device)
    logger.info("  Patients  : %d", len(patient_dirs))
    logger.info("  Baseline  : %s inference", baseline_strategy)
    logger.info("=" * 65)

    baseline_model = _load_baseline(device, baseline_checkpoint)
    nnunet_info    = _load_nnunet(device) if run_nnunet else None
    nnunet_variant, nnunet_predictor = nnunet_info if nnunet_info else (None, None)

    rows: List[Dict] = []

    for patient_dir in patient_dirs:
        pid    = patient_dir.name
        result = preprocess_patient(patient_dir, augment=False)
        images       = result["images"]       # (C, H, W, D) float32
        seg_remapped = result["seg_remapped"]  # (H, W, D) int32

        row: Dict = {"patient": pid}

        # ── Baseline metrics ─────────────────────────────────────────────────
        if baseline_model is not None:
            pred_b = _baseline_predict(
                baseline_model, images, device, strategy=baseline_strategy,
            )
            m_b    = compute_metrics(pred_b, seg_remapped, include_hd95=include_hd95)
            for k, v in m_b.items():
                row[f"baseline_{k}"] = round(v, 4)
        else:
            for region in config.REGION_LABELS:
                row[f"baseline_{region}_dice"] = None
                row[f"baseline_{region}_iou"]  = None

        # ── nnU-Net metrics ──────────────────────────────────────────────────
        if nnunet_predictor is not None:
            pred_n = _nnunet_predict(nnunet_predictor, patient_dir)
            if pred_n is not None:
                m_n = compute_metrics(pred_n, seg_remapped, include_hd95=include_hd95)
                for k, v in m_n.items():
                    row[f"nnunet_{nnunet_variant}_{k}"] = round(v, 4)
        else:
            for region in config.REGION_LABELS:
                row[f"nnunet_{nnunet_variant or 'na'}_{region}_dice"] = None
                row[f"nnunet_{nnunet_variant or 'na'}_{region}_iou"]  = None

        rows.append(row)
        logger.info("Patient %s  done.", pid)

    df = pd.DataFrame(rows)

    # ── Print summary ─────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info(
        "Comparison table (nnU-Net variant used: %s)",
        nnunet_variant or "N/A",
    )
    logger.info(df.to_string(index=False))
    logger.info("=" * 65)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(output_csv), index=False)
    logger.info("Saved comparison table → %s", output_csv)

    return df


# ── CLI ────────────────────────────────────────────────────────────────────────

def select_test_patients(
    data_root: Path = config.DATA_ROOT,
    n: int = 10,
    train_split: int = 350,
    seed: int = config.RANDOM_SEED,
) -> List[Path]:
    """
    Reproduce the held-out test split used in notebooks/06_evaluation.ipynb.

    Both models were trained on the first train_split patients (sorted by
    name). The test set is a seeded random sample of n patients from the rest.
    With the defaults this returns the 10 patients reported in the README.
    """
    import random

    all_dirs = list_patient_dirs(data_root, subset=None)
    pool = all_dirs[train_split:]
    random.seed(seed)
    return sorted(random.sample(pool, min(n, len(pool))))


def select_tuning_patients(
    data_root: Path = config.DATA_ROOT,
    n: int = 15,
    train_split: int = 350,
) -> List[Path]:
    """15 held-out patients used once to choose the component-filter threshold."""
    import random

    test = {d.name for d in select_test_patients(data_root)}
    pool = [d for d in list_patient_dirs(data_root, subset=None)[train_split:] if d.name not in test]
    random.seed(0)
    return sorted(random.sample(pool, n), key=lambda d: d.name)


def select_extended_test_patients(
    data_root: Path = config.DATA_ROOT,
    n: int = 100,
    train_split: int = 350,
    seed: int = 2026,
) -> List[Path]:
    """
    A larger held-out test set, disjoint from the 10 main test patients and the
    15 tuning patients. Nothing in the project was chosen by looking at it.
    """
    import random

    used = {d.name for d in select_test_patients(data_root)} | {
        d.name for d in select_tuning_patients(data_root)}
    pool = [d for d in list_patient_dirs(data_root, subset=None)[train_split:] if d.name not in used]
    random.seed(seed)
    return sorted(random.sample(pool, min(n, len(pool))), key=lambda d: d.name)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare baseline U-Net vs nnU-Net on held-out BraTS patients."
    )
    p.add_argument(
        "--test-set", choices=("main", "extended"), default="main",
        help="main: the 10 patients reported since the original submission; "
             "extended: 100 further held-out patients",
    )
    p.add_argument(
        "--n-test", type=int, default=None,
        help="Override the number of test patients (default: 10 main, 100 extended)",
    )
    p.add_argument(
        "--baseline-strategy", choices=("sliding", "centre"), default="sliding",
        help="Baseline inference: full-volume sliding window (default) or the "
             "original single centre patch",
    )
    p.add_argument(
        "--baseline-checkpoint", type=str, default=None,
        help="Baseline weights to evaluate (default: config.BASELINE_CHECKPOINT)",
    )
    p.add_argument("--skip-nnunet", action="store_true", help="Evaluate only the baseline U-Net")
    p.add_argument("--hd95", action="store_true", help="Also report HD95 (slower)")
    p.add_argument(
        "--output", type=str, default=str(config.LOG_DIR / "model_comparison.csv"),
        help="Output CSV path",
    )
    return p


def main() -> int:
    args = _build_parser().parse_args()
    if args.test_set == "main":
        patient_dirs = select_test_patients(n=args.n_test or 10)
    else:
        patient_dirs = select_extended_test_patients(n=args.n_test or 100)
    run_comparison(
        patient_dirs,
        output_csv=Path(args.output),
        baseline_strategy=args.baseline_strategy,
        run_nnunet=not args.skip_nnunet,
        include_hd95=args.hd95,
        baseline_checkpoint=args.baseline_checkpoint,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
