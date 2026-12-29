"""
visualizer.py: side-by-side visualization of input MRI, prediction, and ground truth.

Used by the evaluation notebook and by the Flask results page (via
flask_app/inference/predictor.py, which reuses volume_to_b64_png).
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")   # non-interactive backend; safe in Flask and on servers
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

_proj = Path(__file__).resolve().parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

from config import AXIAL_SLICE_FRACTION

# Colour map for segmentation overlays
# 0=background (transparent), 1=NCR (blue), 2=ED (green), 3=ET (red)
_SEG_CMAP = mcolors.ListedColormap(
    ["none", "#2196F3", "#4CAF50", "#F44336"]
)
_SEG_NORM = mcolors.BoundaryNorm([0, 1, 2, 3, 4], _SEG_CMAP.N)


def orient_axial(sl: np.ndarray) -> np.ndarray:
    """
    Turn an axial slice (x, y) into image rows and columns: front of the head at
    the top, patient's left on the left, the same way round as the 3D viewer.

    BraTS volumes are stored in LPS order, so x runs to the patient's left and y
    runs to the back of the head.
    """
    return sl.T[:, ::-1]


def orient_side(sl: np.ndarray) -> np.ndarray:
    """Same for a coronal (x, z) or sagittal (y, z) slice: top of the head at the top."""
    return sl.T[::-1, ::-1]


def _axial_slice_idx(volume: np.ndarray) -> int:
    """
    Return the axial (depth) index for visualization.

    Volume shape is (H, W, D) or (C, H, W, D).
    Depth is always the last axis.
    """
    D = volume.shape[-1]
    return int(D * AXIAL_SLICE_FRACTION)


def _best_slice(seg: np.ndarray, axis: int) -> int:
    """
    Return the slice index along `axis` that contains the most tumor voxels.
    Falls back to the middle slice if no tumor is present.

    seg shape: (H, W, D), axis: 0=sagittal, 1=coronal, 2=axial
    """
    tumor_mask = (seg > 0).astype(np.int32)
    counts = tumor_mask.sum(axis=tuple(i for i in range(3) if i != axis))
    if counts.max() == 0:
        return seg.shape[axis] // 2
    return int(np.argmax(counts))


def volume_to_b64_png(
    volume: np.ndarray,
    cmap: str = "gray",
    slice_idx: Optional[int] = None,
    dpi: int = 100,
    figsize: tuple = (4, 4),
) -> str:
    """
    Convert one axial slice of a 3D volume to a base64-encoded PNG string.

    Used by flask_app/inference/predictor.py to embed images directly in HTML
    without writing temporary files to disk.

    Parameters
    ----------
    volume    : numpy array (H, W, D) or (C, H, W, D) (first channel used).
    cmap      : matplotlib colormap name (e.g. 'gray', 'viridis').
    slice_idx : axial slice index; defaults to int(D * AXIAL_SLICE_FRACTION).
    dpi       : figure dots-per-inch.
    figsize   : (width, height) in inches.

    Returns
    -------
    Base64-encoded PNG string (no 'data:image/png;base64,' prefix).
    """
    if volume.ndim == 4:
        volume = volume[0]          # (C, H, W, D) → take first channel
    if slice_idx is None:
        slice_idx = _axial_slice_idx(volume)

    sl = volume[:, :, slice_idx]   # (H, W)

    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    ax.imshow(orient_axial(sl), cmap=cmap, origin="upper", aspect="equal")
    ax.axis("off")
    fig.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def seg_volume_to_b64_png(
    seg: np.ndarray,
    slice_idx: Optional[int] = None,
    dpi: int = 100,
    figsize: tuple = (4, 4),
) -> str:
    """
    Convert one axial slice of a segmentation mask to a base64 PNG.

    Colours: background=transparent, NCR=blue, ED=green, ET=red.

    Parameters
    ----------
    seg       : int array (H, W, D) with remapped labels {0,1,2,3}.
    slice_idx : axial slice index; defaults to int(D * AXIAL_SLICE_FRACTION).

    Returns
    -------
    Base64-encoded PNG string.
    """
    if slice_idx is None:
        slice_idx = _axial_slice_idx(seg)

    sl = seg[:, :, slice_idx]      # (H, W)

    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    ax.imshow(orient_axial(sl), cmap=_SEG_CMAP, norm=_SEG_NORM, interpolation="nearest", origin="upper", aspect="equal")
    ax.axis("off")
    fig.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def overlay_to_b64_png(
    flair: np.ndarray,
    seg: np.ndarray,
    slice_idx: Optional[int] = None,
    dpi: int = 100,
    figsize: tuple = (4, 4),
    alpha: float = 0.6,
) -> str:
    """
    FLAIR axial slice with segmentation mask overlaid as a base64 PNG.

    Parameters
    ----------
    flair     : float32 array (H, W, D) or (C, H, W, D), FLAIR volume.
    seg       : int array (H, W, D), remapped labels {0,1,2,3}.
    slice_idx : axial slice index; defaults to int(D * AXIAL_SLICE_FRACTION).
    alpha     : opacity of the colour overlay (0=invisible, 1=opaque).

    Returns
    -------
    Base64-encoded PNG string.
    """
    if flair.ndim == 4:
        flair = flair[0]
    if slice_idx is None:
        slice_idx = _axial_slice_idx(flair)

    flair_sl = flair[:, :, slice_idx]
    seg_sl   = seg[:,   :, slice_idx]

    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    ax.imshow(orient_axial(flair_sl), cmap="gray", origin="upper", aspect="equal")
    ax.imshow(orient_axial(seg_sl),   cmap=_SEG_CMAP, norm=_SEG_NORM, interpolation="nearest",
              origin="upper", aspect="equal", alpha=alpha)
    ax.axis("off")
    fig.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def multiview_overlay_to_b64_png(
    flair: np.ndarray,
    seg: np.ndarray,
    gt: Optional[np.ndarray] = None,
    has_gt: bool = False,
    dpi: int = 100,
    alpha: float = 0.6,
) -> str:
    """
    Three-row figure: axial / coronal / sagittal views.

    Columns: FLAIR | +Mask | Ground Truth (third column only when has_gt=True).
    Each row picks the slice with the most tumor voxels.
    """
    if flair.ndim == 4:
        flair = flair[0]

    d_idx = _best_slice(seg, axis=2)
    w_idx = _best_slice(seg, axis=1)
    h_idx = _best_slice(seg, axis=0)

    flair_slices = [orient_axial(flair[:, :, d_idx]), orient_side(flair[:, w_idx, :]), orient_side(flair[h_idx, :, :])]
    seg_slices   = [orient_axial(seg[:, :, d_idx]), orient_side(seg[:, w_idx, :]), orient_side(seg[h_idx, :, :])]
    row_labels   = ["Axial", "Coronal", "Sagittal"]

    show_gt  = has_gt and gt is not None
    gt_slices = ([orient_axial(gt[:, :, d_idx]), orient_side(gt[:, w_idx, :]), orient_side(gt[h_idx, :, :])]
                 if show_gt else None)

    n_cols     = 3 if show_gt else 2
    col_titles = ["FLAIR", "+ Mask"] + (["Ground Truth"] if show_gt else [])

    fig, axes = plt.subplots(3, n_cols, figsize=(3.5 * n_cols, 9), dpi=dpi)
    fig.patch.set_facecolor("#1a1a2e")

    for col_idx, title in enumerate(col_titles):
        axes[0][col_idx].set_title(title, color="#aaa", fontsize=8, pad=3)

    for row_idx in range(3):
        flair_sl = flair_slices[row_idx]

        axes[row_idx][0].imshow(flair_sl, cmap="gray", origin="upper", aspect="equal")

        axes[row_idx][1].imshow(flair_sl, cmap="gray", origin="upper", aspect="equal")
        axes[row_idx][1].imshow(seg_slices[row_idx], cmap=_SEG_CMAP, norm=_SEG_NORM, interpolation="nearest",
                                origin="upper", aspect="equal", alpha=alpha)

        if show_gt:
            axes[row_idx][2].imshow(flair_sl, cmap="gray", origin="upper", aspect="equal")
            axes[row_idx][2].imshow(gt_slices[row_idx], cmap=_SEG_CMAP, norm=_SEG_NORM, interpolation="nearest",
                                    origin="upper", aspect="equal", alpha=alpha)

        for ax in axes[row_idx]:
            ax.axis("off")

        # Place row label as a text annotation, survives axis("off")
        axes[row_idx][0].text(
            -0.12, 0.5, row_labels[row_idx],
            transform=axes[row_idx][0].transAxes,
            color="white", fontsize=11, fontweight="bold", rotation=90,
            ha="center", va="center", clip_on=False,
        )

    fig.tight_layout(pad=0.5, rect=[0.06, 0, 1, 1])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1,
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def comparison_multiview_to_b64_png(
    flair: np.ndarray,
    pred_baseline: np.ndarray,
    pred_nnunet: np.ndarray,
    gt: np.ndarray,
    has_gt: bool = True,
    dpi: int = 100,
    alpha: float = 0.6,
) -> str:
    """
    Unified multi-view grid for the compare page.

    Rows = axial / coronal / sagittal (best-tumor slice each).
    Cols = Baseline U-Net | nnU-Net 3D | Ground Truth (dropped when has_gt=False).
    Every panel is FLAIR + coloured mask overlay, no separate FLAIR column.
    Slice selection is driven by nnU-Net prediction (better tumor coverage).
    """
    if flair.ndim == 4:
        flair = flair[0]

    d_idx = _best_slice(pred_nnunet, axis=2)
    w_idx = _best_slice(pred_nnunet, axis=1)
    h_idx = _best_slice(pred_nnunet, axis=0)

    flair_slices = [
        orient_axial(flair[:, :, d_idx]),
        orient_side(flair[:, w_idx, :]),
        orient_side(flair[h_idx, :, :]),
    ]
    row_labels = ["Axial", "Coronal", "Sagittal"]

    cols = [("Baseline U-Net", pred_baseline), ("nnU-Net 3D", pred_nnunet)]
    if has_gt:
        cols.append(("Ground Truth", gt))
    n_cols = len(cols)

    fig, axes = plt.subplots(3, n_cols, figsize=(4.5 * n_cols, 9), dpi=dpi)
    fig.patch.set_facecolor("#1a1a2e")

    seg_slices_per_col = []
    for _, seg in cols:
        seg_slices_per_col.append([
            orient_axial(seg[:, :, d_idx]),
            orient_side(seg[:, w_idx, :]),
            orient_side(seg[h_idx, :, :]),
        ])

    for col_idx, (col_title, _) in enumerate(cols):
        axes[0][col_idx].set_title(col_title, color="white", fontsize=9, pad=4)
        for row_idx in range(3):
            ax = axes[row_idx][col_idx]
            ax.imshow(flair_slices[row_idx], cmap="gray", origin="upper", aspect="equal")
            ax.imshow(seg_slices_per_col[col_idx][row_idx],
                      cmap=_SEG_CMAP, norm=_SEG_NORM, interpolation="nearest",
                      origin="upper", aspect="equal", alpha=alpha)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis("off")

    for row_idx, label in enumerate(row_labels):
        axes[row_idx][0].text(
            -0.12, 0.5, label,
            transform=axes[row_idx][0].transAxes,
            color="white", fontsize=11, fontweight="bold", rotation=90,
            ha="center", va="center", clip_on=False,
        )

    fig.tight_layout(pad=0.5, rect=[0.06, 0, 1, 1])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1,
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def comparison_overview_to_b64_png(
    flair: np.ndarray,
    pred_baseline: np.ndarray,
    pred_nnunet: np.ndarray,
    gt: np.ndarray,
    dpi: int = 100,
    alpha: float = 0.6,
) -> str:
    """
    3x4 grid: rows=axial/coronal/sagittal, cols=FLAIR/Baseline/nnU-Net/GT.
    Slice selection is driven by nnU-Net prediction (better tumor coverage).
    """
    if flair.ndim == 4:
        flair = flair[0]

    d_idx = _best_slice(pred_nnunet, axis=2)
    w_idx = _best_slice(pred_nnunet, axis=1)
    h_idx = _best_slice(pred_nnunet, axis=0)

    views = [
        ("Axial",    orient_axial(flair[:, :, d_idx]), orient_axial(pred_baseline[:, :, d_idx]), orient_axial(pred_nnunet[:, :, d_idx]), orient_axial(gt[:, :, d_idx])),
        ("Coronal",  orient_side(flair[:, w_idx, :]), orient_side(pred_baseline[:, w_idx, :]), orient_side(pred_nnunet[:, w_idx, :]), orient_side(gt[:, w_idx, :])),
        ("Sagittal", orient_side(flair[h_idx, :, :]), orient_side(pred_baseline[h_idx, :, :]), orient_side(pred_nnunet[h_idx, :, :]), orient_side(gt[h_idx, :, :])),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(14, 9), dpi=dpi)
    fig.patch.set_facecolor("#1a1a2e")

    for col, title in enumerate(["FLAIR", "Baseline U-Net", "nnU-Net", "Ground Truth"]):
        axes[0][col].set_title(title, color="white", fontsize=9, pad=4)

    for row, (label, flair_sl, bl_sl, nn_sl, gt_sl) in enumerate(views):
        axes[row][0].set_ylabel(label, color="white", fontsize=8, rotation=90, labelpad=4)
        for ax in axes[row]:
            ax.set_yticks([])
            ax.set_xticks([])

        axes[row][0].imshow(flair_sl, cmap="gray", origin="upper", aspect="equal")
        axes[row][0].axis("off")

        for ax, seg_sl in [(axes[row][1], bl_sl), (axes[row][2], nn_sl), (axes[row][3], gt_sl)]:
            ax.imshow(flair_sl, cmap="gray", origin="upper", aspect="equal")
            ax.imshow(seg_sl, cmap=_SEG_CMAP, norm=_SEG_NORM, interpolation="nearest", origin="upper", aspect="equal", alpha=alpha)
            ax.axis("off")

    fig.tight_layout(pad=0.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1,
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def plot_comparison(
    flair: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    slice_idx: Optional[int] = None,
    out_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """
    Plot three panels: FLAIR input | predicted mask | ground truth mask.

    Parameters
    ----------
    flair     : float32 array (H, W, D) or (C, H, W, D), FLAIR modality (first channel used).
    pred      : int array (H, W, D), predicted remapped labels.
    gt        : int array (H, W, D), ground-truth remapped labels.
    slice_idx : axial slice to show; defaults to middle slice.
    out_path  : if given, save the figure to this path.
    show      : if True, call plt.show() (interactive mode only).
    """
    if flair.ndim == 4:
        flair = flair[0]
    if slice_idx is None:
        slice_idx = _axial_slice_idx(flair)

    flair_sl = flair[:, :, slice_idx]
    pred_sl  = pred[:,  :, slice_idx]
    gt_sl    = gt[:,    :, slice_idx]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(orient_axial(flair_sl), cmap="gray", origin="upper")
    axes[0].set_title("FLAIR input")
    axes[0].axis("off")

    axes[1].imshow(orient_axial(flair_sl), cmap="gray", origin="upper")
    axes[1].imshow(orient_axial(pred_sl), cmap=_SEG_CMAP, norm=_SEG_NORM, interpolation="nearest",
                   origin="upper", alpha=0.6)
    axes[1].set_title("Predicted mask")
    axes[1].axis("off")

    axes[2].imshow(orient_axial(flair_sl), cmap="gray", origin="upper")
    axes[2].imshow(orient_axial(gt_sl), cmap=_SEG_CMAP, norm=_SEG_NORM, interpolation="nearest",
                   origin="upper", alpha=0.6)
    axes[2].set_title("Ground truth")
    axes[2].axis("off")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2196F3", label="NCR (1)"),
        Patch(facecolor="#4CAF50", label="ED  (2)"),
        Patch(facecolor="#F44336", label="ET  (3)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3,
               fontsize=9, frameon=False)

    fig.suptitle(f"Axial slice {slice_idx}", fontsize=11)
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_path), dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)
