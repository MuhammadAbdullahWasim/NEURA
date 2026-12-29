"""
encoder.py: label remapping and one-hot encoding for BraTS 2021 segmentation masks.

Two-step process applied in order:

Step 1: remap_labels
    Raw BraTS 2021 labels {0, 1, 2, 4} are non-contiguous: label 3 does not
    exist.  nn.CrossEntropyLoss requires class indices in [0, num_classes-1],
    and indexing a 4-channel output with label 4 would be out of bounds.
    Label 4 is remapped to 3 to produce contiguous indices {0, 1, 2, 3}.

    Mapping (from config.LABEL_REMAP):
        0 -> 0   (background, unchanged)
        1 -> 1   (NCR, unchanged)
        2 -> 2   (ED,  unchanged)
        4 -> 3   (ET,  the only change)

Step 2: one_hot_encode
    Converts the remapped integer mask (H, W, D) to a (4, H, W, D) binary
    array where channel c is 1 wherever the voxel has label c.

Downstream region definitions using remapped labels:
    WT (Whole Tumour)     = channels 1 + 2 + 3  [raw 1+2+4]
    TC (Tumour Core)      = channels 1 + 3       [raw 1+4]
    ET (Enhancing Tumour) = channel  3 only      [raw 4]
"""

import numpy as np
from typing import Optional


def remap_labels(seg: np.ndarray) -> np.ndarray:
    """
    Remap raw BraTS 2021 labels to contiguous indices {0, 1, 2, 3}.

    Only label 4 changes (4 -> 3). Labels 0, 1, 2 are preserved unchanged.
    Must be called before one_hot_encode and before passing to any loss
    function that assumes contiguous class indices.

    Parameters:
        seg : int32 ndarray with raw label values {0, 1, 2, 4}.
              Any shape is accepted (H, W, D) or arbitrary.

    Returns:
        remapped : int32 ndarray of the same shape with values in {0, 1, 2, 3}.

    Raises:
        ValueError: if seg contains values outside {0, 1, 2, 4}.

    Example:
        remapped = remap_labels(raw_seg)
        assert set(np.unique(remapped)).issubset({0, 1, 2, 3})
        assert 3 not in np.unique(raw_seg)    # label 3 was absent before remap
        assert 3 in np.unique(remapped)       # label 3 present after remap (was 4)
    """
    # Deferred import so this module works before config is on sys.path
    from config import LABEL_REMAP

    allowed_raw = set(LABEL_REMAP.keys())
    actual      = set(np.unique(seg).tolist())
    unexpected  = actual - allowed_raw
    if unexpected:
        raise ValueError(
            f"remap_labels: unexpected label values {unexpected} in seg mask. "
            f"Expected subset of {allowed_raw}."
        )

    remapped = np.zeros_like(seg, dtype=np.int32)
    for raw_label, new_label in LABEL_REMAP.items():
        remapped[seg == raw_label] = new_label

    return remapped


def one_hot_encode(
    seg_remapped: np.ndarray,
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """
    Convert a remapped integer segmentation mask to one-hot encoding.

    Parameters:
        seg_remapped : int32 ndarray of shape (H, W, D) with values in {0,1,2,3}.
        num_classes  : number of classes (defaults to config.NUM_CLASSES = 4).

    Returns:
        one_hot : uint8 ndarray of shape (num_classes, H, W, D).
                  one_hot[c, h, w, d] == 1 iff the voxel at (h, w, d) has label c.
                  Exactly one channel is 1 at every voxel.

    Example:
        one_hot = one_hot_encode(remapped_seg)   # shape (4, 240, 240, 155)
        assert one_hot.dtype == np.uint8
        assert one_hot.sum(axis=0).max() == 1    # exactly one class per voxel
        assert one_hot.sum(axis=0).min() == 1    # every voxel is assigned
    """
    if num_classes is None:
        from config import NUM_CLASSES
        num_classes = NUM_CLASSES

    shape   = seg_remapped.shape
    one_hot = np.zeros((num_classes, *shape), dtype=np.uint8)

    for c in range(num_classes):
        one_hot[c] = (seg_remapped == c).astype(np.uint8)

    return one_hot


def validate_preprocessing_output(result: dict) -> None:
    """
    Assert that a preprocessing result dict has correct shapes and label values.

    Raises AssertionError with a descriptive message if any check fails.
    Suitable for use in unit tests and the demo notebook.

    Parameters:
        result : dict returned by preprocessing.pipeline.preprocess_patient

    Example:
        result = preprocess_patient(patient_dir)
        validate_preprocessing_output(result)   # raises if anything is wrong
        print('All assertions passed.')
    """
    from config import NUM_CLASSES, MODALITIES

    pid     = result.get("patient_id", "unknown")
    images  = result["images"]
    seg_raw = result["seg_raw"]
    seg_rem = result["seg_remapped"]
    onehot  = result["seg_onehot"]

    C = len(MODALITIES)
    H, W, D = seg_raw.shape

    # Shape checks
    assert images.shape == (C, H, W, D), (
        f"[{pid}] images shape {images.shape} != expected ({C}, {H}, {W}, {D})"
    )
    assert seg_rem.shape == (H, W, D), (
        f"[{pid}] seg_remapped shape {seg_rem.shape} != expected ({H}, {W}, {D})"
    )
    assert onehot.shape == (NUM_CLASSES, H, W, D), (
        f"[{pid}] seg_onehot shape {onehot.shape} != expected "
        f"({NUM_CLASSES}, {H}, {W}, {D})"
    )

    # Label value checks
    raw_labels = set(np.unique(seg_raw).tolist())
    assert raw_labels.issubset({0, 1, 2, 4}), (
        f"[{pid}] Unexpected raw labels {raw_labels}"
    )
    assert 3 not in raw_labels, (
        f"[{pid}] Label 3 found in raw seg; BraTS 2021 does not contain label 3"
    )
    remapped_labels = set(np.unique(seg_rem).tolist())
    assert remapped_labels.issubset({0, 1, 2, 3}), (
        f"[{pid}] Remapped labels {remapped_labels} not a subset of {{0,1,2,3}}"
    )

    # One-hot integrity: each voxel belongs to exactly one class
    col_sum = onehot.sum(axis=0)
    assert col_sum.min() == 1 and col_sum.max() == 1, (
        f"[{pid}] one-hot sum per voxel should be 1 everywhere; "
        f"got min={col_sum.min()}, max={col_sum.max()}"
    )

    # dtype checks
    assert images.dtype  == np.float32, f"[{pid}] images.dtype={images.dtype}, expected float32"
    assert seg_rem.dtype == np.int32,   f"[{pid}] seg_remapped.dtype={seg_rem.dtype}, expected int32"
    assert onehot.dtype  == np.uint8,   f"[{pid}] seg_onehot.dtype={onehot.dtype}, expected uint8"
