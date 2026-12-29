"""
augmentation.py: 3D data augmentation for BraTS 2021 MRI using torchio.

Augmentations are applied consistently to both the image tensor and the
segmentation mask; torchio handles joint transforms automatically via its Subject API.

Design notes:
- Applied only during training. Validation and inference use normalised-only volumes.
- torchio LabelMap uses nearest-neighbour interpolation for the segmentation mask,
  preserving integer label values after spatial transforms.
- Augmentation is applied after zscore_normalize and remap_labels, but before one_hot_encode.
- torchio is imported lazily so this module is importable without torchio installed.
"""

import numpy as np
from typing import Tuple


def get_augmentation_transform():
    """
    Build the torchio augmentation pipeline used during training.

    Augmentations applied (in order):
        1. RandomFlip   -- each axis flipped independently with p=0.5
        2. RandomAffine -- rotation +-15 deg all axes, scale 0.9-1.1, translation +-10 px

    Returns:
        tio.Compose transform that accepts a tio.Subject.

    Raises:
        ImportError: if torchio is not installed.

    Example:
        t = get_augmentation_transform()
        augmented = t(subject)   # subject is a tio.Subject with image + seg keys
    """
    try:
        import torchio as tio
    except ImportError as exc:
        raise ImportError(
            "torchio is required for augmentation. "
            "Install it with: pip install torchio==0.19.6"
        ) from exc

    return tio.Compose([
        tio.RandomFlip(axes=(0, 1, 2), flip_probability=0.5),
        tio.RandomAffine(
            scales=(0.9, 1.1),
            degrees=15,
            translation=10,
            default_pad_value=0,
            image_interpolation="linear",
            label_interpolation="nearest",
        ),
    ])


def augment_patient(
    images: np.ndarray,
    seg_remapped: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply a random spatial augmentation to one patient's data.

    Both tensors receive the identical spatial transform, preserving
    correspondence between image channels and the segmentation mask.

    Parameters:
        images       : float32 ndarray of shape (C, H, W, D).
                       Should already be z-score normalised.
        seg_remapped : int32  ndarray of shape (H, W, D).
                       Should have labels in {0, 1, 2, 3} (after remap_labels).

    Returns:
        aug_images       : float32 ndarray of shape (C, H, W, D)
        aug_seg_remapped : int32  ndarray of shape (H, W, D)

    Raises:
        ImportError: if torchio or torch is not installed.

    Example:
        aug_imgs, aug_seg = augment_patient(normalised_images, remapped_seg)
        assert aug_imgs.shape == normalised_images.shape
        assert set(np.unique(aug_seg)).issubset({0, 1, 2, 3})
    """
    import torch
    import torchio as tio

    img_tensor = torch.from_numpy(images)                              # (C, H, W, D)
    seg_tensor = torch.from_numpy(                                     # (1, H, W, D)
        seg_remapped[np.newaxis].astype(np.float32)
    )

    subject = tio.Subject(
        image=tio.ScalarImage(tensor=img_tensor),
        seg=tio.LabelMap(tensor=seg_tensor),
    )

    transform = get_augmentation_transform()
    augmented = transform(subject)

    aug_images       = augmented["image"].data.numpy().astype(np.float32)
    aug_seg_remapped = augmented["seg"].data.numpy()[0].astype(np.int32)

    return aug_images, aug_seg_remapped
