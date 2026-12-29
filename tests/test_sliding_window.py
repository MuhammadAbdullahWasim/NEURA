"""
test_sliding_window.py: checks for full-volume baseline inference.

Runs on CPU with a stand-in network, so no checkpoint or GPU is needed.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.sliding_window import (
    brain_mask_from_normalised,
    filter_tumour_components,
    sliding_window_predict,
)


class _Echo(torch.nn.Module):
    """Returns its input as logits, so the predicted label is argmax over input channels."""

    def forward(self, x):
        return x * 10.0


class SlidingWindowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        # Odd sizes that are not multiples of the patch or the step
        self.labels = rng.integers(0, 4, size=(70, 90, 45)).astype(np.int32)
        self.images = np.eye(4, dtype=np.float32)[self.labels].transpose(3, 0, 1, 2)

    def test_every_voxel_is_predicted(self):
        pred = sliding_window_predict(
            _Echo(), self.images, torch.device("cpu"),
            patch_size=(32, 32, 32), mask_outside_brain=False,
        )
        self.assertEqual(pred.shape, self.labels.shape)
        np.testing.assert_array_equal(pred, self.labels)

    def test_volume_smaller_than_patch_axis(self):
        small = self.images[:, :, :, :20]
        pred = sliding_window_predict(
            _Echo(), small, torch.device("cpu"),
            patch_size=(32, 32, 20), mask_outside_brain=False,
        )
        np.testing.assert_array_equal(pred, self.labels[:, :, :20])

    def test_brain_mask_from_normalised(self):
        raw = np.zeros((4, 10, 10, 10), dtype=np.float32)
        raw[:, 3:7, 3:7, 3:7] = 100.0 + np.arange(64).reshape(4, 4, 4)
        norm = np.stack([(c - c[c > 0].mean()) / c[c > 0].std() for c in raw])
        np.testing.assert_array_equal(brain_mask_from_normalised(norm), raw[0] > 0)


class ComponentFilterTests(unittest.TestCase):
    def test_drops_edema_only_blob_far_from_tumour(self):
        pred = np.zeros((40, 40, 40), dtype=np.int32)
        pred[5:15, 5:15, 5:15] = 2        # edema shell
        pred[8:12, 8:12, 8:12] = 3        # enhancing core inside it
        pred[28:36, 28:36, 28:36] = 2     # detached edema-only blob
        out = filter_tumour_components(pred)
        self.assertEqual(int((out[28:36, 28:36, 28:36] > 0).sum()), 0)
        np.testing.assert_array_equal(out[5:15, 5:15, 5:15], pred[5:15, 5:15, 5:15])

    def test_keeps_second_lesion_with_real_core(self):
        pred = np.zeros((40, 40, 40), dtype=np.int32)
        pred[2:12, 2:12, 2:12] = 3
        pred[25:32, 25:32, 25:32] = 1     # 343 core voxels, above 10 percent of 1000
        out = filter_tumour_components(pred)
        np.testing.assert_array_equal(out, pred)

    def test_no_core_keeps_largest(self):
        pred = np.zeros((30, 30, 30), dtype=np.int32)
        pred[0:10, 0:10, 0:10] = 2
        pred[20:23, 20:23, 20:23] = 2
        out = filter_tumour_components(pred)
        self.assertEqual(int((out > 0).sum()), 1000)


if __name__ == "__main__":
    unittest.main()
