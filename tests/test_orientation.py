"""
test_orientation.py: checks that slice images are drawn the right way up.

BraTS volumes are stored in LPS order (x to the patient's left, y to the back,
z to the top). Pictures should show the front or top of the head at the top and
the patient's left on the left, like the 3D viewer.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.visualizer import orient_axial, orient_side


class TestOrientation(unittest.TestCase):

    def test_axial_has_front_up_and_left_on_the_left(self):
        sl = np.zeros((6, 4))
        sl[5, 0] = 1                     # far left, far front
        img = orient_axial(sl)
        self.assertEqual(img.shape, (4, 6))
        self.assertEqual(img[0, 0], 1)

    def test_side_views_have_the_top_of_the_head_up(self):
        sl = np.zeros((6, 3))
        sl[5, 2] = 1                     # far left (or back), top of the head
        img = orient_side(sl)
        self.assertEqual(img.shape, (3, 6))
        self.assertEqual(img[0, 0], 1)


if __name__ == "__main__":
    unittest.main()
