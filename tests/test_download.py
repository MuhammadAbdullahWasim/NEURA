"""
test_download.py: checks for unpacking the demo scans from the release.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.download_weights import extract_demo_cases


class DemoArchiveTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _archive(self, *names: str) -> Path:
        path = self.root / "demo_cases.zip"
        with zipfile.ZipFile(path, "w") as z:
            for n in names:
                z.writestr(n, b"x")
        return path

    def test_scans_are_unpacked_per_patient(self):
        archive = self._archive("BraTS2021_00641/BraTS2021_00641_t1.nii.gz")
        self.assertEqual(extract_demo_cases(archive, self.root / "out"), 1)
        self.assertTrue((self.root / "out/BraTS2021_00641/BraTS2021_00641_t1.nii.gz").is_file())

    def test_unexpected_files_are_refused(self):
        for name in ("../evil.py", "BraTS2021_00641/run.py", "BraTS2021_00641/BraTS2021_00656_t1.nii.gz"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                extract_demo_cases(self._archive(name), self.root / "out")
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
