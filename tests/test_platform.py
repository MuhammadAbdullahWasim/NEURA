"""
test_platform.py: HD95, the background job runner, the progress API, the
viewer file route and theme switching. CPU only, no checkpoints needed.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NEURA_ADMIN_PASSWORD", "admin")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import HD95_EMPTY_PENALTY, compute_metrics, hd95  # noqa: E402
from flask_app.jobs import JobRunner  # noqa: E402


class HD95Tests(unittest.TestCase):
    def test_identical_masks_have_zero_distance(self):
        m = np.zeros((20, 20, 20), bool)
        m[5:15, 5:15, 5:15] = True
        self.assertEqual(hd95(m, m), 0.0)

    def test_shifted_cube_distance_matches_shift(self):
        a = np.zeros((40, 40, 40), bool)
        b = np.zeros_like(a)
        a[10:20, 10:20, 10:20] = True
        b[13:23, 10:20, 10:20] = True
        self.assertAlmostEqual(hd95(a, b), 3.0, places=5)

    def test_empty_cases_follow_brats_convention(self):
        e = np.zeros((10, 10, 10), bool)
        f = e.copy()
        f[2:4, 2:4, 2:4] = True
        self.assertEqual(hd95(e, e), 0.0)
        self.assertEqual(hd95(e, f), HD95_EMPTY_PENALTY)

    def test_compute_metrics_adds_hd95_on_request(self):
        p = np.zeros((20, 20, 20), np.int32)
        p[5:10, 5:10, 5:10] = 3
        self.assertNotIn("ET_hd95", compute_metrics(p, p))
        self.assertEqual(compute_metrics(p, p, include_hd95=True)["ET_hd95"], 0.0)


class JobRunnerTests(unittest.TestCase):
    def test_background_job_reports_progress_and_finishes(self):
        runner = JobRunner()

        def work(progress):
            progress("half way", 0.5)
            time.sleep(0.05)

        job = runner.submit(1, "baseline", work)
        for _ in range(100):
            if runner.get(1).status == "done":
                break
            time.sleep(0.02)
        self.assertEqual(job.status, "done")
        self.assertEqual(job.fraction, 1.0)

    def test_failed_job_keeps_the_error(self):
        runner = JobRunner()

        def work(progress):
            raise RuntimeError("no GPU memory")

        job = runner.submit(2, "nnunet", work, run_inline=True)
        self.assertEqual(job.status, "error")
        self.assertIn("no GPU memory", job.error)


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        import config
        config.RESULTS_DIR = cls.tmp / "results"
        import flask_app.app as app_module
        (cls.tmp / "flask_app").mkdir()
        with patch.object(app_module, "_proj", cls.tmp):
            cls.app = app_module.create_app()
        cls.app.config.update({"TESTING": True, "UPLOAD_FOLDER": cls.tmp / "uploads"})
        cls.client = cls.app.test_client()

        # One finished case with a saved mask
        from flask_app.db.database import MRIUpload, db
        from flask_app import case_store
        with cls.app.app_context():
            up = MRIUpload(filename="BraTS2021_99999", status="done")
            db.session.add(up)
            db.session.commit()
            cls.upload_id = up.id
        mask = np.zeros((8, 8, 8), np.int32)
        mask[2:5, 2:5, 2:5] = 2
        case_store.save_mask(cls.upload_id, "baseline", mask, np.eye(4))

    def test_case_file_serves_saved_mask(self):
        r = self.client.get(f"/case/{self.upload_id}/pred_baseline.nii.gz")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.data.startswith(b"\x1f\x8b"))

    def test_case_file_rejects_unknown_names(self):
        self.assertEqual(self.client.get(f"/case/{self.upload_id}/secrets.nii.gz").status_code, 404)
        self.assertEqual(self.client.get(f"/case/{self.upload_id}/flair.nii.gz").status_code, 404)

    def test_progress_api_for_finished_case_without_job(self):
        j = self.client.get(f"/api/progress/{self.upload_id}").get_json()
        self.assertEqual(j["status"], "done")

    def test_theme_query_sets_cookie_and_stylesheet(self):
        r = self.client.get("/about?theme=research")
        self.assertIn(b"css/themes/research.css", r.data)
        self.assertIn("neura_ui=research", r.headers.get("Set-Cookie", ""))

    def test_unknown_theme_falls_back_to_default(self):
        r = self.client.get("/about?theme=nope")
        self.assertEqual(r.status_code, 200)
        self.assertNotIn(b"themes/nope", r.data)


if __name__ == "__main__":
    unittest.main()
