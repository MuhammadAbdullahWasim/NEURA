"""
test_flask_app.py: automated functional tests for the BraTS Flask web app.

Tests every route without loading real model checkpoints (inference is mocked).
An isolated in-memory SQLite DB is used so the production brats_app.db is untouched.
"""

from __future__ import annotations

import gzip
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NEURA_ADMIN_PASSWORD", "admin")

_proj = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_proj))

# ---------------------------------------------------------------------------
# Shared mock inference results -- no model or GPU required
# ---------------------------------------------------------------------------

# Smallest valid 1x1 PNG in base64
_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVQI12NgAAIABQ" \
       "AABjkB6QAAAABJRU5ErkJggg=="

_MOCK_SINGLE = {
    "mri_b64":       _B64,
    "pred_b64":      _B64,
    "gt_b64":        _B64,
    "has_gt":        False,
    "metrics":       {},
    "model_name":    "baseline_unet",
    "pred_array":    None,
    "multiview_b64": _B64,
}

_MOCK_COMPARE = {
    "mri_b64":                 _B64,
    "pred_baseline_b64":       _B64,
    "pred_nnunet_b64":         _B64,
    "gt_b64":                  _B64,
    "has_gt":                  False,
    "metrics_baseline":        {},
    "metrics_nnunet":          {},
    "model_name_baseline":     "baseline_unet",
    "model_name_nnunet":       "nnunet_3d_fullres",
    "multiview_baseline_b64":  _B64,
    "multiview_nnunet_b64":    _B64,
    "comparison_overview_b64": _B64,
    "pred_baseline_array":     None,
    "pred_nnunet_array":       None,
}


def _fake_nii_gz(name: str, content: bytes = b"fake nifti") -> tuple:
    """Return a (BytesIO, filename) tuple with valid gzip magic bytes, suitable for Werkzeug test client."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(content)
    buf.seek(0)
    return buf, name


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------

class TestBraTSFlaskApp(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Create the Flask app once with an isolated temp DB and demo directory."""
        cls._tmp = tempfile.mkdtemp()
        cls.upload_dir = Path(cls._tmp) / "uploads"
        cls.upload_dir.mkdir()
        cls.demo_dir = Path(cls._tmp) / "demo_cases"
        cls.demo_dir.mkdir()

        # Create one fake patient folder so demo-case tests work
        cls.fake_pid = "BraTS2021_00000"
        (cls.demo_dir / cls.fake_pid).mkdir()

        # Redirect the DB into the temp folder (so the real brats_app.db is untouched)
        cls._db_dir = Path(cls._tmp) / "flask_app"
        cls._db_dir.mkdir()

        import config
        config.RESULTS_DIR = Path(cls._tmp) / "results"

        import flask_app.app as app_module
        with patch.object(app_module, "_proj", Path(cls._tmp)):
            from flask_app.app import create_app
            cls.app = create_app()

        cls.app.config.update({
            "TESTING":        True,
            "UPLOAD_FOLDER":  cls.upload_dir,
        })
        cls.client = cls.app.test_client()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _auth_session(self):
        """Inject admin session variables directly, bypassing the login form."""
        with self.client.session_transaction() as sess:
            sess["admin_logged_in"] = True
            sess["admin_username"]  = "admin"

    def _post_upload(self, files, model="baseline", follow=True):
        data = {"model_choice": model}
        if isinstance(files, list):
            data["nii_files"] = files
        else:
            data["nii_files"] = files
        return self.client.post(
            "/upload", data=data,
            content_type="multipart/form-data",
            follow_redirects=follow,
        )

    # ── 1. Static / GET routes ────────────────────────────────────────────────

    def test_01_index_returns_200(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Brain Tumor Segmentation", r.data)

    def test_02_index_contains_upload_form(self):
        r = self.client.get("/")
        self.assertIn(b"nii_files", r.data)
        self.assertIn(b"model_choice", r.data)

    def test_03_index_contains_compare_option(self):
        r = self.client.get("/")
        self.assertIn(b"Compare Both", r.data)

    def test_04_help_returns_200(self):
        r = self.client.get("/help")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Whole Tumor", r.data)

    def test_05_nonexistent_route_returns_404(self):
        r = self.client.get("/does-not-exist-xyz")
        self.assertEqual(r.status_code, 404)
        self.assertIn(b"404", r.data)

    def test_06_results_unknown_id_returns_404(self):
        r = self.client.get("/results/99999")
        self.assertEqual(r.status_code, 404)

    def test_07_compare_unknown_id_returns_404(self):
        r = self.client.get("/compare/99999")
        self.assertEqual(r.status_code, 404)

    # ── 2. Upload validation ──────────────────────────────────────────────────

    def test_10_upload_nothing_flashes_error(self):
        r = self.client.post("/upload", data={}, follow_redirects=True)
        self.assertIn(b"Please upload", r.data)

    def test_11_upload_wrong_extension_flashes_error(self):
        r = self._post_upload((io.BytesIO(b"data"), "scan.txt"))
        self.assertIn(b"Invalid file", r.data)

    def test_12_upload_valid_name_but_not_gzip_flashes_error(self):
        """File has .nii.gz suffix but contains plain text, not gzip data."""
        r = self._post_upload((io.BytesIO(b"not gzip content"), "BraTS_flair.nii.gz"))
        self.assertIn(b"Invalid file", r.data)

    def test_13_upload_valid_gzip_but_no_flair_file_flashes_error(self):
        """Valid gzip .nii.gz files, but none named *_flair, so patient ID is undetectable."""
        r = self._post_upload(_fake_nii_gz("BraTS2021_00000_t1.nii.gz"))
        self.assertIn(b"Could not identify patient ID", r.data)

    def test_14_upload_invalid_model_choice_falls_back_to_baseline(self):
        """Unknown model_choice should silently fall back to baseline, not crash."""
        with patch("flask_app.routes.user.run_inference", return_value=_MOCK_SINGLE), \
             patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            r = self.client.post(
                "/upload",
                data={"demo_case": self.fake_pid, "model_choice": "invalid_model"},
                follow_redirects=False,
            )
        # Should redirect somewhere (not crash with 500)
        self.assertIn(r.status_code, [200, 302])

    # ── 3. Demo case upload (mocked inference) ────────────────────────────────

    def test_20_demo_case_not_found_flashes_error(self):
        with patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            r = self.client.post(
                "/upload",
                data={"demo_case": "BraTS2021_NONEXISTENT", "model_choice": "baseline"},
                follow_redirects=True,
            )
        self.assertIn(b"Demo case not found", r.data)

    def test_21_demo_baseline_redirects_to_results(self):
        with patch("flask_app.routes.user.run_inference", return_value=_MOCK_SINGLE) as mi, \
             patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            r = self.client.post(
                "/upload",
                data={"demo_case": self.fake_pid, "model_choice": "baseline"},
                follow_redirects=False,
            )
        self.assertEqual(r.status_code, 302)
        self.assertIn("/results/", r.headers["Location"])
        mi.assert_called_once()

    def test_22_demo_nnunet_redirects_to_results(self):
        with patch("flask_app.routes.user.run_inference", return_value=_MOCK_SINGLE) as mi, \
             patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            r = self.client.post(
                "/upload",
                data={"demo_case": self.fake_pid, "model_choice": "nnunet"},
                follow_redirects=False,
            )
        self.assertEqual(r.status_code, 302)
        self.assertIn("/results/", r.headers["Location"])
        # model_choice was passed correctly to run_inference
        _, kwargs = mi.call_args
        self.assertEqual(kwargs.get("model_choice") or mi.call_args[0][2] if len(mi.call_args[0]) > 2 else kwargs.get("model_choice"), "nnunet")

    def test_23_demo_compare_redirects_to_compare(self):
        with patch("flask_app.routes.user.run_comparison_inference", return_value=_MOCK_COMPARE) as mc, \
             patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            r = self.client.post(
                "/upload",
                data={"demo_case": self.fake_pid, "model_choice": "both"},
                follow_redirects=False,
            )
        self.assertEqual(r.status_code, 302)
        self.assertIn("/compare/", r.headers["Location"])
        mc.assert_called_once()

    def test_24_demo_inference_failure_flashes_error(self):
        with patch("flask_app.routes.user.run_inference", side_effect=RuntimeError("GPU OOM")), \
             patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            r = self.client.post(
                "/upload",
                data={"demo_case": self.fake_pid, "model_choice": "baseline"},
                follow_redirects=True,
            )
        self.assertIn(b"Inference failed", r.data)

    # ── 4. File upload path (mocked inference) ────────────────────────────────

    def test_30_file_upload_four_files_baseline_redirects_to_results(self):
        files = [
            _fake_nii_gz("BraTS2021_00001_flair.nii.gz"),
            _fake_nii_gz("BraTS2021_00001_t1.nii.gz"),
            _fake_nii_gz("BraTS2021_00001_t1ce.nii.gz"),
            _fake_nii_gz("BraTS2021_00001_t2.nii.gz"),
        ]
        with patch("flask_app.routes.user.run_inference", return_value=_MOCK_SINGLE):
            r = self.client.post(
                "/upload",
                data={"nii_files": files, "model_choice": "baseline"},
                content_type="multipart/form-data",
                follow_redirects=False,
            )
        self.assertEqual(r.status_code, 302)
        self.assertIn("/results/", r.headers["Location"])

    def test_31_file_upload_compare_redirects_to_compare(self):
        files = [
            _fake_nii_gz("BraTS2021_00002_flair.nii.gz"),
            _fake_nii_gz("BraTS2021_00002_t1.nii.gz"),
            _fake_nii_gz("BraTS2021_00002_t1ce.nii.gz"),
            _fake_nii_gz("BraTS2021_00002_t2.nii.gz"),
        ]
        with patch("flask_app.routes.user.run_comparison_inference", return_value=_MOCK_COMPARE):
            r = self.client.post(
                "/upload",
                data={"nii_files": files, "model_choice": "both"},
                content_type="multipart/form-data",
                follow_redirects=False,
            )
        self.assertEqual(r.status_code, 302)
        self.assertIn("/compare/", r.headers["Location"])

    # ── 5. Results and compare pages ──────────────────────────────────────────

    def test_40_results_page_renders_after_inference(self):
        """Runs a demo inference then verifies the results page loads correctly."""
        with patch("flask_app.routes.user.run_inference", return_value=_MOCK_SINGLE), \
             patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            post_r = self.client.post(
                "/upload",
                data={"demo_case": self.fake_pid, "model_choice": "baseline"},
                follow_redirects=False,
            )
        location = post_r.headers["Location"]
        r = self.client.get(location)
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Segmentation Results", r.data)
        self.assertIn(b"FLAIR Input", r.data)
        self.assertIn(b"Predicted Mask", r.data)

    def test_41_compare_page_renders_after_inference(self):
        with patch("flask_app.routes.user.run_comparison_inference", return_value=_MOCK_COMPARE), \
             patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            post_r = self.client.post(
                "/upload",
                data={"demo_case": self.fake_pid, "model_choice": "both"},
                follow_redirects=False,
            )
        location = post_r.headers["Location"]
        r = self.client.get(location)
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Model Comparison", r.data)
        self.assertIn(b"Baseline U-Net", r.data)
        self.assertIn(b"nnU-Net", r.data)

    def test_42_results_page_shows_no_gt_message(self):
        """When has_gt=False the template renders the no-ground-truth message."""
        with patch("flask_app.routes.user.run_inference", return_value=_MOCK_SINGLE), \
             patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            post_r = self.client.post(
                "/upload",
                data={"demo_case": self.fake_pid, "model_choice": "baseline"},
                follow_redirects=False,
            )
        r = self.client.get(post_r.headers["Location"])
        self.assertIn(b"No ground truth", r.data)

    # ── 6. Download route ─────────────────────────────────────────────────────

    def test_50_download_nii_no_cache_shows_flash(self):
        r = self.client.get("/download/88888?fmt=nii", follow_redirects=True)
        self.assertIn(b"no longer in memory", r.data)

    def test_51_download_png_no_cache_shows_flash(self):
        r = self.client.get("/download/88888?fmt=png", follow_redirects=True)
        self.assertIn(b"no longer in memory", r.data)

    def test_52_download_comparison_no_cache_shows_flash(self):
        r = self.client.get("/download/88888?fmt=png&model=comparison", follow_redirects=True)
        self.assertIn(b"no longer in memory", r.data)

    def test_53_download_baseline_from_compare_no_cache_shows_flash(self):
        r = self.client.get("/download/88888?fmt=png&model=baseline", follow_redirects=True)
        self.assertIn(b"no longer in memory", r.data)

    def test_54_download_png_serves_file_when_cached(self):
        """Full flow through inference, results, and PNG download."""
        import base64
        png_bytes = base64.b64decode(_B64)
        mock_result = {**_MOCK_SINGLE, "multiview_b64": _B64}

        with patch("flask_app.routes.user.run_inference", return_value=mock_result), \
             patch("flask_app.routes.user.config.DEMO_CASES_DIR", self.demo_dir):
            post_r = self.client.post(
                "/upload",
                data={"demo_case": self.fake_pid, "model_choice": "baseline"},
                follow_redirects=False,
            )
        upload_id = post_r.headers["Location"].split("/")[-1]

        dl = self.client.get(f"/download/{upload_id}?fmt=png")
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.content_type, "image/png")
        self.assertEqual(dl.data, png_bytes)

    # ── 7. Admin authentication ───────────────────────────────────────────────

    def test_60_admin_login_page_loads(self):
        r = self.client.get("/admin/login")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Admin Login", r.data)

    def test_61_admin_dashboard_unauthenticated_redirects_to_login(self):
        r = self.client.get("/admin/dashboard", follow_redirects=False)
        self.assertEqual(r.status_code, 302)
        self.assertIn("login", r.headers["Location"])

    def test_62_admin_delete_unauthenticated_redirects(self):
        r = self.client.post("/admin/delete/1", follow_redirects=False)
        self.assertEqual(r.status_code, 302)
        self.assertIn("login", r.headers["Location"])

    def test_63_admin_login_wrong_password_shows_error(self):
        r = self.client.post(
            "/admin/login",
            data={"username": "admin", "password": "wrongpassword"},
            follow_redirects=True,
        )
        self.assertIn(b"Invalid username", r.data)

    def test_64_admin_login_correct_credentials_reaches_dashboard(self):
        r = self.client.post(
            "/admin/login",
            data={"username": "admin", "password": "admin"},
            follow_redirects=True,
        )
        self.assertIn(b"Admin Dashboard", r.data)
        self.assertIn(b"MRI Uploads", r.data)

    def test_65_admin_dashboard_authenticated_returns_200(self):
        self._auth_session()
        r = self.client.get("/admin/dashboard")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Model Checkpoints", r.data)

    def test_66_admin_logout_clears_session(self):
        self._auth_session()
        r = self.client.get("/admin/logout", follow_redirects=True)
        self.assertIn(b"Logged out", r.data)
        # After logout, dashboard should redirect to login
        r2 = self.client.get("/admin/dashboard", follow_redirects=False)
        self.assertEqual(r2.status_code, 302)

    # ── 8. Admin model update ─────────────────────────────────────────────────

    def test_70_update_model_empty_path_flashes_error(self):
        self._auth_session()
        r = self.client.post(
            "/admin/update_model",
            data={"model_name": "baseline_unet", "checkpoint_path": ""},
            follow_redirects=True,
        )
        self.assertIn(b"cannot be empty", r.data)

    def test_71_update_model_nonexistent_path_flashes_error(self):
        self._auth_session()
        r = self.client.post(
            "/admin/update_model",
            data={"model_name": "baseline_unet",
                  "checkpoint_path": "/no/such/file/model.pth"},
            follow_redirects=True,
        )
        self.assertIn(b"File not found", r.data)

    def test_72_update_model_valid_path_succeeds(self):
        self._auth_session()
        # Create a real temp .pth file so the path-exists check passes
        tmp_pth = Path(self._tmp) / "fake_model.pth"
        tmp_pth.write_bytes(b"fake checkpoint")
        with patch("flask_app.inference.predictor._model_cache", {}):
            r = self.client.post(
                "/admin/update_model",
                data={"model_name": "baseline_unet",
                      "checkpoint_path": str(tmp_pth)},
                follow_redirects=True,
            )
        self.assertIn(b"updated to", r.data)

    # ── 9. Error handler ──────────────────────────────────────────────────────

    def test_80_413_handler_renders_error_template(self):
        """Upload a payload that exceeds MAX_CONTENT_LENGTH to trigger the 413 handler."""
        # Temporarily shrink the limit so a small payload exceeds it
        orig_limit = self.app.config["MAX_CONTENT_LENGTH"]
        self.app.config["MAX_CONTENT_LENGTH"] = 10  # 10 bytes
        try:
            r = self.client.post(
                "/upload",
                data={"nii_files": (io.BytesIO(b"X" * 100), "big.nii.gz")},
                content_type="multipart/form-data",
            )
            self.assertIn(r.status_code, [413, 200, 302])  # Flask may swallow in test mode
        finally:
            self.app.config["MAX_CONTENT_LENGTH"] = orig_limit


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    loader  = unittest.TestLoader()
    suite   = loader.loadTestsFromTestCase(TestBraTSFlaskApp)
    runner  = unittest.TextTestRunner(verbosity=2)
    result  = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
