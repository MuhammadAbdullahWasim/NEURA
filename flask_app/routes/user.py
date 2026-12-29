"""
user.py: user-facing routes (upload, results, download, help, about).

Routes
------
GET  /              : upload page with pre-loaded test case dropdown
POST /upload        : validates .nii.gz files, queues inference, redirects to /progress/<id>
GET  /progress/<id> : live progress of a queued or running case
GET  /api/progress/<id> : progress as JSON, polled by the progress page
GET  /case/<id>/<name>.nii.gz : scans and masks for the in-browser 3D viewer
GET  /results/<id>  : three-panel visualization + Dice/IoU metrics
GET  /compare/<id>  : four-panel model comparison
GET  /download/<id> : downloads predicted mask (PNG or NIfTI)
GET  /about         : project overview, architecture, performance
GET  /help          : usage documentation
"""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

from flask import (
    Blueprint, abort, current_app, flash, jsonify, redirect,
    render_template, request, send_file, url_for,
)
from werkzeug.utils import secure_filename

import sys
_proj = Path(__file__).resolve().parent.parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

import config
from flask_app.db.database import MRIUpload, SegmentationResult, db, log_event
from flask_app.inference.predictor import run_inference, run_comparison_inference
from flask_app import case_store, results_summary
from flask_app.jobs import runner

logger = logging.getLogger("user_routes")
user_bp = Blueprint("user", __name__)

# In-process caches; survive for the lifetime of the worker process
_result_cache:  dict[int, dict] = {}   # single-model results served at /results/<id>
_compare_cache: dict[int, dict] = {}   # comparison results served at /compare/<id>

_GZIP_MAGIC = b"\x1f\x8b"


def _is_nii_gz(file_storage) -> bool:
    """Check extension AND gzip magic bytes."""
    fname = file_storage.filename or ""
    if not fname.endswith(".nii.gz"):
        return False
    header = file_storage.read(2)
    file_storage.seek(0)
    return header == _GZIP_MAGIC


def _persist_result(db_upload: MRIUpload, result: dict) -> None:
    """Write inference result to DB, update upload status, populate result cache."""
    seg_result = SegmentationResult(
        upload_id=db_upload.id,
        model_name=result["model_name"],
    )
    seg_result.metrics = result.get("metrics", {})
    seg_result.images  = {
        "mri_b64":       result.get("mri_b64"),
        "pred_b64":      result.get("pred_b64"),
        "gt_b64":        result.get("gt_b64"),
        "has_gt":        result.get("has_gt", False),
        "multiview_b64": result.get("multiview_b64"),
    }
    db.session.add(seg_result)
    db_upload.status = "done"
    db.session.commit()

    _result_cache[db_upload.id] = result


def _persist_comparison(db_upload: MRIUpload, result: dict) -> None:
    """Write comparison result to DB and populate compare cache."""
    seg_result = SegmentationResult(
        upload_id=db_upload.id,
        model_name="comparison",
    )
    seg_result.metrics = {
        "baseline": result.get("metrics_baseline", {}),
        "nnunet":   result.get("metrics_nnunet", {}),
    }
    seg_result.images = {
        "mri_b64":               result.get("mri_b64"),
        "pred_baseline_b64":     result.get("pred_baseline_b64"),
        "pred_nnunet_b64":       result.get("pred_nnunet_b64"),
        "gt_b64":                result.get("gt_b64"),
        "has_gt":                result.get("has_gt", False),
        "multiview_baseline_b64": result.get("multiview_baseline_b64"),
        "multiview_nnunet_b64":   result.get("multiview_nnunet_b64"),
    }
    db.session.add(seg_result)
    db_upload.status = "done"
    db.session.commit()

    _compare_cache[db_upload.id] = result


# ── Index / upload form ────────────────────────────────────────────────────────

@user_bp.route("/", methods=["GET"])
def index():
    demo_cases = _list_demo_cases()
    total_done = MRIUpload.query.filter_by(status="done").count()
    recent = (MRIUpload.query
              .filter_by(status="done")
              .order_by(MRIUpload.id.desc())
              .limit(8).all())
    featured = _featured_case()
    return render_template("index.html", demo_cases=demo_cases, config=config, timing=_timing(),
                           total_done=total_done, recent=recent,
                           featured=featured, summary=results_summary.summary())


def _timing() -> dict:
    """Expected run times for the model dropdown, depending on whether a GPU is present."""
    import torch
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return {"baseline": "about 10 seconds", "nnunet": "about 20 seconds", "both": "about 30 seconds"}
    return {"baseline": "about 2 minutes", "nnunet": "about 1 minute", "both": "about 3 minutes"}


def _featured_case():
    """Most recent finished case with a saved mask, shown in the home-page viewer."""
    for up in (MRIUpload.query.filter_by(status="done")
               .order_by(MRIUpload.id.desc()).limit(20)):
        files = case_store.available(up.id)
        for key in ("pred_nnunet", "pred_baseline"):
            if files["flair"] and files[key]:
                return {"upload": up, "files": files, "overlay": key,
                        "focus": _focus_voxel(up.id, key[5:])}
    return None


def _focus_voxel(upload_id: int, model: str) -> str:
    """Centre of the predicted whole tumour, so the viewer opens on it."""
    import numpy as np
    mask = case_store.load_mask(upload_id, model)
    if mask is None or not (mask > 0).any():
        return ""
    return ",".join(str(int(round(c))) for c in np.argwhere(mask > 0).mean(axis=0))


def _list_demo_cases() -> list[str]:
    try:
        return sorted([d.name for d in config.DEMO_CASES_DIR.iterdir() if d.is_dir()])
    except Exception:
        return []


# ── Upload → queued inference → progress page ──────────────────────────────────

def _result_url(upload_id: int, mode: str) -> str:
    return url_for("user.compare" if mode == "both" else "user.results", upload_id=upload_id)


def _make_work(app, upload_id: int, patient_id: str, mode: str):
    """Build the job body: run inference on the stored case, then persist everything."""
    src = case_store.inputs_dir(upload_id)

    def work(progress):
        with app.app_context():
            db_upload = db.session.get(MRIUpload, upload_id)
            db_upload.status = "processing"
            db.session.commit()
            try:
                if mode == "both":
                    result = run_comparison_inference(upload_dir=src, patient_id=patient_id,
                                                      progress=progress)
                    case_store.save_mask(upload_id, "baseline", result.get("pred_baseline_array"),
                                         result.get("affine"))
                    case_store.save_mask(upload_id, "nnunet", result.get("pred_nnunet_array"),
                                         result.get("affine"))
                    _persist_comparison(db_upload, result)
                else:
                    result = run_inference(upload_dir=src, patient_id=patient_id,
                                           model_choice=mode, progress=progress)
                    case_store.save_mask(upload_id, mode, result.get("pred_array"),
                                         result.get("affine"))
                    _persist_result(db_upload, result)
                log_event("inference", f"case:{patient_id} model:{mode}")
                try:
                    case_store.make_thumbnail(upload_id)
                except Exception:          # a thumbnail must never fail the case
                    logger.exception("Thumbnail failed for case %s", upload_id)
            except Exception as exc:
                db.session.rollback()
                db_upload = db.session.get(MRIUpload, upload_id)
                db_upload.status = "error"
                db.session.commit()
                log_event("error", str(exc))
                raise

    return work


def _start_case(patient_id: str, src_dir: Path, mode: str):
    """Register the upload, copy its scans into the case folder, and queue inference."""
    db_upload = MRIUpload(filename=patient_id, status="queued")
    db.session.add(db_upload)
    db.session.commit()
    case_store.store_inputs(db_upload.id, src_dir, patient_id)
    app = current_app._get_current_object()
    inline = bool(app.config.get("TESTING") or app.config.get("SYNC_JOBS"))
    job = runner.submit(db_upload.id, mode, _make_work(app, db_upload.id, patient_id, mode),
                        run_inline=inline)
    return db_upload, job


@user_bp.route("/upload", methods=["POST"])
def upload():
    """
    Accept either:
        a) 4+ uploaded .nii.gz files (flair, t1, t1ce, t2 + optional seg), or
        b) a bundled demo case selected from the dropdown.
    Queue inference and redirect to the progress page (or straight to the
    result when jobs run inline, as in tests).
    """
    upload_dir: Path = current_app.config["UPLOAD_FOLDER"]
    upload_dir.mkdir(parents=True, exist_ok=True)

    model_choice = request.form.get("model_choice", "baseline").strip()
    if model_choice not in ("baseline", "nnunet", "both"):
        model_choice = "baseline"
    if model_choice in ("nnunet", "both") and "nnunet" not in config.ENABLED_MODELS:
        model_choice = "baseline"

    # ── Demo case path ─────────────────────────────────────────────────────────
    demo_pid = request.form.get("demo_case", "").strip()
    if demo_pid:
        patient_dir = config.DEMO_CASES_DIR / secure_filename(demo_pid)
        if not patient_dir.is_dir():
            flash(f"Demo case not found: {demo_pid}", "error")
            return redirect(url_for("user.index"))
        db_upload, job = _start_case(demo_pid, patient_dir, model_choice)
        return _after_submit(db_upload.id, job, model_choice)

    # ── File upload path ───────────────────────────────────────────────────────
    uploaded_files = request.files.getlist("nii_files")
    if not uploaded_files or all(f.filename == "" for f in uploaded_files):
        flash("Please upload .nii.gz files or select a demo case.", "error")
        return redirect(url_for("user.index"))

    for f in uploaded_files:
        if not _is_nii_gz(f):
            flash(
                f"Invalid file: '{f.filename}'. Only .nii.gz files are accepted.",
                "error",
            )
            return redirect(url_for("user.index"))

    session_dir = upload_dir / str(uuid.uuid4())[:8]
    session_dir.mkdir(parents=True, exist_ok=True)
    try:
        patient_id = None
        for f in uploaded_files:
            fname = secure_filename(f.filename)
            f.save(str(session_dir / fname))
            if fname.endswith("_flair.nii.gz"):
                patient_id = fname[: -len("_flair.nii.gz")]

        if patient_id is None:
            flash("Could not identify patient ID from filenames (expected *_flair.nii.gz).", "error")
            return redirect(url_for("user.index"))

        db_upload, job = _start_case(patient_id, session_dir, model_choice)
    finally:
        # The scans now live in the case folder; the temporary upload is removed (NFR11)
        shutil.rmtree(str(session_dir), ignore_errors=True)

    return _after_submit(db_upload.id, job, model_choice)


def _after_submit(upload_id: int, job, mode: str):
    if job.status == "done":
        return redirect(_result_url(upload_id, mode))
    if job.status == "error":
        flash("Inference failed. See server logs for details.", "error")
        return redirect(url_for("user.index"))
    return redirect(url_for("user.progress_page", upload_id=upload_id))


@user_bp.route("/progress/<int:upload_id>")
def progress_page(upload_id: int):
    db_upload = MRIUpload.query.get_or_404(upload_id)
    job = runner.get(upload_id)
    if job is not None and job.status == "done":
        return redirect(_result_url(upload_id, job.mode))
    if job is not None and job.status == "error":
        flash("Inference failed: " + (job.error or "see the server log"), "error")
        return redirect(url_for("user.index"))
    if job is None:
        if db_upload.status == "done":
            seg_result = SegmentationResult.query.filter_by(upload_id=upload_id).first()
            mode = "both" if seg_result and seg_result.model_name == "comparison" else "single"
            return redirect(_result_url(upload_id, mode))
        if db_upload.status in ("queued", "processing"):
            # The server restarted while this case was queued or running
            db_upload.status = "error"
            db.session.commit()
            flash("This case did not finish because the server restarted. Run it again.", "error")
        else:
            flash("Segmentation failed for this case. The server log has the details.", "error")
        return redirect(url_for("user.index"))
    return render_template("progress.html", upload=db_upload, job=job.as_dict(),
                           result_url=_result_url(upload_id, job.mode))


@user_bp.route("/api/progress/<int:upload_id>")
def progress_api(upload_id: int):
    job = runner.get(upload_id)
    if job is None:
        db_upload = MRIUpload.query.get_or_404(upload_id)
        return jsonify({"upload_id": upload_id,
                        "status": "done" if db_upload.status == "done" else "error",
                        "stage": "", "fraction": 1.0, "error": None,
                        "result_url": url_for("user.progress_page", upload_id=upload_id)})
    data = job.as_dict()
    data["result_url"] = _result_url(upload_id, job.mode)
    return jsonify(data)


@user_bp.route("/case/<int:upload_id>/thumb.png")
def case_thumbnail(upload_id: int):
    MRIUpload.query.get_or_404(upload_id)
    path = case_store.thumbnail_path(upload_id)
    if not path.exists():
        try:
            path = case_store.make_thumbnail(upload_id)
        except Exception:
            logger.exception("Thumbnail failed for case %s", upload_id)
            path = None
    if path is None or not path.exists():
        abort(404)
    return send_file(path, mimetype="image/png", max_age=3600)


@user_bp.route("/case/<int:upload_id>/<name>.nii.gz")
def case_file(upload_id: int, name: str):
    """Serve a scan or mask for the in-browser viewer."""
    MRIUpload.query.get_or_404(upload_id)
    try:
        path = case_store.view_path(upload_id, name)
    except ValueError:
        abort(404)
    if not path.exists():
        abort(404)
    return send_file(path, mimetype="application/gzip", max_age=3600)


# ── Results page ───────────────────────────────────────────────────────────────

@user_bp.route("/results/<int:upload_id>")
def results(upload_id: int):
    db_upload  = MRIUpload.query.get_or_404(upload_id)
    seg_result = SegmentationResult.query.filter_by(upload_id=upload_id).first()

    live_cache = bool(_result_cache.get(upload_id))
    cached = _result_cache.get(upload_id, {})
    if not cached and seg_result:
        cached = seg_result.images

    mri_b64       = cached.get("mri_b64")
    pred_b64      = cached.get("pred_b64")
    gt_b64        = cached.get("gt_b64")
    has_gt        = cached.get("has_gt", False)
    multiview_b64 = cached.get("multiview_b64")

    # Tumour sub-region volumes, from memory or from the saved mask
    model_key = "nnunet" if seg_result and seg_result.model_name.startswith("nnunet") else "baseline"
    pred_arr = cached.get("pred_array")
    if pred_arr is None:
        pred_arr = case_store.load_mask(upload_id, model_key)
    volumes = None
    if pred_arr is not None:
        volumes = {
            "wt":  int((pred_arr > 0).sum()),
            "tc":  int(((pred_arr == 1) | (pred_arr == 3)).sum()),
            "et":  int((pred_arr == 3).sum()),
            "ncr": int((pred_arr == 1).sum()),
            "ed":  int((pred_arr == 2).sum()),
        }

    return render_template(
        "results.html",
        upload=db_upload,
        result=seg_result,
        metrics=seg_result.metrics if seg_result else {},
        mri_b64=mri_b64,
        pred_b64=pred_b64,
        gt_b64=gt_b64,
        has_gt=has_gt,
        multiview_b64=multiview_b64,
        volumes=volumes,
        live_cache=live_cache,
        files=case_store.available(upload_id),
        model_key=model_key,
        focus=_focus_voxel(upload_id, model_key),
    )


# ── Comparison results page ───────────────────────────────────────────────────

@user_bp.route("/compare/<int:upload_id>")
def compare(upload_id: int):
    db_upload  = MRIUpload.query.get_or_404(upload_id)
    seg_result = SegmentationResult.query.filter_by(upload_id=upload_id).first()

    live_cache = bool(_compare_cache.get(upload_id))
    cached = _compare_cache.get(upload_id, {})
    if not cached and seg_result:
        cached = seg_result.images

    stored_metrics   = seg_result.metrics if seg_result else {}
    metrics_baseline = cached.get("metrics_baseline") or stored_metrics.get("baseline", {})
    metrics_nnunet   = cached.get("metrics_nnunet")   or stored_metrics.get("nnunet", {})

    return render_template(
        "compare.html",
        upload=db_upload,
        mri_b64=cached.get("mri_b64"),
        pred_baseline_b64=cached.get("pred_baseline_b64"),
        pred_nnunet_b64=cached.get("pred_nnunet_b64"),
        gt_b64=cached.get("gt_b64"),
        has_gt=cached.get("has_gt", False),
        metrics_baseline=metrics_baseline,
        metrics_nnunet=metrics_nnunet,
        model_name_baseline=cached.get("model_name_baseline", "baseline_unet"),
        model_name_nnunet=cached.get("model_name_nnunet", "nnunet"),
        multiview_baseline_b64=cached.get("multiview_baseline_b64"),
        multiview_nnunet_b64=cached.get("multiview_nnunet_b64"),
        multiview_compare_b64=cached.get("multiview_compare_b64"),
        live_cache=live_cache,
        files=case_store.available(upload_id),
        focus=_focus_voxel(upload_id, "nnunet") or _focus_voxel(upload_id, "baseline"),
    )


# ── Download predicted mask ────────────────────────────────────────────────────

@user_bp.route("/download/<int:upload_id>")
def download(upload_id: int):
    import io, os, tempfile
    import numpy as np
    import nibabel as nib

    fmt   = request.args.get("fmt",   "nii")   # ?fmt=png or ?fmt=nii
    model = request.args.get("model", "")      # ?model=baseline or ?model=nnunet (compare mode)

    # Determine which cache to use
    if model in ("baseline", "nnunet", "comparison"):
        cached = _compare_cache.get(upload_id)
        back_route = "user.compare"
    else:
        cached = _result_cache.get(upload_id)
        back_route = "user.results"

    db_upload = db.session.get(MRIUpload, upload_id)
    if fmt == "nii" and db_upload is not None:
        if model in ("baseline", "nnunet"):
            key = model
        else:
            seg_result = SegmentationResult.query.filter_by(upload_id=upload_id).first()
            key = "nnunet" if seg_result and seg_result.model_name.startswith("nnunet") else "baseline"
        path = case_store.view_path(upload_id, f"pred_{key}")
        if path.exists():
            return send_file(path, mimetype="application/gzip", as_attachment=True,
                             download_name=f"{db_upload.filename}_{key}_mask.nii.gz")

    # PNG download falls back to DB-stored base64 when the in-process cache is cold
    if not cached and fmt == "png":
        seg_result = SegmentationResult.query.filter_by(upload_id=upload_id).first()
        if seg_result:
            cached = seg_result.images

    if not cached:
        if fmt == "nii":
            flash("NIfTI mask is no longer in memory (session ended). Please re-run inference to download.", "error")
        else:
            flash("Result no longer in memory. Please re-run inference to download.", "error")
        return redirect(url_for(back_route, upload_id=upload_id))

    db_upload = MRIUpload.query.get_or_404(upload_id)

    if fmt == "png":
        import base64
        if model == "baseline":
            multiview = cached.get("multiview_baseline_b64")
            suffix = "_baseline_segmentation.png"
        elif model == "nnunet":
            multiview = cached.get("multiview_nnunet_b64")
            suffix = "_nnunet_segmentation.png"
        elif model == "comparison":
            multiview = cached.get("comparison_overview_b64")
            suffix = "_comparison_overview.png"
        else:
            multiview = cached.get("multiview_b64")
            suffix = "_segmentation.png"

        if not multiview:
            flash("PNG not available. Please re-run inference.", "error")
            return redirect(url_for(back_route, upload_id=upload_id))

        buf = io.BytesIO(base64.b64decode(multiview))
        buf.seek(0)
        return send_file(
            buf,
            mimetype="image/png",
            as_attachment=True,
            download_name=f"{db_upload.filename}{suffix}",
        )

    # NIfTI download
    if model == "baseline":
        pred_arr = cached.get("pred_baseline_array")
        suffix = "_baseline_mask.nii.gz"
    elif model == "nnunet":
        pred_arr = cached.get("pred_nnunet_array")
        suffix = "_nnunet_mask.nii.gz"
    else:
        pred_arr = cached.get("pred_array")
        suffix = "_pred_mask.nii.gz"

    if pred_arr is None:
        flash("Result no longer in memory. Please re-run inference to download.", "error")
        return redirect(url_for(back_route, upload_id=upload_id))

    nii = nib.Nifti1Image(pred_arr.astype(np.int16), affine=np.eye(4))
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as f:
        tmp_path = f.name
    try:
        nib.save(nii, tmp_path)
        buf = io.BytesIO(open(tmp_path, "rb").read())
    finally:
        os.unlink(tmp_path)

    buf.seek(0)
    return send_file(
        buf,
        mimetype="application/gzip",
        as_attachment=True,
        download_name=f"{db_upload.filename}{suffix}",
    )


# ── About page ─────────────────────────────────────────────────────────────────

@user_bp.route("/about")
def about():
    return render_template("about.html", summary=results_summary.summary())


# ── Help page ──────────────────────────────────────────────────────────────────

@user_bp.route("/help")
def help_page():
    return render_template("help.html", max_mb=config.FLASK_MAX_CONTENT_MB)
