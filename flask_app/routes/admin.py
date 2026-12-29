"""
admin.py: admin-only routes (login, dashboard, delete uploads, update model).

Routes
------
GET  /admin/login        : login form
POST /admin/login        : validates credentials and establishes session
GET  /admin/logout       : clears session
GET  /admin/dashboard    : lists all uploads and model status
POST /admin/delete/<id>  : deletes MRI upload record (NIfTI files already removed post-inference)
POST /admin/update_model : replaces the active checkpoint path
"""

from __future__ import annotations

import logging
from functools import wraps
from pathlib import Path

from flask import (
    Blueprint, flash, redirect, render_template,
    request, session, url_for,
)
from werkzeug.security import check_password_hash

import sys
_proj = Path(__file__).resolve().parent.parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

from flask_app.db.database import (
    Admin, AppLog, MRIUpload, ModelRegistry,
    SegmentationResult, db, log_event,
)

logger = logging.getLogger("admin_routes")
admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


# ── Auth guard ─────────────────────────────────────────────────────────────────

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("admin_logged_in"):
            flash("Admin login required.", "warning")
            return redirect(url_for("admin.login"))
        return f(*args, **kwargs)
    return decorated


# ── Login / logout ─────────────────────────────────────────────────────────────

@admin_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        admin = Admin.query.filter_by(username=username).first()
        if admin and check_password_hash(admin.password_hash, password):
            session["admin_logged_in"] = True
            session["admin_username"]  = username
            log_event("admin_login", f"user:{username}")
            flash(f"Welcome, {username}.", "success")
            return redirect(url_for("admin.dashboard"))

        flash("Invalid username or password.", "error")
        log_event("admin_login_failed", f"user:{username}")

    return render_template("admin/login.html")


@admin_bp.route("/logout")
@admin_required
def logout():
    session.clear()
    flash("Logged out.", "info")
    return redirect(url_for("admin.login"))


# ── Dashboard ──────────────────────────────────────────────────────────────────

@admin_bp.route("/dashboard")
@admin_required
def dashboard():
    uploads = MRIUpload.query.order_by(MRIUpload.uploaded_at.desc()).all()
    models  = ModelRegistry.query.all()
    logs    = AppLog.query.order_by(AppLog.created_at.desc()).limit(50).all()
    return render_template(
        "admin/dashboard.html",
        uploads=uploads,
        models=models,
        logs=logs,
    )


# ── Delete upload record ───────────────────────────────────────────────────────

@admin_bp.route("/delete/<int:upload_id>", methods=["POST"])
@admin_required
def delete_upload(upload_id: int):
    """
    Delete the MRIUpload record, its SegmentationResult, and the case folder
    (scans and predicted masks kept for the viewer).
    """
    from flask_app import case_store

    db_upload = MRIUpload.query.get_or_404(upload_id)
    case_store.delete_case(upload_id)

    seg_result = SegmentationResult.query.filter_by(upload_id=upload_id).first()
    if seg_result:
        db.session.delete(seg_result)

    db.session.delete(db_upload)
    db.session.commit()

    log_event("delete", f"upload_id:{upload_id}")
    flash(f"Upload record #{upload_id} deleted.", "success")
    return redirect(url_for("admin.dashboard"))


# ── Update model checkpoint ────────────────────────────────────────────────────

@admin_bp.route("/update_model", methods=["POST"])
@admin_required
def update_model():
    """
    Accept a new checkpoint path via form and update the active ModelRegistry entry.
    Only accepts paths that exist on the local filesystem.
    """
    new_ckpt = request.form.get("checkpoint_path", "").strip()
    model_name = request.form.get("model_name", "baseline_unet").strip()

    if not new_ckpt:
        flash("Checkpoint path cannot be empty.", "error")
        return redirect(url_for("admin.dashboard"))

    ckpt_path = Path(new_ckpt)
    if not ckpt_path.exists():
        flash(f"File not found: {new_ckpt}", "error")
        return redirect(url_for("admin.dashboard"))

    # Deactivate all existing entries for this model name, then insert the new active entry
    ModelRegistry.query.filter_by(name=model_name).update({"is_active": False})
    db.session.add(ModelRegistry(name=model_name, checkpoint=str(ckpt_path), is_active=True))
    db.session.commit()

    # Flush the in-process model cache so the next inference loads the updated weights
    from flask_app.inference.predictor import _model_cache
    _model_cache.clear()

    log_event("model_update", f"model:{model_name} ckpt:{new_ckpt}")
    flash(f"Model '{model_name}' updated to: {new_ckpt}", "success")
    return redirect(url_for("admin.dashboard"))
