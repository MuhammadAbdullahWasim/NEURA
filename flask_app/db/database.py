"""
database.py - SQLAlchemy models for the BraTS segmentation web app.

Tables
------
User              : registered end-users (login optional for dev)
Admin             : admin accounts with hashed passwords
MRIUpload         : per-upload record (temp file path, status, timestamps)
SegmentationResult: output from inference (metrics JSON, mask path if saved)
Model             : active model registry (which checkpoint is loaded)
Log               : application event log (uploaded, inferred, deleted, error)

All tables use SQLite via Flask-SQLAlchemy.  Single-file DB lives at
  <PROJECT_ROOT>/flask_app/brats_app.db

Usage (inside app factory):
    from flask_app.db.database import db, init_db
    db.init_app(app)
    with app.app_context():
        init_db()
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import Text

db = SQLAlchemy()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── Models ─────────────────────────────────────────────────────────────────────

class User(db.Model):
    __tablename__ = "users"

    id         = db.Column(db.Integer, primary_key=True)
    username   = db.Column(db.String(64), unique=True, nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow)

    uploads = db.relationship("MRIUpload", backref="user", lazy=True)

    def __repr__(self) -> str:
        return f"<User {self.username}>"


class Admin(db.Model):
    __tablename__ = "admins"

    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(64), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at    = db.Column(db.DateTime, default=_utcnow)

    def __repr__(self) -> str:
        return f"<Admin {self.username}>"


class MRIUpload(db.Model):
    __tablename__ = "mri_uploads"

    id          = db.Column(db.Integer, primary_key=True)
    filename    = db.Column(db.String(256), nullable=False)
    status      = db.Column(db.String(32), default="pending")
    # status values: pending | processing | done | error
    uploaded_at = db.Column(db.DateTime, default=_utcnow)
    user_id     = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)

    result = db.relationship(
        "SegmentationResult", backref="upload", uselist=False, lazy=True
    )

    def __repr__(self) -> str:
        return f"<MRIUpload {self.filename} [{self.status}]>"


class SegmentationResult(db.Model):
    __tablename__ = "segmentation_results"

    id           = db.Column(db.Integer, primary_key=True)
    upload_id    = db.Column(db.Integer, db.ForeignKey("mri_uploads.id"), nullable=False)
    model_name   = db.Column(db.String(64), nullable=False)
    # JSON string: {"WT_dice": 0.87, "TC_dice": 0.81, "ET_dice": 0.74, ...}
    metrics_json = db.Column(Text, nullable=True)
    # Base64-encoded PNGs stored so results survive server restarts
    images_json  = db.Column(Text, nullable=True)
    created_at   = db.Column(db.DateTime, default=_utcnow)

    @property
    def metrics(self) -> dict:
        if self.metrics_json:
            return json.loads(self.metrics_json)
        return {}

    @metrics.setter
    def metrics(self, value: dict) -> None:
        self.metrics_json = json.dumps(value)

    @property
    def images(self) -> dict:
        if self.images_json:
            return json.loads(self.images_json)
        return {}

    @images.setter
    def images(self, value: dict) -> None:
        self.images_json = json.dumps(value)

    def __repr__(self) -> str:
        return f"<SegResult upload={self.upload_id} model={self.model_name}>"


class ModelRegistry(db.Model):
    __tablename__ = "models"

    id           = db.Column(db.Integer, primary_key=True)
    name         = db.Column(db.String(64), unique=True, nullable=False)
    checkpoint   = db.Column(db.String(512), nullable=False)
    is_active    = db.Column(db.Boolean, default=True)
    loaded_at    = db.Column(db.DateTime, default=_utcnow)

    def __repr__(self) -> str:
        return f"<Model {self.name} active={self.is_active}>"


class AppLog(db.Model):
    __tablename__ = "logs"

    id         = db.Column(db.Integer, primary_key=True)
    event      = db.Column(db.String(64), nullable=False)
    # event values: upload | inference | delete | error | model_update
    detail     = db.Column(Text, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow)

    def __repr__(self) -> str:
        return f"<Log {self.event} @ {self.created_at}>"


# ── Helpers ────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create all tables, run lightweight migrations, and seed the default admin."""
    db.create_all()
    _migrate_db()
    _seed_admin()


def _migrate_db() -> None:
    """Add any columns introduced after the initial schema without dropping data."""
    from sqlalchemy import text
    with db.engine.connect() as conn:
        for col in ("images_json",):
            try:
                conn.execute(text(
                    f"ALTER TABLE segmentation_results ADD COLUMN {col} TEXT"
                ))
                conn.commit()
            except Exception:
                pass  # column already exists


def _seed_admin() -> None:
    """
    Create the first admin account if none exists.

    The username and password come from NEURA_ADMIN_USER and
    NEURA_ADMIN_PASSWORD. Without a password, a random one is generated and
    written once to the server log, so no deployment ships with admin/admin.
    """
    import logging
    import secrets
    import config
    from werkzeug.security import generate_password_hash

    if Admin.query.count() == 0:
        password = config.ADMIN_PASSWORD
        if not password:
            password = secrets.token_urlsafe(12)
            logging.getLogger("flask_app").warning(
                "Created admin account '%s' with generated password: %s "
                "(set NEURA_ADMIN_PASSWORD to choose your own)",
                config.ADMIN_USERNAME, password,
            )
        admin = Admin(
            username=config.ADMIN_USERNAME,
            password_hash=generate_password_hash(password),
        )
        db.session.add(admin)
        db.session.commit()


def log_event(event: str, detail: str = "") -> None:
    """Append an event row to the AppLog table."""
    entry = AppLog(event=event, detail=detail)
    db.session.add(entry)
    db.session.commit()
