"""
app.py: Flask application factory for the BraTS segmentation web app.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import logging
import sys
from pathlib import Path

from flask import Flask, render_template, request

_proj = Path(__file__).resolve().parent.parent
if str(_proj) not in sys.path:
    sys.path.insert(0, str(_proj))

import config
from flask_app.db.database import db, init_db
from flask_app.routes.user import user_bp
from flask_app.routes.admin import admin_bp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("flask_app")


_GF = "https://fonts.googleapis.com/css2?display=swap&family="
THEME_FONTS = {
    "studio":       _GF + "Geist:wght@400;500;600;700",
    "original":     _GF + "Inter:wght@400;500;600;700;800",
    "clinical":     _GF + "Figtree:wght@400;500;600;700&family=Noto+Sans:wght@400;500;600",
    "reading-room": _GF + "IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500",
    "research":     _GF + "Crimson+Pro:wght@500;600;700&family=Source+Sans+3:wght@400;600;700",
}


def create_app() -> Flask:
    """
    Application factory.

    Creates and configures the Flask app, initialises extensions,
    registers blueprints, and wires up error handlers.
    """
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    # ── Config ────────────────────────────────────────────────────────────────
    app.config["SECRET_KEY"]       = config.FLASK_SECRET_KEY
    app.config["UPLOAD_FOLDER"]    = config.FLASK_UPLOAD_FOLDER
    app.config["MAX_CONTENT_LENGTH"] = (
        config.FLASK_MAX_CONTENT_MB * 1024 * 1024
    )

    db_path = _proj / "flask_app" / "brats_app.db"
    app.config["SQLALCHEMY_DATABASE_URI"]        = f"sqlite:///{db_path}"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

    # ── Extensions ────────────────────────────────────────────────────────────
    db.init_app(app)

    with app.app_context():
        init_db()
        logger.info("Database initialised at %s", db_path)

    # ── Visual theme ──────────────────────────────────────────────────────────
    # NEURA_THEME picks the default; ?theme=<name> previews another and is
    # remembered in a cookie. Screenshots of each: docs/design-variants/.
    @app.context_processor
    def inject_theme():
        theme = request.args.get("theme") or request.cookies.get("neura_ui") or config.UI_THEME
        if theme not in config.UI_THEMES:
            theme = config.UI_THEME
        return {"ui_theme": theme, "ui_font_url": THEME_FONTS[theme]}

    @app.after_request
    def remember_theme(response):
        theme = request.args.get("theme")
        if theme in config.UI_THEMES:
            response.set_cookie("neura_ui", theme, max_age=60 * 60 * 24 * 90, samesite="Lax")
        return response

    # ── Blueprints ────────────────────────────────────────────────────────────
    app.register_blueprint(user_bp)
    app.register_blueprint(admin_bp)

    # ── Error handlers ────────────────────────────────────────────────────────
    @app.errorhandler(404)
    def not_found(e):
        return render_template("error.html", code=404, message="Page not found."), 404

    @app.errorhandler(413)
    def too_large(e):
        return render_template(
            "error.html", code=413,
            message=f"Upload too large. Maximum size is {config.FLASK_MAX_CONTENT_MB} MB."
        ), 413

    @app.errorhandler(500)
    def server_error(e):
        logger.exception("Unhandled server error")
        return render_template(
            "error.html", code=500,
            message="An internal server error occurred."
        ), 500

    logger.info("Flask app created. Upload folder: %s", config.FLASK_UPLOAD_FOLDER)
    return app


# ── Dev entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = create_app()
    app.run(debug=False, use_reloader=False, host="127.0.0.1", port=5000)
