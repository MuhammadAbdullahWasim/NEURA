"""
flask_app - Brain Tumor Segmentation web application package.

Entry point: flask_app/app.py  (create_app factory)

Blueprints
----------
user_bp  : upload, results, download, help
admin_bp : login, dashboard, delete, model update

Database : SQLite via SQLAlchemy (flask_app/db/database.py)
Inference: flask_app/inference/predictor.py
"""
