"""
check_env.py: Verifies all required packages are installed and GPU is available.
Run standalone:  python check_env.py
Called by .bat files with --quiet flag (exit code 1 on any failure).
"""

from __future__ import annotations

import sys
import importlib

QUIET = "--quiet" in sys.argv

def _ok(msg: str) -> None:
    if not QUIET:
        print(f"  [OK]  {msg}")

def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")

def _section(title: str) -> None:
    if not QUIET:
        print(f"\n{title}")
        print("-" * 50)


REQUIRED = [
    ("torch",          "PyTorch"),
    ("torchvision",    "torchvision"),
    ("numpy",          "NumPy"),
    ("nibabel",        "NiBabel"),
    ("scipy",          "SciPy"),
    ("skimage",        "scikit-image"),
    ("pandas",         "pandas"),
    ("matplotlib",     "matplotlib"),
    ("flask",          "Flask"),
    ("flask_login",    "Flask-Login"),
    ("flask_wtf",      "Flask-WTF"),
    ("sqlalchemy",     "SQLAlchemy"),
    ("tqdm",           "tqdm"),
    ("SimpleITK",      "SimpleITK"),
    ("torchio",        "torchio"),
    ("nnunetv2",       "nnunetv2"),
]

OPTIONAL = [
    ("jupyter",        "Jupyter"),
    ("ipykernel",      "ipykernel"),
]

failures = []

_section("Core packages")
for mod, name in REQUIRED:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "?")
        _ok(f"{name} {ver}")
    except ImportError:
        _fail(f"{name}: NOT INSTALLED")
        failures.append(name)

_section("Optional packages (notebooks)")
for mod, name in OPTIONAL:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "?")
        _ok(f"{name} {ver}")
    except ImportError:
        if not QUIET:
            print(f"  [WARN] {name}: not installed (notebooks only)")

_section("GPU availability")
try:
    import torch
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem  = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
        _ok(f"CUDA available: {name} ({mem} GB VRAM)")
        if mem < 6:
            print(f"  [WARN] {mem} GB VRAM detected. nnU-Net 3D inference may be slow or fail (requires ~6 GB).")
    else:
        print("  [WARN] No CUDA GPU detected. nnU-Net inference will run on CPU (very slow).")
except ImportError:
    _fail("PyTorch not installed: cannot check GPU.")
    failures.append("GPU check")

if failures:
    print(f"\n[FAIL] {len(failures)} package(s) missing: {', '.join(failures)}")
    print("       Run setup.bat to install missing dependencies.")
    sys.exit(1)
else:
    if not QUIET:
        print("\n[OK] Environment is ready. Run 'Start NEURA.bat' to launch the app.")
    sys.exit(0)
