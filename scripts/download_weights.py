"""
download_weights.py: fetch the trained weights and extra demo scans from the GitHub release.

Downloads each file listed in the release's SHA256SUMS, checks its hash, and
puts it where config.py expects it. Nothing is overwritten unless --force.

The repository holds three demo patients. demo_cases.zip in the release adds
the other seven main test patients to the web app; skip it with --no-demo.

Usage:
    python scripts/download_weights.py
    python scripts/download_weights.py --release https://github.com/<owner>/<repo>/releases/download/v1.0
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Set NEURA_WEIGHTS_URL or pass --release to point at another release.
DEFAULT_RELEASE = os.environ.get(
    "NEURA_WEIGHTS_URL",
    "https://github.com/MuhammadAbdullahWasim/NEURA/releases/download/v1.0",
)

TARGETS = {
    "baseline_unet.pth": ROOT / "checkpoints" / "baseline_unet" / "best_model.pth",
    "baseline_unet_fg.pth": ROOT / "checkpoints" / "baseline_unet_fg" / "best_model.pth",
    "nnunet_3d_fullres_fold0.pth": ROOT / "checkpoints" / "nnunet" / "Dataset001_BraTS2021"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres" / "fold_0" / "checkpoint_best.pth",
}


DEMO_ZIP = "demo_cases.zip"
DEMO_DIR = ROOT / "flask_app" / "demo_cases"
DEMO_PATIENTS = ["00539", "00641", "00656", "00698", "00834", "01420", "01525"]
DEMO_MEMBER = re.compile(r"(BraTS2021_\d{5})/\1_(flair|t1|t1ce|t2|seg)\.nii\.gz")


def _demo_present() -> bool:
    return all(len(list((DEMO_DIR / f"BraTS2021_{p}").glob("*.nii.gz"))) == 5 for p in DEMO_PATIENTS)


def extract_demo_cases(archive: Path, dest: Path) -> int:
    """Unpack the demo scans into dest, refusing any file that is not a BraTS volume."""
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        bad = [n for n in names if not DEMO_MEMBER.fullmatch(n)]
        if bad:
            raise ValueError(f"unexpected file in {archive.name}: {bad[0]}")
        z.extractall(dest)
    return len(names)


def _fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", default=DEFAULT_RELEASE, help="Release download URL prefix")
    ap.add_argument("--force", action="store_true", help="Re-download files that already exist")
    ap.add_argument("--no-demo", action="store_true", help="Skip the seven extra demo patients (about 70 MB)")
    args = ap.parse_args()

    with urllib.request.urlopen(f"{args.release}/SHA256SUMS") as r:
        sums = dict(reversed(line.split()) for line in r.read().decode().splitlines() if line.strip())

    for name, digest in sums.items():
        is_demo = name == DEMO_ZIP
        dest = DEMO_DIR / DEMO_ZIP if is_demo else TARGETS.get(name)
        if dest is None or (is_demo and args.no_demo):
            continue
        if (_demo_present() if is_demo else dest.exists()) and not args.force:
            print(f"{name}: already present")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"{name}: downloading")
        _fetch(f"{args.release}/{name}", dest)
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        if got != digest:
            dest.unlink()
            print(f"{name}: checksum mismatch, file removed", file=sys.stderr)
            return 1
        if is_demo:
            extract_demo_cases(dest, DEMO_DIR)
            dest.unlink()
        print(f"{name}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
