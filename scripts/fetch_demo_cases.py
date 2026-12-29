"""
fetch_demo_cases.py: copy BraTS patients into flask_app/demo_cases/.

The ten main test patients come with the repository and its release (see
download_weights.py). Once you have BraTS 2021, use this to add any other
patients to the web app's demo dropdown.

Usage:
    python scripts/fetch_demo_cases.py --data /path/to/BraTS2021_Training_Data
    python scripts/fetch_demo_cases.py --data ... BraTS2021_00539 BraTS2021_01420
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_PATIENTS = [
    "BraTS2021_00539", "BraTS2021_00641", "BraTS2021_00656", "BraTS2021_00698", "BraTS2021_00834",
    "BraTS2021_01016", "BraTS2021_01047", "BraTS2021_01420", "BraTS2021_01520", "BraTS2021_01525",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("patients", nargs="*", default=TEST_PATIENTS)
    ap.add_argument("--data", default=os.environ.get("BRATS_DATA_ROOT"),
                    help="BraTS2021_Training_Data folder (default: $BRATS_DATA_ROOT)")
    args = ap.parse_args()
    if not args.data:
        ap.error("pass --data or set BRATS_DATA_ROOT")

    src_root = Path(args.data)
    dst_root = ROOT / "flask_app" / "demo_cases"
    dst_root.mkdir(parents=True, exist_ok=True)
    for pid in args.patients:
        src = src_root / pid
        if not src.is_dir():
            print(f"{pid}: not found in {src_root}", file=sys.stderr)
            continue
        dst = dst_root / pid
        dst.mkdir(exist_ok=True)
        for f in src.glob(f"{pid}_*.nii.gz"):
            shutil.copyfile(f, dst / f.name)
        print(f"{pid}: copied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
