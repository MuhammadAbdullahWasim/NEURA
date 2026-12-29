#!/usr/bin/env bash
# Create the brats_seg environment on Linux or macOS.
# Installs the CUDA 11.8 build of PyTorch when an NVIDIA GPU is present,
# otherwise the CPU build (the 3D U-Net then takes about 2 minutes per scan).
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found. Install Miniconda: https://docs.conda.io/en/latest/miniconda.html" >&2
    exit 1
fi

echo "[1/4] Creating the brats_seg environment (Python 3.10)"
conda env create -f environment.yml || conda env update -f environment.yml --prune
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate brats_seg

echo "[2/4] Installing PyTorch 2.1.2"
if command -v nvidia-smi >/dev/null 2>&1; then
    pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
else
    pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu
fi

echo "[3/4] Installing the remaining dependencies"
pip install -r requirements.txt

echo "[4/4] Installing nnU-Net v2"
pip install nnunetv2==2.5.2

python check_env.py
echo "Done. Download the weights with: python scripts/download_weights.py"
echo "Then start the app with: scripts/start.sh"
