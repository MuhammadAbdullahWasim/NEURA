#!/usr/bin/env bash
# Start the NEURA web app on Linux or macOS.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate brats_seg
python check_env.py --quiet
exec python run.py "$@"
