"""
config.py: single source of truth for all project paths, hyperparameters, and constants.

Every path, label constant, and tunable hyperparameter is defined here.
No other module hardcodes a path or dataset constant; all imports come from config.

Environment detection happens at import time: ON_KAGGLE is set to True when running
inside a Kaggle notebook (/kaggle/working exists), False on the local Windows machine.
"""

import os
from pathlib import Path

# ── Windows / Anaconda OpenMP fix ─────────────────────────────────────────────
# Anaconda ships two OpenMP runtimes (Intel MKL + LLVM) which conflict when
# both PyTorch and numpy are loaded.  Setting this variable suppresses the
# crash on Windows; it has no effect on Linux / Kaggle.
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

# ── Environment detection ──────────────────────────────────────────────────────
# Drives all path and batch-size decisions below.
ON_KAGGLE: bool = os.path.exists('/kaggle/working')

# ── Project root: always the directory that contains this file ────────────────
# Using __file__ makes every derived path portable across machines and drives.
PROJECT_ROOT = Path(__file__).resolve().parent

# ── Kaggle / Local path split ──────────────────────────────────────────────────
if ON_KAGGLE:
    DATA_ROOT  = Path('/kaggle/input/brats-2021-task1/BraTS2021_Training_Data')
    OUTPUT_DIR = Path('/kaggle/working/checkpoints')
    SUBSET     = None       # use full 1251-patient dataset on Kaggle
    BATCH_SIZE = 2
else:
    # DATA_ROOT: set env var BRATS_DATA_ROOT to override (e.g. external drive).
    # Default assumes BraTS data lives in a sibling 'data/' folder; the Flask
    # web app does not need this path (it uses demo_cases/ instead).
    DATA_ROOT  = Path(os.environ.get(
        'BRATS_DATA_ROOT',
        str(PROJECT_ROOT / 'data' / 'BraTS2021_Training_Data'),
    ))
    OUTPUT_DIR = PROJECT_ROOT / 'checkpoints'
    SUBSET     = 20         # process only 20 patients locally for speed
    BATCH_SIZE = 1          # RTX 2050 has 4 GB VRAM; batch=1 is the safe limit

# ── Demo cases (held-out test set, bundled with the project) ──────────────────
# 10 patients from the held-out test set (indices > 350, never seen during training).
# Stored inside the project so the web app works without the full archive.
DEMO_CASES_DIR = PROJECT_ROOT / "flask_app" / "demo_cases"

# ── nnU-Net storage paths ──────────────────────────────────────────────────────
# nnunetv2 reads their locations from environment variables set below.
# nnunet_data/ lives inside the project root so the whole project is portable.
# These folders are only needed for training scripts (nnunet_pipeline/).
# The Flask web app uses pre-trained checkpoints in checkpoints/ and does NOT
# read from these directories at runtime.
NNUNET_RAW          = PROJECT_ROOT / 'nnunet_data' / 'nnUNet_raw'
NNUNET_PREPROCESSED = PROJECT_ROOT / 'nnunet_data' / 'nnUNet_preprocessed'
NNUNET_RESULTS      = PROJECT_ROOT / 'nnunet_data' / 'nnUNet_results'

NNUNET_DATASET_ID   = '001'
NNUNET_DATASET_NAME = f'Dataset{NNUNET_DATASET_ID}_BraTS2021'

# Inject nnU-Net env vars at import time so nnunetv2 CLI tools find the directories.
# setdefault means an already-exported system variable takes priority.
os.environ.setdefault('nnUNet_raw',          str(NNUNET_RAW))
os.environ.setdefault('nnUNet_preprocessed', str(NNUNET_PREPROCESSED))
os.environ.setdefault('nnUNet_results',      str(NNUNET_RESULTS))

# ── Checkpoint paths ───────────────────────────────────────────────────────────
# Baseline U-Net saved by training/trainer.py
# The fine-tuned 3D U-Net (training/finetune_fg.py) is used when present; it
# was chosen on validation Dice. The original weights remain the fallback.
_FT_CHECKPOINT = PROJECT_ROOT / 'checkpoints' / 'baseline_unet_fg' / 'best_model.pth'
ORIGINAL_BASELINE_CHECKPOINT = (PROJECT_ROOT / 'checkpoints' / 'baseline_unet' / 'best_model.pth'
                        if not ON_KAGGLE else OUTPUT_DIR / 'baseline_unet' / 'best_model.pth')
BASELINE_CHECKPOINT = Path(os.environ.get(
    'NEURA_BASELINE_CHECKPOINT',
    str(_FT_CHECKPOINT if _FT_CHECKPOINT.exists() else ORIGINAL_BASELINE_CHECKPOINT),
))

# nnU-Net checkpoints mirrored from nnUNet_results/ into the project checkpoints folder
NNUNET_3D_CHECKPOINT = (
    PROJECT_ROOT / 'checkpoints' / 'nnunet'
    / NNUNET_DATASET_NAME
    / 'nnUNetTrainer__nnUNetPlans__3d_fullres'
    / 'fold_0' / 'checkpoint_best.pth'
)
NNUNET_2D_CHECKPOINT = (
    PROJECT_ROOT / 'checkpoints' / 'nnunet'
    / NNUNET_DATASET_NAME
    / 'nnUNetTrainer__nnUNetPlans__2d'
    / 'fold_0' / 'checkpoint_best.pth'
)

# evaluation/comparison.py iterates this list in order and loads the FIRST checkpoint
# that exists on disk.  3D fullres is preferred; 2D is the local-training fallback.
# When a checkpoint is loaded, its variant name ('3d_fullres' or '2d') is printed
# so the comparison table clearly states which nnU-Net plan was evaluated.
NNUNET_CHECKPOINT_PRIORITY: list[tuple[str, Path]] = [
    ('3d_fullres', NNUNET_3D_CHECKPOINT),
    ('2d',         NNUNET_2D_CHECKPOINT),
]

# ── Log directory ──────────────────────────────────────────────────────────────
LOG_DIR = PROJECT_ROOT / 'logs'

# ── Dataset / modality constants ───────────────────────────────────────────────
# BraTS 2021 supplies four MRI modalities per patient.
# The order here matches the nnU-Net channel convention (_0000 … _0003).
MODALITIES     = ['flair', 't1', 't1ce', 't2']
NUM_MODALITIES = len(MODALITIES)   # 4

VOLUME_SHAPE = (240, 240, 155)     # H × W × D, isotropic 1 mm voxels

# nnU-Net channel suffix → modality name
NNUNET_CHANNEL_MAP: dict[str, str] = {
    '_0000': 'flair',
    '_0001': 't1',
    '_0002': 't1ce',
    '_0003': 't2',
}

# ── Segmentation label constants ───────────────────────────────────────────────
# Raw BraTS 2021 label values present in the .nii.gz segmentation masks.
# CRITICAL: There is NO label 3 in the raw data.  The sequence jumps from 2 to 4.
RAW_LABEL_BACKGROUND = 0   # everything outside the brain / non-tumor tissue
RAW_LABEL_NCR        = 1   # Necrotic and Non-Enhancing Tumor Core
RAW_LABEL_ED         = 2   # Peritumoral Edema (Infiltrating Tumor)
RAW_LABEL_ET         = 4   # Enhancing Tumor  ← no label 3 exists; gap is intentional

# Label remapping applied in preprocessing/encoder.py BEFORE one-hot encoding.
# Maps the non-contiguous raw labels to contiguous indices {0, 1, 2, 3} so that
# nn.CrossEntropyLoss and one-hot indexing work without special-casing label 4.
# Only label 4 changes; 0, 1, 2 are preserved.
LABEL_REMAP: dict[int, int] = {0: 0, 1: 1, 2: 2, 4: 3}
NUM_CLASSES: int = 4   # {0=background, 1=NCR, 2=ED, 3=ET} after remapping

# Tumor region definitions using REMAPPED label values.
# These are used exclusively in evaluation/metrics.py for Dice/IoU computation.
#   WT (Whole Tumor)    = NCR(1) + ED(2) + ET(3)  [corresponds to raw labels 1+2+4]
#   TC (Tumor Core)     = NCR(1) + ET(3)           [corresponds to raw labels 1+4]
#   ET (Enhancing Tumor)= ET(3) only               [corresponds to raw label 4]
REGION_LABELS: dict[str, list[int]] = {
    'WT': [1, 2, 3],
    'TC': [1, 3],
    'ET': [3],
}

# ── Baseline 3D U-Net architecture ─────────────────────────────────────────────
# Encoder channel progression (doubled at each block, capped at 512 in bottleneck)
UNET_BASE_CHANNELS = 32
UNET_DEPTH         = 4     # 4 encoder + bottleneck + 4 decoder blocks

# 3D input patch; 64³ comfortably fits in 4 GB VRAM at batch=1
PATCH_SIZE = (64, 64, 64)

# ── Training hyperparameters ───────────────────────────────────────────────────
EPOCHS        = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-5

# Combined loss: 0.5 * DiceLoss + 0.5 * CrossEntropyLoss
DICE_CE_RATIO = 0.5

VAL_SPLIT   = 0.2    # 80 % train / 20 % validation
RANDOM_SEED = 42

# ── Flask application configuration ───────────────────────────────────────────
# Secret key protects session cookies and CSRF tokens.
# Must be replaced with a long random string before any non-local deployment.
# Read from the environment. When unset, a random key is generated at start-up,
# which is safe but logs everyone out whenever the server restarts.
FLASK_SECRET_KEY = os.environ.get('NEURA_SECRET_KEY') or os.urandom(32).hex()

# Password for the first admin account, created on first start. When unset, a
# random password is generated and printed once to the server log.
ADMIN_USERNAME = os.environ.get('NEURA_ADMIN_USER', 'admin')
ADMIN_PASSWORD = os.environ.get('NEURA_ADMIN_PASSWORD')

# Where each case's scans and predicted masks are kept for the 3D viewer and
# downloads. Deleting a case in the admin panel removes its folder.
RESULTS_DIR = Path(os.environ.get('NEURA_RESULTS_DIR', str(PROJECT_ROOT / 'flask_app' / 'results')))

# Visual theme for the web app: studio | clinical | reading-room | research | original.
# Screenshots of each are in docs/design-variants/. ?theme=<name> previews one.
UI_THEMES = ('studio', 'clinical', 'reading-room', 'research', 'original')
UI_THEME = os.environ.get('NEURA_THEME', 'studio')

# Models offered in the web app, for example NEURA_MODELS=baseline to offer
# only the 3D U-Net on a host without nnunetv2 installed.
ENABLED_MODELS = tuple(m.strip() for m in os.environ.get('NEURA_MODELS', 'baseline,nnunet').split(',') if m.strip())

FLASK_UPLOAD_FOLDER  = PROJECT_ROOT / 'flask_app' / 'uploads'
FLASK_MAX_CONTENT_MB = 500   # maximum upload size in megabytes

# Only .nii.gz files are accepted (enforced by extension check + gzip magic bytes).
ALLOWED_EXTENSIONS = frozenset({'.nii.gz'})

# ── Flask NIfTI → PNG visualization ───────────────────────────────────────────
# The results page renders three panels: input MRI | predicted mask | ground truth.
# Each 3D NIfTI volume is converted to a 2D PNG by extracting one axial slice,
# rendering it with matplotlib, and encoding the figure as a base64 string that
# is embedded directly in the HTML template (no temporary PNG files on disk).
#
# AXIAL_SLICE_FRACTION controls which axial slice is shown:
#   0.5  → middle slice  (index = depth // 2)
#   0.4  → slightly anterior
# The same fraction is applied to all three panels for a consistent view.
AXIAL_SLICE_FRACTION = 0.5
