# NEURA: brain tumor segmentation with nnU-Net and a 3D U-Net

[![tests](https://github.com/MuhammadAbdullahWasim/NEURA/actions/workflows/tests.yml/badge.svg)](https://github.com/MuhammadAbdullahWasim/NEURA/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

NEURA segments gliomas in multi-modal brain MRI (BraTS 2021) into necrotic core, edema and enhancing tumor. It includes a 3D U-Net written from scratch, an nnU-Net v2 `3d_fullres` model, a reproducible held-out evaluation, and a web app with an interactive 3D viewer.

It started as a final year project (BS Computer Science, Virtual University of Pakistan, 2026) built on a 4 GB laptop GPU and free Kaggle T4 sessions.

![A rotating 3D brain with the predicted tumor in green and red](docs/demo.gif)

- **0.919 whole-tumor Dice** on 100 held-out patients with nnU-Net, and 0.897 with the 3D U-Net written from scratch
- **About 30 seconds** per scan for both models on a 4 GB laptop GPU
- **A web app** with live progress, a 3D viewer, per-case scores and mask downloads

![The NEURA home page: the live 3D brain with the predicted tumor, next to the upload actions](docs/design-variants/studio/home.png)

## Results

Two held-out test sets, never used for training or for any design decision:

- **Main**: 10 patients, the set reported since the original submission
- **Extended**: 100 further patients, drawn after every design choice was fixed

Dice (higher is better) and HD95 in mm (lower is better), mean over patients:

| Test set | Model | WT Dice | TC Dice | ET Dice | WT HD95 | TC HD95 | ET HD95 |
|---|---|---|---|---|---|---|---|
| Main (10) | nnU-Net 3d_fullres | 0.916 | 0.848 | 0.821 | 8.7 | 5.0 | 2.5 |
| Main (10) | 3D U-Net, fine-tuned | 0.907 | 0.817 | 0.768 | 9.4 | 5.5 | 39.3 |
| Main (10) | 3D U-Net, original weights | 0.721 | 0.727 | 0.631 | 27.6 | 24.0 | 24.4 |
| Extended (100) | nnU-Net 3d_fullres | 0.919 | 0.849 | 0.823 | 6.4 | 16.5 | 19.1 |
| Extended (100) | 3D U-Net, fine-tuned | 0.897 | 0.833 | 0.817 | 7.3 | 13.8 | 22.9 |
| Extended (100) | 3D U-Net, original weights | 0.758 | 0.716 | 0.679 | 22.7 | 30.9 | 37.9 |

WT is the whole tumor, TC the tumor core (necrotic core and enhancing tumor), ET the enhancing tumor. Per-patient scores are in [`logs/`](logs/).

HD95 follows the BraTS convention: a region missed entirely scores 373 mm, so a few misses move a mean a long way. On the extended set the 3D U-Net misses the enhancing tumor in 5 of 100 patients and nnU-Net in 4; median HD95 is 1.4 to 2.2 mm for both models in every region. On the main set the 3D U-Net's ET mean comes from one patient (BraTS2021_01520) where it predicted no enhancing tumor.

### What changed since the graded version

![One slice before the fix, after it, and the expert outline](docs/figures/comparison.png)

The submitted project reported a 3D U-Net at WT 0.248, TC 0.135, ET 0.132. Two things were wrong with that baseline, and both are fixed here.

**Inference only looked at the middle of the scan.** The network was trained on 64³ patches to fit 4 GB of VRAM, and at test time it predicted a single 64³ box from the centre of the volume and called everything else background. That box is 3% of the scan and holds 18% of the tumor on average, so even a perfect network would have averaged no more than about 0.30 WT Dice. [`models/sliding_window.py`](models/sliding_window.py) now slides the same window over the whole volume with 50% overlap and Gaussian blending, then drops detached blobs that contain no tumor core (threshold chosen on 15 other held-out patients). No retraining was needed for this step.

**Training rarely showed the network a tumor.** Patches were drawn uniformly at random, so most held only healthy tissue, and heavily weighted cross-entropy made up for it by pushing the network to over-call edema far from the real tumor. [`training/finetune_fg.py`](training/finetune_fg.py) continues training from the original checkpoint with the nnU-Net recipe scaled to a 4 GB GPU: half the patches centred on tumor, unweighted Dice plus cross-entropy, flips and intensity jitter, mixed precision, and model selection on full-volume validation Dice. On the 100-patient extended set this lifted the 3D U-Net from WT 0.758 to 0.897, TC 0.716 to 0.833 and ET 0.679 to 0.817. Validation mean Dice went from 0.718 to 0.820 (best at epoch 27 of 30, about 1.7 hours on an RTX 2050).

The old numbers can be reproduced with `--baseline-strategy centre`; they are kept in [`logs/model_comparison_centre_patch.csv`](logs/model_comparison_centre_patch.csv).

nnU-Net still leads, by 0.022 whole-tumor Dice on the extended set. Its remaining advantages are a patch about 9 times larger (128 × 160 × 112), deep supervision, much heavier augmentation, and about 14 times more training data seen (see the training budget on the app's About page).

## The web app

- **3D viewer** ([NiiVue](https://github.com/niivue/niivue)): axial, coronal and sagittal slices plus a 3D rendering. Scroll through slices, flip between the prediction and the ground truth (or between both models) at the same position, toggle each region, and change the overlay opacity.
- **Real progress**: uploads are queued, and the progress page shows each step as it happens (about 30 seconds for both models on an RTX 2050, a few minutes on a CPU).
- **Scores per case**: Dice, IoU and HD95 per region against the ground truth when you upload it, and the predicted tumor's makeup in cm³.
- **Case library**: recent cases with thumbnails of the slice through each tumor.
- **Downloads**: the predicted mask as `.nii.gz` in the space of your scans, ready for ITK-SNAP or 3D Slicer.
- **Five looks**: `studio` (default), `clinical`, `reading-room`, `research` and the `original`. Preview any page with `?theme=<name>`; see [docs/design-variants](docs/design-variants/).

| Case workspace | Progress | Comparison |
|---|---|---|
| ![](docs/design-variants/studio/results.png) | ![](docs/design-variants/studio/progress.png) | ![](docs/design-variants/studio/compare.png) |

## Quick start

Developed and tested on Windows 11 with Python 3.10; the test suite also runs on Linux in CI. A CUDA GPU is optional: on a laptop CPU the 3D U-Net takes about 2 minutes per scan and nnU-Net about 1 minute.

```bash
git clone https://github.com/MuhammadAbdullahWasim/NEURA.git && cd NEURA
scripts/setup.sh                      # Windows: scripts\setup.bat
python scripts/download_weights.py    # trained weights and 7 more demo patients
cp .env.example .env                  # set NEURA_SECRET_KEY and NEURA_ADMIN_PASSWORD
scripts/start.sh                      # Windows: scripts\start.bat
```

The app opens at http://127.0.0.1:5000. All ten main test patients are ready to try under **Try a BraTS demo case**: three come with the repository and the download step adds the other seven. The models never saw any of them during training. Good ones to start with:

| Demo patient | What it shows | nnU-Net Dice (WT / TC / ET) | 3D U-Net Dice (WT / TC / ET) |
|---|---|---|---|
| BraTS2021_01016 | a clear tumor that both models outline well | 0.970 / 0.979 / 0.941 | 0.956 / 0.973 / 0.943 |
| BraTS2021_01047 | a typical case | 0.944 / 0.928 / 0.782 | 0.931 / 0.923 / 0.807 |
| BraTS2021_01520 | a hard case: the 3D U-Net misses the tumor core, nnU-Net finds it | 0.970 / 0.883 / 0.385 | 0.869 / 0.015 / 0.000 |

The app skips nnU-Net's mirroring step to save time, so the scores you see can differ from this table by about 0.01. Scores for all ten are in [`logs/model_comparison.csv`](logs/model_comparison.csv).

Or with Docker (CPU, both models):

```bash
docker build -t neura .
docker run -p 7860:7860 -e NEURA_ADMIN_PASSWORD=change-me neura
```

[docs/huggingface-space.md](docs/huggingface-space.md) explains hosting the same image as a free Hugging Face Space.

### Data

Only the ten demo patients are shared here, three in [`flask_app/demo_cases/`](flask_app/demo_cases/README.md) and seven in the release, under CC BY 4.0 with credit to the BraTS 2021 authors. For the full dataset, download the Task 1 training data from the RSNA-ASNR-MICCAI BraTS 2021 challenge (Synapse) or the [Kaggle mirror](https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1) used for training, then set `BRATS_DATA_ROOT` to the folder of patient directories.

## Reproduce the numbers

```bash
python -m evaluation.comparison --hd95                         # main test set, both models
python -m evaluation.comparison --hd95 --test-set extended     # 100 further patients
python -m evaluation.comparison --baseline-strategy centre --skip-nnunet   # the graded baseline
python -m evaluation.comparison --baseline-checkpoint checkpoints/baseline_unet/best_model.pth --skip-nnunet
```

Both models were trained on the first 350 patients in name order (280 train and 70 validation for the 3D U-Net; nnU-Net fold 0). The main test set is `random.seed(42); random.sample(pool, 10)` over the remaining 901 patients: BraTS2021_00539, 00641, 00656, 00698, 00834, 01016, 01047, 01420, 01520 and 01525. The 15 patients used to tune the component filter and the 100 extended test patients are drawn from the same pool without overlap ([`evaluation/comparison.py`](evaluation/comparison.py)).

To repeat the fine-tune:

```bash
python -m training.cache --out <cache folder> --n 350     # about 10 GB, 10 minutes
python -m training.finetune_fg --cache <cache folder> --epochs 30 --val-every 3
```

## Tests

```bash
python -m unittest discover -s tests
```

They run on a CPU in a few seconds and need neither the weights nor the dataset.

## Repository layout

```
config.py              paths and constants; every setting can come from the environment
preprocessing/         NIfTI loading, brain-masked z-score, label remap 4 -> 3, augmentation
models/                3D U-Net (22.6M parameters), Dice + CE loss, sliding-window inference
training/              original training loop, preprocessing cache, tumor-focused fine-tune
nnunet_pipeline/       conversion to the nnU-Net v2 format, preprocessing and training wrappers
evaluation/            Dice, IoU, HD95, the comparison CLI and figures
flask_app/             the web app: job queue, case storage, routes, templates, 3D viewer
notebooks/             exploration, preprocessing demo, Kaggle training, evaluation
scripts/               setup, start, weight download, demo cases, release export
tests/                 route, inference and metric tests (CPU, no weights needed)
docs/                  figures, design variants, hosting notes
```

## Limitations

- Ten main test patients and one fold. The extended set gives a steadier estimate, but these are not BraTS leaderboard numbers, which use the official validation set.
- The 3D U-Net still sees only 64³ of context at a time; a larger patch or a second, coarser stage would be the next step.
- The Dockerfile and `scripts/setup.sh` follow the tested Windows setup but have not yet been run end to end on Linux; reports are welcome.
- Research and teaching code. It is not a medical device and must not be used for diagnosis or treatment.

## Citation

If you use this code, cite it via [CITATION.cff](CITATION.cff), and cite the data and method:

> U. Baid et al., "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification", arXiv:2107.02314, 2021.

> F. Isensee et al., "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation", Nature Methods 18, 203-211, 2021.

## License

Code under the MIT License, see [LICENSE](LICENSE). The demo scans are BraTS 2021 data under CC BY 4.0, see [their notice](flask_app/demo_cases/README.md). The bundled NiiVue viewer is under the BSD 2-Clause License (`flask_app/static/vendor/niivue/LICENSE`).
