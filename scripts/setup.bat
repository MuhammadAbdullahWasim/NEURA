@echo off
:: =============================================================================
:: NEURA - Brain Tumor Segmentation - Environment Setup
:: Run this ONCE on a new machine to create the conda environment.
:: Requires: Anaconda/Miniconda + CUDA 11.8 drivers
:: =============================================================================

cd /d "%~dp0.."
echo.
echo ============================================================
echo  NEURA - Environment Setup
echo ============================================================
echo.

where conda >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Anaconda or Miniconda not found on PATH.
    echo         Install Miniconda from https://docs.conda.io/en/latest/miniconda.html
    echo         then run this script from a fresh Command Prompt window.
    pause
    exit /b 1
)

:: Step 1: Create conda environment
echo [1/4] Creating conda environment (brats_seg, Python 3.10)...
call conda env create -f environment.yml
if errorlevel 1 (
    echo.
    echo [WARN] Environment may already exist. Trying to update instead...
    call conda env update -f environment.yml --prune
)

:: Step 2: Install PyTorch with CUDA 11.8
echo.
echo [2/4] Installing PyTorch 2.1.2 with CUDA 11.8...
call conda activate brats_seg
if errorlevel 1 (
    echo [ERROR] Could not activate the brats_seg conda environment.
    echo         If you just installed Anaconda, close this window and run
    echo         "conda init cmd.exe" once from Anaconda Prompt, then retry.
    pause
    exit /b 1
)
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 (
    echo [ERROR] PyTorch install failed. Check your internet connection.
    pause
    exit /b 1
)

:: Step 3: Install remaining dependencies
echo.
echo [3/4] Installing remaining dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] requirements.txt install failed.
    pause
    exit /b 1
)

:: Step 4: Install nnunetv2 last
echo.
echo [4/4] Installing nnunetv2 2.5.2...
pip install nnunetv2==2.5.2
if errorlevel 1 (
    echo [ERROR] nnunetv2 install failed.
    pause
    exit /b 1
)

:: Verify
echo.
echo ============================================================
echo  Verifying installation...
echo ============================================================
python check_env.py

echo.
echo Setup complete. Run scripts\start.bat to launch the app.
pause
