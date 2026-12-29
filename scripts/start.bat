@echo off
:: =============================================================================
:: NEURA - Brain Tumor Segmentation - Launch Script
:: Double-click this to start the web application.
:: =============================================================================

cd /d "%~dp0.."
echo.
echo ============================================================
echo  NEURA - Brain Tumor Segmentation Web App
echo ============================================================
echo.

where conda >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Anaconda or Miniconda not found on PATH.
    echo         Run scripts\setup.bat first, or install Miniconda from
    echo         https://docs.conda.io/en/latest/miniconda.html
    pause
    exit /b 1
)

:: Activate environment
call conda activate brats_seg
if errorlevel 1 (
    echo [ERROR] Could not activate 'brats_seg' conda environment.
    echo         Run scripts\setup.bat first to create it.
    pause
    exit /b 1
)

:: Quick dependency check
echo Checking environment...
python check_env.py --quiet
if errorlevel 1 (
    echo.
    echo [ERROR] Environment check failed. Run scripts\setup.bat to fix dependencies.
    pause
    exit /b 1
)

:: Launch app
echo.
echo Starting NEURA. The browser will open automatically once the server is ready.
echo Press Ctrl+C to stop the server.
echo.
python run.py

pause
