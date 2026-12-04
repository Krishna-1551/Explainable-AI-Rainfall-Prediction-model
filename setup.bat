@echo off
setlocal
cd /d "%~dp0"
echo ==========================================
echo Explainable Rainfall AI V3 - Setup
echo ==========================================
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Could not create virtual environment.
        echo Check Python is available with: python --version
        pause
        exit /b 1
    )
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo Installing CPU-only PyTorch...
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo CPU PyTorch installation failed. Use supported 64-bit Python and retry.
    pause
    exit /b 1
)
echo Installing V3 dependencies...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    pause
    exit /b 1
)
echo Setup completed. Next run train.bat.
pause
