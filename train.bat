@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run setup.bat first.
 pause
 exit /b 1
)
call .venv\Scripts\activate.bat
if not exist "data\v3_training_daily.csv" (
 echo Preparing historical forecast training data...
 python -m src.prepare_training_data
 if errorlevel 1 (
  echo Data preparation failed. Check internet connection and try again.
  pause
  exit /b 1
 )
)
python -m src.train --epochs 10
if errorlevel 1 (
 echo V3 training failed. Check logs\v3_training.log
 pause
 exit /b 1
)
echo V3 model training complete. Run run.bat.
pause
