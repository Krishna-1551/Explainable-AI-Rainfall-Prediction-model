@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run setup.bat first.
 pause
 exit /b 1
)
call .venv\Scripts\activate.bat
python -m src.prepare_training_data
if errorlevel 1 (
 echo Historical forecast data download failed. Check internet and logs.
 pause
 exit /b 1
)
echo Historical forecast dataset created.
pause
