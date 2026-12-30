@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup_windows.cmd first.
  exit /b 1
)
".venv\Scripts\python.exe" -m unittest discover -s tests -v
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" verify_models.py
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" verify_explanations.py
if errorlevel 1 exit /b 1
echo Local verification completed successfully.
