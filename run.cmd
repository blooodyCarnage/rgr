@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" app.py
) else if exist ".runtime\Python\python.exe" (
  ".runtime\Python\python.exe" app.py
) else (
  python app.py
)
if errorlevel 1 pause
