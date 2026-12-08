@echo off
setlocal
cd /d "%~dp0"
if not exist "app.py" (
    echo Extract the ZIP first. Then run this file inside the extracted On Record folder.
    pause
    exit /b 1
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B app.py --open
    if errorlevel 1 pause
    exit /b
)
python -c "import sys; sys.exit(not sys.version_info >= (3, 10))" >nul 2>nul
if not errorlevel 1 (
    python -B app.py --open
    if errorlevel 1 pause
    exit /b
)
py -3 -c "import sys; sys.exit(not sys.version_info >= (3, 10))" >nul 2>nul
if not errorlevel 1 (
    py -3 -B app.py --open
    if errorlevel 1 pause
    exit /b
)
echo Python 3.10 or newer is required. See README.md.
pause
exit /b 1
