@echo off
setlocal
cd /d "%~dp0"
if not exist "tools\install_semantic_model.py" goto install_failed
if exist ".venv\Scripts\python.exe" goto install_models
python -c "import sys; sys.exit(not sys.version_info >= (3, 10))" >nul 2>nul
if not errorlevel 1 (
    python -m venv .venv
    if errorlevel 1 goto install_failed
    goto install_models
)
py -3 -c "import sys; sys.exit(not sys.version_info >= (3, 10))" >nul 2>nul
if errorlevel 1 goto install_failed
py -3 -m venv .venv
if errorlevel 1 goto install_failed

:install_models
".venv\Scripts\python.exe" -m pip install -r requirements-semantic.txt
if errorlevel 1 goto install_failed
".venv\Scripts\python.exe" tools\install_semantic_model.py --with-similarity
if errorlevel 1 goto install_failed
echo Models ready. Stop any running On Record server, then double-click Launch On Record.cmd.
pause
exit /b 0

:install_failed
echo Model setup could not finish. See the message above or continue with Launch On Record.cmd.
pause
exit /b 1
