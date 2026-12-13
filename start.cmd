@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv\Scripts\python.exe not found. Create .venv and install dependencies first.
    exit /b 1
)

".venv\Scripts\python.exe" -m streamlit run app.py %*
endlocal
