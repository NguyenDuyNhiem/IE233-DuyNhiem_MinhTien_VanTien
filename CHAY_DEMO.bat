@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
set "ROOT=%~dp0"
set "APP=%ROOT%source_code\06_demo_streamlit.py"

if not exist "%APP%" (
    echo [LOI] Khong tim thay "%APP%".
    if "%NO_PAUSE%"=="" pause
    exit /b 1
)

set "PY_EXE="
set "PY_ARGS="
if exist "%ROOT%.venv\Scripts\python.exe" (
    set "PY_EXE=%ROOT%.venv\Scripts\python.exe"
) else (
    python -c "import sys" >nul 2>&1
    if !ERRORLEVEL! EQU 0 (
        set "PY_EXE=python"
    ) else (
        py -3 -c "import sys" >nul 2>&1
        if !ERRORLEVEL! EQU 0 (
            set "PY_EXE=py"
            set "PY_ARGS=-3"
        )
    )
)

if "%PY_EXE%"=="" (
    echo [LOI] Khong tim thay Python trong PATH hoac .venv.
    if "%NO_PAUSE%"=="" pause
    exit /b 1
)

echo [IE233 Demo] Kiem tra thu vien Streamlit, Plotly va TensorFlow...
"%PY_EXE%" %PY_ARGS% -c "import importlib.util, sys; mods=('streamlit','plotly','tensorflow','pandas','numpy'); sys.exit(1 if any(importlib.util.find_spec(m) is None for m in mods) else 0)" >nul 2>&1
if not !ERRORLEVEL! EQU 0 (
    echo [IE233 Demo] Thieu thu vien can thiet. Dang cai dat tu requirements.txt...
    "%PY_EXE%" %PY_ARGS% -m pip install -r "%ROOT%requirements.txt"
    if not !ERRORLEVEL! EQU 0 (
        echo [LOI] Cai dat thu vien that bai. Neu gap WinError 206 do duong dan dai, hay tao venv ngan hoac bat LongPathsEnabled.
        if "%NO_PAUSE%"=="" pause
        exit /b 1
    )
)

if "%~1"=="--check-only" (
    echo [IE233 Demo] Check OK: Python=%PY_EXE% %PY_ARGS%
    exit /b 0
)

echo [IE233 Demo] Khoi chay tai http://127.0.0.1:8501 ...
pushd "%ROOT%"
set "HAS_PORT="
echo(%* | findstr /I /C:"--server.port" >nul && set "HAS_PORT=1"
if defined HAS_PORT (
    "%PY_EXE%" %PY_ARGS% -X utf8 -m streamlit run "%APP%" --server.address=127.0.0.1 %*
) else (
    "%PY_EXE%" %PY_ARGS% -X utf8 -m streamlit run "%APP%" --server.address=127.0.0.1 --server.port=8501 %*
)
set "RC=!ERRORLEVEL!"
popd

if not "!RC!"=="0" (
    echo [LOI] Demo dung voi ma loi !RC!.
    if "%NO_PAUSE%"=="" pause
)
exit /b !RC!
