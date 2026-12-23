@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
set "ROOT=%~dp0"
set "APP=%ROOT%source_code\06_demo_streamlit.py"
set "REQ_FILE=%ROOT%requirements_demo.txt"
if not exist "%REQ_FILE%" set "REQ_FILE=%ROOT%requirements.txt"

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
    echo [LOI] Khong tim thay Python 3.10 - 3.12 trong PATH hoac .venv.
    if "%NO_PAUSE%"=="" pause
    exit /b 1
)

echo [IE233 Demo] Kiem tra thu vien va phien ban Streamlit (^>=1.50)...
"%PY_EXE%" %PY_ARGS% -c "import importlib.metadata as md, importlib.util, re, sys; mods=('streamlit','plotly','tensorflow','pandas','numpy'); ok=all(importlib.util.find_spec(m) is not None for m in mods); ver=tuple(int(x) for x in re.findall(r'\d+', md.version('streamlit'))[:2]) if ok else (0,0); sys.exit(0 if (ok and ver >= (1, 50)) else 1)" >nul 2>&1
if not !ERRORLEVEL! EQU 0 (
    echo [IE233 Demo] Thieu thu vien hoac Streamlit cu hon 1.50. Dang cai dat tu requirements_demo.txt...
    "%PY_EXE%" %PY_ARGS% -m pip install -r "%REQ_FILE%"
    if not !ERRORLEVEL! EQU 0 (
        echo [LOI] Cai dat that bai. Kiem tra Python 3.10 - 3.12; neu gap WinError 206, tao venv ngan hoac bat LongPathsEnabled.
        if "%NO_PAUSE%"=="" pause
        exit /b 1
    )
)

if "%~1"=="--check-only" (
    echo [IE233 Demo] Check OK: Python=%PY_EXE% %PY_ARGS%
    exit /b 0
)

set "HAS_PORT="
set "HAS_HEADLESS="
echo(%* | findstr /I /C:"--server.port" >nul && set "HAS_PORT=1"
echo(%* | findstr /I /C:"--server.headless" >nul && set "HAS_HEADLESS=1"

set "EXTRA_ARGS="
if not defined HAS_HEADLESS set "EXTRA_ARGS=--server.headless=false"

if defined HAS_PORT (
    echo [IE233 Demo] Khoi chay demo...
    pushd "%ROOT%"
    "%PY_EXE%" %PY_ARGS% -X utf8 -m streamlit run "%APP%" --server.address=127.0.0.1 %EXTRA_ARGS% %*
    set "RC=!ERRORLEVEL!"
    popd
) else (
    set "PORT="
    for /L %%P in (8501,1,8520) do if not defined PORT (
        "%PY_EXE%" %PY_ARGS% -c "import socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1); s.bind(('127.0.0.1',%%P)); s.close()" >nul 2>&1 && set "PORT=%%P"
    )
    if not defined PORT set "PORT=8501"
    echo [IE233 Demo] Khoi chay tai http://127.0.0.1:!PORT! ...
    pushd "%ROOT%"
    "%PY_EXE%" %PY_ARGS% -X utf8 -m streamlit run "%APP%" --server.address=127.0.0.1 --server.port=!PORT! %EXTRA_ARGS% %*
    set "RC=!ERRORLEVEL!"
    popd
)

if not "!RC!"=="0" (
    echo [LOI] Demo dung voi ma loi !RC!.
    if "%NO_PAUSE%"=="" pause
)
exit /b !RC!
