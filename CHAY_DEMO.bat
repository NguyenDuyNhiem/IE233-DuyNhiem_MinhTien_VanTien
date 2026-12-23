@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
set "ROOT=%~dp0"
set "APP=%ROOT%source_code\06_demo_streamlit.py"
set "REQ_FILE=%ROOT%requirements_demo.txt"
if not exist "%REQ_FILE%" set "REQ_FILE=%ROOT%requirements.txt"
set "VENV_DIR=%ROOT%.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if not exist "%APP%" (
    echo [LOI] Khong tim thay "%APP%".
    if "%NO_PAUSE%"=="" pause
    exit /b 1
)

set "PY_CMD="
if exist "%VENV_PY%" (
    set PY_CMD="%VENV_PY%"
) else (
    for %%C in ("py -3.12" "py -3.11" "py -3.10" "python" "py -3") do if not defined PY_CMD (
        %%~C -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1 && set "PY_CMD=%%~C"
    )
    if not defined PY_CMD (
        for %%C in ("python" "py -3") do if not defined PY_CMD (
            %%~C -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>&1 && set "PY_CMD=%%~C"
        )
    )
)

if not defined PY_CMD (
    echo [LOI] Khong tim thay Python 3.10 - 3.12. Vui long cai Python 3.12 tu python.org.
    if "%NO_PAUSE%"=="" pause
    exit /b 1
)

set "CHECK_CODE=import importlib.metadata as md, importlib.util, re, sys; mods=('streamlit','plotly','tensorflow','pandas','numpy'); ok=all(importlib.util.find_spec(m) is not None for m in mods); ver=tuple(int(x) for x in re.findall(r'\d+', md.version('streamlit'))[:2]) if ok else (0,0); sys.exit(0 if (ok and ver >= (1, 50)) else 1)"

echo [IE233 Demo] Kiem tra moi truong Python va thu vien...
!PY_CMD! -c "%CHECK_CODE%" >nul 2>&1
if not !ERRORLEVEL! EQU 0 (
    if not exist "%VENV_PY%" (
        echo [IE233 Demo] Chua co du thu vien. Dang tu tao moi truong ao .venv...
        !PY_CMD! -m venv "%VENV_DIR%"
        if not !ERRORLEVEL! EQU 0 (
            echo [LOI] Khong tao duoc .venv. Neu gap WinError 206, chep thu muc ra duong dan ngan nhu C:\IE233_Demo.
            if "%NO_PAUSE%"=="" pause
            exit /b 1
        )
    )
    set PY_CMD="%VENV_PY%"
    echo [IE233 Demo] Dang cai 5 goi can thiet cho demo tu requirements_demo.txt...
    "%VENV_PY%" -m pip install -r "%REQ_FILE%"
    if not !ERRORLEVEL! EQU 0 (
        echo [LOI] Cai dat that bai. Kiem tra ket noi mang, dung Python 3.10 - 3.12; neu gap WinError 206, chep thu muc ra duong dan ngan.
        if "%NO_PAUSE%"=="" pause
        exit /b 1
    )
)

if "%~1"=="--check-only" (
    echo [IE233 Demo] Check OK: Python=!PY_CMD!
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
    !PY_CMD! -X utf8 -m streamlit run "%APP%" --server.address=127.0.0.1 %EXTRA_ARGS% %*
    set "RC=!ERRORLEVEL!"
    popd
) else (
    set "PORT="
    for /L %%P in (8501,1,8520) do if not defined PORT (
        !PY_CMD! -c "import socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1); s.bind(('127.0.0.1',%%P)); s.close()" >nul 2>&1 && set "PORT=%%P"
    )
    if not defined PORT set "PORT=8501"
    echo [IE233 Demo] Khoi chay tai http://127.0.0.1:!PORT! ...
    pushd "%ROOT%"
    !PY_CMD! -X utf8 -m streamlit run "%APP%" --server.address=127.0.0.1 --server.port=!PORT! %EXTRA_ARGS% %*
    set "RC=!ERRORLEVEL!"
    popd
)

if not "!RC!"=="0" (
    echo [LOI] Demo dung voi ma loi !RC!.
    if "%NO_PAUSE%"=="" pause
)
exit /b !RC!
