#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$ROOT/source_code/06_demo_streamlit.py"
REQ_FILE="$ROOT/requirements_demo.txt"
[[ -f "$REQ_FILE" ]] || REQ_FILE="$ROOT/requirements.txt"
VENV_DIR="$ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python"
[[ -x "$VENV_PY" ]] || VENV_PY="$VENV_DIR/Scripts/python.exe"

if [[ ! -f "$APP" ]]; then
    echo "[LOI] Khong tim thay $APP."
    exit 1
fi

PY_EXE=""
if [[ -x "$VENV_PY" ]]; then
    PY_EXE="$VENV_PY"
else
    for cand in python3.12 python3.11 python3.10 python3 python; do
        if command -v "$cand" >/dev/null 2>&1; then
            if "$cand" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >/dev/null 2>&1; then
                PY_EXE="$cand"
                break
            fi
        fi
    done
    if [[ -z "$PY_EXE" ]]; then
        for cand in python3 python; do
            if command -v "$cand" >/dev/null 2>&1; then
                if "$cand" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" >/dev/null 2>&1; then
                    PY_EXE="$cand"
                    break
                fi
            fi
        done
    fi
fi

if [[ -z "$PY_EXE" ]]; then
    echo "[LOI] Khong tim thay Python 3.10 - 3.12. Hay cai Python 3.12 (vd: brew install python@3.12)."
    exit 1
fi

CHECK_CODE="import importlib.metadata as md, importlib.util, re, sys; mods=('streamlit','plotly','tensorflow','pandas','numpy'); ok=all(importlib.util.find_spec(m) is not None for m in mods); ver=tuple(int(x) for x in re.findall(r'\d+', md.version('streamlit'))[:2]) if ok else (0,0); sys.exit(0 if (ok and ver >= (1, 50)) else 1)"

echo "[IE233 Demo] Kiem tra moi truong Python va thu vien..."
if ! "$PY_EXE" -c "$CHECK_CODE" >/dev/null 2>&1; then
    if [[ ! -x "$VENV_PY" ]]; then
        echo "[IE233 Demo] Chua co du thu vien. Dang tu tao moi truong ao .venv..."
        "$PY_EXE" -m venv "$VENV_DIR"
        VENV_PY="$VENV_DIR/bin/python"
        [[ -x "$VENV_PY" ]] || VENV_PY="$VENV_DIR/Scripts/python.exe"
    fi
    PY_EXE="$VENV_PY"
    echo "[IE233 Demo] Dang cai 5 goi can thiet cho demo tu $(basename "$REQ_FILE")..."
    "$PY_EXE" -m pip install -r "$REQ_FILE"
fi

if [[ "${1:-}" == "--check-only" ]]; then
    echo "[IE233 Demo] Check OK: Python=$PY_EXE"
    exit 0
fi

HAS_PORT=0
HAS_HEADLESS=0
for arg in "$@"; do
    case "$arg" in
        --server.port|--server.port=*) HAS_PORT=1 ;;
        --server.headless|--server.headless=*) HAS_HEADLESS=1 ;;
    esac
done

EXTRA_ARGS=()
if [[ "$HAS_HEADLESS" -eq 0 ]]; then
    EXTRA_ARGS+=("--server.headless=false")
fi

cd "$ROOT"
if [[ "$HAS_PORT" -eq 1 ]]; then
    echo "[IE233 Demo] Khoi chay demo..."
    exec "$PY_EXE" -X utf8 -m streamlit run "$APP" --server.address=127.0.0.1 "${EXTRA_ARGS[@]}" "$@"
else
    PORT="$("$PY_EXE" -c "
import socket
for p in range(8501, 8521):
    with socket.socket() as s:
        try:
            s.bind(('127.0.0.1', p))
            print(p)
            break
        except OSError:
            pass
else:
    print(8501)
")"
    echo "[IE233 Demo] Khoi chay tai http://127.0.0.1:${PORT} ..."
    exec "$PY_EXE" -X utf8 -m streamlit run "$APP" --server.address=127.0.0.1 --server.port="$PORT" "${EXTRA_ARGS[@]}" "$@"
fi
