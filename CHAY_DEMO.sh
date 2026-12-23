#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$ROOT/source_code/06_demo_streamlit.py"
REQ_FILE="$ROOT/requirements_demo.txt"
if [[ ! -f "$REQ_FILE" ]]; then
    REQ_FILE="$ROOT/requirements.txt"
fi

if [[ ! -f "$APP" ]]; then
    echo "[LOI] Khong tim thay $APP."
    exit 1
fi

PY_EXE=""
if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PY_EXE="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/.venv/Scripts/python.exe" ]]; then
    PY_EXE="$ROOT/.venv/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
    PY_EXE="python3"
elif command -v python >/dev/null 2>&1; then
    PY_EXE="python"
fi

if [[ -z "$PY_EXE" ]]; then
    echo "[LOI] Khong tim thay Python 3.10 - 3.12 trong PATH hoac .venv."
    exit 1
fi

echo "[IE233 Demo] Kiem tra thu vien va phien ban Streamlit (>=1.50)..."
if ! "$PY_EXE" -c "import importlib.metadata as md, importlib.util, re, sys; mods=('streamlit','plotly','tensorflow','pandas','numpy'); ok=all(importlib.util.find_spec(m) is not None for m in mods); ver=tuple(int(x) for x in re.findall(r'\d+', md.version('streamlit'))[:2]) if ok else (0,0); sys.exit(0 if (ok and ver >= (1, 50)) else 1)" >/dev/null 2>&1; then
    echo "[IE233 Demo] Thieu thu vien hoac Streamlit cu hon 1.50. Dang cai dat tu $(basename "$REQ_FILE")..."
    if ! "$PY_EXE" -m pip install -r "$REQ_FILE"; then
        echo "[LOI] Cai dat that bai. Hay tao moi truong ao roi thu lai:"
        echo "  python3 -m venv .venv && source .venv/bin/activate && pip install -r $(basename "$REQ_FILE")"
        exit 1
    fi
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
