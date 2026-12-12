#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
    CHECK_ONLY=1
fi

PORT="${PORT:-8000}"

echo "===================================================="
echo "  Face Sorter - Khoi dong va Tu dong cai dat"
echo "===================================================="

if [[ ! -x ".venv/bin/python" ]]; then
    echo "[1/4] Dang tao moi truong ao .venv..."
    if command -v uv >/dev/null 2>&1; then
        uv venv --python 3.12 .venv
    elif command -v python3.12 >/dev/null 2>&1; then
        python3.12 -m venv .venv
    elif command -v python3 >/dev/null 2>&1; then
        python3 -m venv .venv
    else
        echo "[Loi] Khong tim thay Python 3.9+ hoac uv." >&2
        exit 1
    fi
fi

VENV_PY=".venv/bin/python"
echo "[1/4] Python: $($VENV_PY --version)"

REQ_HASH="$($VENV_PY -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())")"
INSTALLED_HASH=""
if [[ -f ".venv/.setup_hash" ]]; then
    INSTALLED_HASH="$(tr -d '[:space:]' < .venv/.setup_hash)"
fi

if [[ "$REQ_HASH" != "$INSTALLED_HASH" ]]; then
    echo "[2/4] Dang cai dat thu vien tu requirements.txt..."
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$VENV_PY" -r requirements.txt
    elif "$VENV_PY" -m pip --version >/dev/null 2>&1; then
        "$VENV_PY" -m pip install --upgrade pip
        "$VENV_PY" -m pip install -r requirements.txt
    else
        echo "[Loi] Khong tim thay pip hoac uv trong .venv." >&2
        exit 1
    fi
    echo "$REQ_HASH" > .venv/.setup_hash
else
    echo "[2/4] Thu vien da san sang (.setup_hash khop)."
fi

echo "[3/4] Kiem tra module & thiet bi AI..."
"$VENV_PY" -c "import fastapi, uvicorn, cv2, numpy, sklearn, pydantic; from core.face_processor import get_ort_provider_info; i = get_ort_provider_info(); print(f\"[4/4] Thiet bi AI: {i['device_label']} ({i['primary']})\")"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "[OK] Moi truong hop le (--check)."
    exit 0
fi

echo "[Server] Dang mo http://127.0.0.1:${PORT} (Nhan Ctrl+C de dung)..."
if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    if command -v xdg-open >/dev/null 2>&1; then
        (sleep 2 && xdg-open "http://127.0.0.1:${PORT}" >/dev/null 2>&1 || true) &
    elif command -v open >/dev/null 2>&1; then
        (sleep 2 && open "http://127.0.0.1:${PORT}" >/dev/null 2>&1 || true) &
    fi
fi

exec "$VENV_PY" -m uvicorn app:app --host 127.0.0.1 --port "$PORT"
