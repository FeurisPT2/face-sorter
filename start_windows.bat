@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul 2>&1

title Face Sorter - AI Yearbook Classifier
echo ====================================================
echo   Face Sorter - Khoi dong va Tu dong cai dat
echo ====================================================

set "PY_CMD="
py -3.12 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1 && set "PY_CMD=py -3.12"
if not defined PY_CMD py -3.11 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1 && set "PY_CMD=py -3.11"
if not defined PY_CMD py -3.10 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1 && set "PY_CMD=py -3.10"
if not defined PY_CMD py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1 && set "PY_CMD=py -3"
if not defined PY_CMD python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1 && set "PY_CMD=python"

if not defined PY_CMD goto :no_python
echo [1/4] Python: %PY_CMD%

if exist ".venv\Scripts\python.exe" goto :check_deps
echo [2/4] Dang tao moi truong ao .venv...
%PY_CMD% -m venv .venv
if errorlevel 1 goto :fail

:check_deps
".venv\Scripts\python.exe" -c "import hashlib, pathlib, sys; h=hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest(); p=pathlib.Path('.venv/.setup_hash'); sys.exit(0 if p.exists() and p.read_text().strip()==h else 1)" >nul 2>&1
if not errorlevel 1 goto :ready

echo [3/4] Dang cai dat thu vien tu requirements.txt...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

if /i "%FACE_SORTER_ORT%"=="cpu" goto :skip_gpu
if /i "%FACE_SORTER_ORT%"=="cuda" goto :install_cuda

".venv\Scripts\python.exe" -c "import subprocess, sys; r=subprocess.run(['powershell','-NoProfile','-Command','Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name'], capture_output=True, text=True); g=r.stdout.strip(); print('[GPU]', ', '.join([x.strip() for x in g.splitlines() if x.strip()]) or 'None'); gl=g.lower(); keys=('radeon','amd','nvidia','geforce','rtx','gtx','arc','iris'); sys.exit(0 if any(k in gl for k in keys) else 1)"
if errorlevel 1 goto :skip_gpu

echo [GPU] Dang cai dat onnxruntime-directml cho GPU Windows...
".venv\Scripts\python.exe" -m pip uninstall -y onnxruntime >nul 2>&1
".venv\Scripts\python.exe" -m pip install "onnxruntime-directml>=1.17"
if not errorlevel 1 goto :skip_gpu
echo [Canh bao] Khong cai duoc onnxruntime-directml (hay dung Python 3.12 cho GPU). Dang dung ban CPU...
".venv\Scripts\python.exe" -m pip install "onnxruntime>=1.17"
goto :skip_gpu

:install_cuda
echo [GPU] Dang cai dat onnxruntime-gpu (CUDA)...
".venv\Scripts\python.exe" -m pip uninstall -y onnxruntime >nul 2>&1
".venv\Scripts\python.exe" -m pip install "onnxruntime-gpu>=1.17"

:skip_gpu
echo [Tuy chon] Kiem tra ho tro anh RAW (.ARW)...
".venv\Scripts\python.exe" -m pip install "rawpy>=0.19" >nul 2>&1

".venv\Scripts\python.exe" -c "import hashlib, pathlib; pathlib.Path('.venv/.setup_hash').write_text(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())"

:ready
".venv\Scripts\python.exe" -c "from core.face_processor import get_ort_provider_info; i=get_ort_provider_info(); print(f\"[4/4] Thiet bi AI: {i['device_label']} ({i['primary']})\")"
if errorlevel 1 goto :fail

if "%PORT%"=="" set "PORT=8000"
echo [Server] Dang mo http://127.0.0.1:%PORT% (Nhan Ctrl+C de dung)...
start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:%PORT%"
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port %PORT%
if errorlevel 1 goto :fail
exit /b 0

:no_python
echo [Loi] Khong tim thay Python 3.9 tro len.
echo Hay tai va cai Python 3.12 tai https://www.python.org/downloads/
echo Luu y tich chon "Add python.exe to PATH" khi cai dat.
pause
exit /b 1

:fail
echo.
echo [Loi] Qua trinh cai dat hoac khoi dong gap su co.
pause
exit /b 1
