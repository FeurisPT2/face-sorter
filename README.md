# 🎓 Face Sorter (Intelligent AI-Powered Yearbook & Photo Classifier)

🌐 [Đọc bản tiếng Việt tại đây](./README_VI.md)

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-GPU_%7C_CPU-005CED?style=for-the-badge)](https://onnxruntime.ai/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![UI Style](https://img.shields.io/badge/UI--Style-Dark_Glassmorphism-purple?style=for-the-badge)](#)

**Face Sorter** is a high-performance web application built to automatically detect, recognize, cluster, name, and organize faces from large yearbook and event photo collections into clean individual folders. Its **Dark Glassmorphism** interface is backed by a modular FastAPI + ONNX Runtime pipeline designed for both CPU multi-processing and GPU acceleration.

---

## ✨ Features

### 🧠 1. AI Face Recognition & Large-Scale Clustering
- **Face Detection Models**:
  - **SCRFD 10G (Default — Recommended for Group Photos)**: InsightFace 3-level FPN detector (`det_10g.onnx`, single-pass at 1280px), ideal for dense 30–40+ person class photos.
  - **RetinaFace (Balanced)**: MobileNet0.25 ONNX detector with multi-scale passes.
  - **YuNet (Super Fast & Light)**: Lightweight OpenCV detector for low-resource setups.
- **Face Recognition Models**:
  - **ArcFace ResNet50 (`w600k_r50` — Default)**: 512-dimensional embeddings with strong speed/accuracy balance.
  - **Glint360K ResNet100 FP32 (`glintr100` — Maximum Precision)**: Full-precision 512-D ResNet100 model for maximum separability on similar-looking faces.
  - **SFace (Super Fast & Light)**: 128-dimensional OpenCV model for lightweight comparisons.
- **Clustering Algorithms & Quality Tuning**:
  - **Agglomerative Average Linkage (Default)**: Prevents identity chaining bridges common in density-based clustering.
  - **Sparse k-NN Chinese Whispers**: Memory-bounded chunked graph clustering (`float32`, `top_k=64`) that scales to **30,000+ faces** without OOM (automatically engaged above 4,000 faces even when Agglomerative is selected).
  - **DBSCAN**: Classic density-based cosine clustering.
  - **Model-Calibrated Auto-Tune & Sharpness Filter**: Configurable **Min Sharpness** slider (`0–400`, default `120`) and two-stage k-NN knee/cohesion `auto-tune`.

### ⚡ 2. GPU Acceleration & Performance Pipeline
- **Automatic Hardware Selection**: Selects the fastest available ONNX Runtime execution provider in priority order:
  1. `CUDAExecutionProvider` (NVIDIA GPU)
  2. `DmlExecutionProvider` (Windows AMD / Intel / NVIDIA GPUs via DirectML — e.g., Radeon RX 6700 XT)
  3. `ROCMExecutionProvider` (Linux AMD ROCm)
  4. `OpenVINOExecutionProvider` (Intel acceleration)
  5. `CPUExecutionProvider` (multi-process fallback; forceable via `FACE_SORTER_DEVICE=cpu`)
- **Batched Recognition & GPU Prefetching**: Extracts face embeddings in dynamic ONNX batches (`batch_size=32`, automatic `batch=1` fallback) while a bounded `ThreadPoolExecutor` prefetches and decodes images in parallel to feed the GPU without memory spikes.
- **Fast Sony `.ARW` RAW Support**: Extracts embedded full-size JPEG previews (`raw.extract_thumb()`) first before falling back to half-size RAW post-processing when `rawpy` is installed.
- **Live Device Telemetry**: The UI automatically displays the active accelerator (`CUDA GPU`, `DirectML GPU`, `CPU`, etc.) via `GET /api/system-info`.

### 🧩 3. AI Active Learning (`Giúp AI học`)
- Google Photos-style comparison quiz that surfaces borderline cluster pairs.
- Confirms `must_link` / `cannot_link` constraints (scoped per source directory and face signature) and dynamically refines the clustering threshold offset.

### 🪄 4. Interactive Naming Wizard & Drag-and-Drop Tray
- **Sequential Naming Wizard**: Split view with large representative portrait, all cluster face crops for verification, and keyboard shortcuts (<kbd>Enter</kbd> to save & advance, <kbd>Escape</kbd> to close).
- **Multi-Select & Floating Sorting Tray**: Hold <kbd>Ctrl</kbd>/<kbd>Cmd</kbd> to multi-select faces inside a group modal, drag them straight onto another person's card, or stage them in the bottom tray to create custom groups.
- **Original Photo Lightbox**: Click any face crop to inspect the full original image with its exact bounding box overlay.

### 📜 5. Activity History Timeline
- Persists scan parameters, renames, face moves, group merges, and AI learning feedback locally in `data/history.json`.
- Searchable/clearable timeline view with per-scan batch metrics and quick re-scan triggers.

### 📂 6. Smart Group Photo Separation & Export
- Automatically counts faces per original image and separates collective photos ($\ge$ configurable threshold `3–10`) into a dedicated `Ảnh tập thể` folder.
- Supports excluding group photos from individual folders and three export layouts: **Flat**, **Person First (`person_first`)**, and **Subdir First (`subdir_first`)**.

---

## 🛠️ Architecture & Folder Structure

### Tech Stack
- **Backend**: FastAPI, Pydantic v2, ONNX Runtime (CPU / DirectML / CUDA / ROCm / OpenVINO), OpenCV, NumPy, Scikit-Learn.
- **Frontend**: Semantic HTML5, Modular Vanilla CSS3 (Dark Glassmorphism tokens), Native ES6 Modules (`static/js/`).
- **Testing**: Pytest + FastAPI `TestClient`.

### Directory Layout
```text
face-sorter/
├── app.py                      # FastAPI app factory & entry point
├── schemas.py                  # Pydantic request/response validation schemas
├── state.py                    # Thread-safe AppState, GPU prefetch & CPU pool orchestrator
├── pyproject.toml              # Project metadata & pytest configuration
├── requirements.txt            # Core Python dependencies
├── start_windows.bat           # Windows 1-click installer & launcher (auto DirectML GPU)
├── start.sh                    # Linux/macOS 1-command installer & launcher
├── core/
│   ├── __init__.py
│   ├── face_processor.py       # Provider selection, SCRFD/RetinaFace/YuNet, batched ArcFace/GlintR100
│   ├── clusterer.py            # Agglomerative, Sparse Chinese Whispers, DBSCAN & auto-tune
│   ├── face_learning.py        # Scoped must-link / cannot-link constraint store
│   ├── exporter.py             # Safe path-guarded folder exporter & group-photo splitter
│   └── history.py              # Atomic JSON activity & scan history store
├── routers/
│   ├── __init__.py
│   ├── scan.py                 # Scan lifecycle, system-info, cache, and safe original-photo endpoints
│   ├── clusters.py             # Clustering, auto-tune, rename, and batch face moves
│   ├── learning.py             # Active learning pair suggestion & feedback endpoints
│   ├── export.py               # Export execution endpoint
│   └── history.py              # Activity & scan history endpoints
├── models/                     # ONNX weights (auto-downloaded on first scan if LFS pointers)
├── static/
│   ├── index.html
│   ├── styles.css
│   └── js/
│       ├── main.js             # App bootstrap, event wiring & keyboard accessibility
│       ├── state.js            # Client state & DOM registry
│       ├── utils.js            # apiFetch, dialogs, toasts, escaping & focus trapping
│       ├── scan.js             # Scan polling, progress & cache/export triggers
│       ├── grid.js             # People grid, sorting, filters & visualizers
│       ├── modal.js            # Group modal, multi-select, drag-drop & lightbox
│       ├── tray.js             # Floating bottom face-sorting tray
│       ├── wizard.js           # Sequential naming wizard & confetti celebration
│       ├── learn.js            # Active learning quiz modal
│       └── history.js          # History metrics table & timeline
└── tests/
    ├── conftest.py
    ├── test_api.py
    ├── test_clusterer.py
    ├── test_exporter.py
    ├── test_face_learning.py
    ├── test_face_processor.py
    └── test_history.py
```

---

## 🚀 Installation & Quick Start

### ⚡ One-Click Launch (Recommended)
1. Install **Python 3.12** (recommended) or Python 3.9+ and clone the repo:
   ```bash
   git clone https://github.com/FeurisPT2/face-sorter.git
   cd face-sorter
   ```
2. **Windows:** Double-click **`start_windows.bat`** (automatically creates `.venv`, installs dependencies, detects AMD/Intel/NVIDIA GPUs and enables `onnxruntime-directml`, launches the server, and opens your browser).
   - *(Tip: set `FACE_SORTER_ORT=cuda` for NVIDIA CUDA or `FACE_SORTER_ORT=cpu` to force CPU before running.)*
3. **Linux / macOS:**
   ```bash
   ./start.sh
   ```

### 🛠️ Manual Installation

#### 1. Prerequisites
- **Python 3.9+** (Python **3.12** recommended) on Windows, Linux, or macOS.
- Model weights (`det_10g.onnx`, `w600k_r50.onnx`, `glintr100.onnx`, etc.) are automatically downloaded into `models/` on first use if not already present locally.

### 2. Clone & Create Virtual Environment
```bash
git clone https://github.com/FeurisPT2/face-sorter.git
cd face-sorter
python -m venv .venv

# Linux / macOS:
source .venv/bin/activate
# Windows (Command Prompt):
.venv\Scripts\activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

**Standard (CPU):**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**GPU Acceleration (choose one matching your GPU):**
- **Windows AMD / Intel / NVIDIA GPUs (DirectML — e.g. Radeon RX 6700 XT):**
  ```powershell
  pip uninstall -y onnxruntime
  pip install onnxruntime-directml
  ```
- **NVIDIA GPUs (CUDA):**
  ```bash
  pip uninstall -y onnxruntime
  pip install onnxruntime-gpu
  ```
- **Optional Sony `.ARW` RAW support:**
  ```bash
  pip install rawpy
  ```

### 4. Launch the Application
```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open your browser at [http://127.0.0.1:8000](http://127.0.0.1:8000). Check the worker slider hint in the sidebar to verify your detected AI device (e.g. `DirectML GPU`, `CUDA GPU`, or `CPU`).

### 5. Run Tests
```bash
pip install -e ".[dev]"
pytest -v tests/
```

---

## 💡 How to Use

1. **Select Source Directory**: Enter an absolute folder path (or network-mapped drive such as `Z:\PTS` on Windows) in **"Thư mục ảnh gốc"**, or click *"Tạo ảnh mẫu thử nghiệm nhanh"* to test with sample portraits.
2. **Choose AI Models & Scan**: Pick Detector (`SCRFD 10G`), Recognizer (`ArcFace ResNet50` or `Glint360K R100`), Min Sharpness, and click **"Quét khuôn mặt AI"**.
3. **Review, Learn & Name**:
   - Run **"Giúp AI học"** for borderline face pairs if needed.
   - Use **"Đặt tên từng người"** (Naming Wizard) or click any card to inspect/drag-and-drop faces.
4. **Export**: Enter **"Thư mục xuất"**, set the **Group Photo Threshold** and folder structure, then click **"Xuất thư mục phân loại"**.

---

## 📄 License
This project is licensed under the **MIT License**.
