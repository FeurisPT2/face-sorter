# 🎓 Face Sorter (Trình Phân Loại Ảnh Kỷ Yếu AI Thông Minh)

🌐 [Read the English version here](./README.md)

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-GPU_%7C_CPU-005CED?style=for-the-badge)](https://onnxruntime.ai/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![UI Style](https://img.shields.io/badge/UI--Style-Dark_Glassmorphism-purple?style=for-the-badge)](#)

**Face Sorter** là ứng dụng web hiệu năng cao giúp tự động phát hiện, nhận diện, gom nhóm, đặt tên và xuất hàng nghìn bức ảnh kỷ yếu/sự kiện thành từng thư mục cá nhân riêng biệt. Giao diện **Dark Glassmorphism** hiện đại kết hợp pipeline FastAPI + ONNX Runtime hỗ trợ cả đa luồng CPU lẫn tăng tốc GPU.

---

## ✨ Các tính năng nổi bật

### 🧠 1. AI Nhận Diện & Phân Cụm Khuôn Mặt
- **Mô hình phát hiện khuôn mặt (Detection)**:
  - **SCRFD 10G (Mặc định — Khuyên dùng cho ảnh tập thể)**: Bộ phát hiện FPN 3 tầng của InsightFace (`det_10g.onnx`, quét 1 lượt ở 1280px), bắt tốt khuôn mặt nhỏ trong ảnh lớp 30–40+ người.
  - **RetinaFace (Cân bằng)**: Mô hình ONNX MobileNet0.25 đa tỷ lệ.
  - **YuNet (Siêu nhanh & Nhẹ)**: Bộ phát hiện tích hợp sẵn của OpenCV cho máy cấu hình nhẹ.
- **Mô hình trích xuất đặc trưng (Recognition)**:
  - **ArcFace ResNet50 (`w600k_r50` — Mặc định)**: Vector 512 chiều cân bằng tối ưu giữa tốc độ và độ chính xác.
  - **Glint360K ResNet100 FP32 (`glintr100` — Cực nét)**: Mô hình ResNet100 FP32 512 chiều cho độ phân biệt tối đa với các khuôn mặt dễ nhầm.
  - **SFace (Siêu nhanh & Nhẹ)**: Vector 128 chiều gọn nhẹ từ OpenCV.
- **Thuật toán phân cụm & tinh chỉnh chất lượng**:
  - **Agglomerative Average Linkage (Mặc định)**: Hạn chế hiện tượng nối cầu gộp nhầm người khác nhau.
  - **Sparse k-NN Chinese Whispers**: Đồ thị thưa theo từng chunk (`float32`, `top_k=64`) giúp phân cụm **30,000+ khuôn mặt** mà không bị tràn RAM (tự động kích hoạt khi vượt quá 4,000 khuôn mặt).
  - **DBSCAN**: Phân cụm cosine theo mật độ cổ điển.
  - **Lọc độ nét & Tự động tối ưu (`auto-tune`)**: Thanh trượt **Lọc độ nét tối thiểu** (`0–400`, mặc định `120`) cùng bộ dò ngưỡng tối ưu theo từng model nhận diện.

### ⚡ 2. Tăng Tốc GPU & Pipeline Xử Lý Dữ Liệu Lớn
- **Tự động nhận diện phần cứng tăng tốc**: Chọn ONNX Runtime provider theo thứ tự ưu tiên:
  1. `CUDAExecutionProvider` (GPU NVIDIA)
  2. `DmlExecutionProvider` (GPU AMD / Intel / NVIDIA trên Windows qua DirectML — ví dụ Radeon RX 6700 XT)
  3. `ROCMExecutionProvider` (GPU AMD ROCm trên Linux)
  4. `OpenVINOExecutionProvider` (Tăng tốc Intel)
  5. `CPUExecutionProvider` (Chạy đa tiến trình CPU; có thể ép qua biến `FACE_SORTER_DEVICE=cpu`)
- **Batch Inference & Nạp trước ảnh song song**: Gom khuôn mặt trong mỗi ảnh để chạy batch ArcFace (`batch_size=32`, tự fallback `batch=1`), kết hợp `ThreadPoolExecutor` giới hạn hàng đợi đọc/giải mã ảnh trước để nuôi GPU liên tục mà không ngốn RAM (rất hiệu quả khi đọc ảnh qua ổ mạng LAN/Wi-Fi).
- **Đọc nhanh ảnh RAW Sony (`.ARW`)**: Tự động ưu tiên trích xuất ảnh JPEG nhúng sẵn (`raw.extract_thumb()`) trước khi fallback sang `raw.postprocess()` khi đã cài `rawpy`.
- **Hiển thị thiết bị AI trực tiếp**: Thanh trượt số luồng trên giao diện tự động cập nhật tên thiết bị qua `GET /api/system-info` (ví dụ `DirectML GPU`, `CUDA GPU`, `CPU`).

### 🧩 3. Giúp AI Học (Active Learning kiểu Google Photos)
- Đưa ra các cặp khuôn mặt nằm ở vùng ranh giới để người dùng xác nhận **Cùng một người** / **Khác người**.
- Lưu ràng buộc `must_link` / `cannot_link` theo từng thư mục nguồn & chữ ký khuôn mặt, đồng thời tự tinh chỉnh độ lệch ngưỡng cho các lần phân cụm sau.

### 🪄 4. Trình Đặt Tên Tuần Tự & Khay Kéo Thả Đa Chọn
- **Interactive Naming Wizard**: Cột trái phóng to ảnh đại diện và ô nhập tên tự focus, cột phải đối chiếu toàn bộ ảnh mặt trong cụm; hỗ trợ phím tắt <kbd>Enter</kbd> để lưu & chuyển tiếp và <kbd>Escape</kbd> để đóng.
- **Chọn nhiều & Khay sắp xếp nổi**: Giữ <kbd>Ctrl</kbd>/<kbd>Cmd</kbd> để chọn nhiều mặt trong Modal chi tiết, kéo thả trực tiếp sang thẻ người khác hoặc gom vào khay đáy màn hình để tách thành nhóm mới.
- **Lightbox xem ảnh gốc**: Click vào bất kỳ thumbnail khuôn mặt nào để xem ảnh gốc kèm khung nhận diện (bounding box).

### 📜 5. Lịch Sử Hoạt Động Hệ Thống
- Lưu trữ tự động vào `data/history.json` (thông số từng lô quét, đổi tên, di chuyển mặt, gộp nhóm, phản hồi huấn luyện AI).
- Hiển thị bảng thống kê lô quét, dòng thời gian hoạt động và hỗ trợ quét lại nhanh.

### 📂 6. Tự Động Tách Ảnh Tập Thể & Xuất Kết Quả
- Tự động đếm số khuôn mặt trong mỗi ảnh gốc; ảnh có số mặt $\ge$ ngưỡng cài đặt (`3–10`) sẽ được tách vào thư mục riêng **`Ảnh tập thể`**.
- Tuỳ chọn loại bỏ ảnh tập thể khỏi thư mục riêng của từng học sinh và 3 cấu trúc thư mục xuất: **Phẳng (`flat`)**, **Thành viên trước (`person_first`)**, **Thư mục con trước (`subdir_first`)**.

---

## 🛠️ Kiến trúc công nghệ & Cấu trúc thư mục

### Công nghệ sử dụng
- **Backend**: FastAPI, Pydantic v2, ONNX Runtime (CPU / DirectML / CUDA / ROCm / OpenVINO), OpenCV, NumPy, Scikit-Learn.
- **Frontend**: HTML5, Vanilla CSS3 (Design Tokens Dark Glassmorphism), JavaScript ES6 Modules (`static/js/`).
- **Kiểm thử**: Pytest + FastAPI `TestClient`.

### Sơ đồ thư mục
```text
face-sorter/
├── app.py                      # Điểm khởi chạy & factory ứng dụng FastAPI
├── schemas.py                  # Mô hình dữ liệu Pydantic kiểm tra request/response
├── state.py                    # AppState thread-safe, điều phối GPU prefetch & CPU pool
├── pyproject.toml              # Cấu hình dự án & pytest
├── requirements.txt            # Thư viện Python cốt lõi
├── start_windows.bat           # Windows: 1-click tự cài đặt (auto DirectML GPU) & khởi động
├── start.sh                    # Linux/macOS: 1 lệnh tự cài đặt & khởi động
├── core/
│   ├── __init__.py
│   ├── face_processor.py       # Chọn provider GPU/CPU, SCRFD/RetinaFace/YuNet, batch ArcFace/GlintR100
│   ├── clusterer.py            # Agglomerative, Sparse Chinese Whispers, DBSCAN & auto-tune
│   ├── face_learning.py        # Lưu trữ ràng buộc must-link / cannot-link theo phạm vi thư mục
│   ├── exporter.py             # Bộ xuất ảnh an toàn & tách ảnh tập thể
│   └── history.py              # Lưu lịch sử quét và hoạt động dạng JSON atomic
├── routers/
│   ├── __init__.py
│   ├── scan.py                 # API quét ảnh, system-info, cache và xem ảnh gốc an toàn
│   ├── clusters.py             # API phân cụm, auto-tune, đổi tên và chuyển mặt hàng loạt
│   ├── learning.py             # API gợi ý cặp & nhận phản hồi học AI
│   ├── export.py               # API xuất thư mục kết quả
│   └── history.py              # API đọc và xoá lịch sử
├── models/                     # Trọng số ONNX (tự động tải khi quét lần đầu nếu chưa có bản đầy đủ)
├── static/
│   ├── index.html
│   ├── styles.css
│   └── js/
│       ├── main.js             # Khởi tạo ứng dụng, sự kiện & phím tắt
│       ├── state.js            # Trạng thái client & tham chiếu DOM
│       ├── utils.js            # apiFetch, dialog, toast, escape HTML & focus trap
│       ├── scan.js             # Theo dõi tiến trình quét, cache & xuất kết quả
│       ├── grid.js             # Lưới thẻ người, bộ lọc, sắp xếp & trực quan hoá
│       ├── modal.js            # Modal chi tiết nhóm, chọn nhiều, kéo thả & lightbox
│       ├── tray.js             # Khay sắp xếp khuôn mặt nổi ở đáy màn hình
│       ├── wizard.js           # Trình đặt tên tuần tự & hiệu ứng pháo hoa
│       ├── learn.js            # Hộp thoại Giúp AI học
│       └── history.js          # Bảng lô quét & dòng thời gian hoạt động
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

## 🚀 Hướng dẫn cài đặt và khởi chạy nhanh

### ⚡ Chạy chỉ với 1 lần bấm / 1 lệnh (Khuyên dùng)
1. Đảm bảo máy đã cài **Python 3.12** (khuyên dùng) hoặc Python 3.9+, sau đó clone dự án:
   ```bash
   git clone https://github.com/FeurisPT2/face-sorter.git
   cd face-sorter
   ```
2. **Trên Windows:** Nháy đúp chuột vào tệp **`start_windows.bat`** (tự động tạo `.venv`, cài `requirements.txt`, tự nhận GPU AMD/Intel/NVIDIA để cài **`onnxruntime-directml`**, thử cài `rawpy` cho ảnh `.ARW`, khởi động server và tự mở trình duyệt).
   - *(Mẹo: nếu muốn ép dùng NVIDIA CUDA hãy chạy `set FACE_SORTER_ORT=cuda`, hoặc ép CPU với `set FACE_SORTER_ORT=cpu` trước khi mở script.)*
3. **Trên Linux / macOS:**
   ```bash
   ./start.sh
   ```

### 🛠️ Cài đặt thủ công

#### 1. Yêu cầu hệ thống
- Hệ điều hành Windows, Linux hoặc macOS đã cài **Python 3.9+** (khuyên dùng **Python 3.12**).
- Các file trọng số mô hình (`det_10g.onnx`, `w600k_r50.onnx`, `glintr100.onnx`...) sẽ được tự động tải về thư mục `models/` ở lần chạy đầu tiên nếu máy chưa có.

### 2. Clone dự án & tạo môi trường ảo
```bash
git clone https://github.com/FeurisPT2/face-sorter.git
cd face-sorter
python -m venv .venv

# Trên Linux / macOS:
source .venv/bin/activate
# Trên Windows (Command Prompt):
.venv\Scripts\activate
# Trên Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

### 3. Cài đặt thư viện phụ thuộc

**Bản tiêu chuẩn (CPU):**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Bật tăng tốc GPU (chọn 1 bản phù hợp với card đồ hoạ):**
- **Windows dùng GPU AMD / Intel / NVIDIA (DirectML — ví dụ RX 6700 XT):**
  ```powershell
  pip uninstall -y onnxruntime
  pip install onnxruntime-directml
  ```
- **GPU NVIDIA (CUDA):**
  ```bash
  pip uninstall -y onnxruntime
  pip install onnxruntime-gpu
  ```
- **Tuỳ chọn hỗ trợ đọc file RAW Sony `.ARW`:**
  ```bash
  pip install rawpy
  ```

### 4. Khởi chạy ứng dụng
```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại [http://127.0.0.1:8000](http://127.0.0.1:8000). Dòng gợi ý dưới thanh trượt số luồng sẽ hiển thị thiết bị đang chạy (`DirectML GPU`, `CUDA GPU` hoặc `CPU`).

### 5. Chạy bộ kiểm thử (Unit & API Tests)
```bash
pip install -e ".[dev]"
pytest -v tests/
```

---

## 💡 Hướng dẫn sử dụng

1. **Bước 1: Chọn thư mục ảnh gốc** — Nhập đường dẫn tuyệt đối (hoặc ổ mạng chia sẻ qua LAN/Wi-Fi như `Z:\PTS` trên Windows) vào ô **"Thư mục ảnh gốc"**, hoặc nhấn *"Tạo ảnh mẫu thử nghiệm nhanh"* để chạy thử.
2. **Bước 2: Chọn mô hình & Quét** — Chọn bộ phát hiện (`SCRFD 10G`), bộ nhận diện (`ArcFace ResNet50` hoặc `Glint360K R100`), ngưỡng độ nét tối thiểu rồi nhấn **"Quét khuôn mặt AI"**.
3. **Bước 3: Tinh chỉnh & Đặt tên** — Dùng **"Giúp AI học"** để gộp các cặp ranh giới, sau đó chạy **"Đặt tên từng người"** hoặc bấm vào từng thẻ để kéo thả sửa nhanh.
4. **Bước 4: Xuất kết quả** — Nhập **"Thư mục xuất"**, chỉnh ngưỡng ảnh tập thể và cấu trúc thư mục, rồi bấm **"Xuất thư mục phân loại"**.

---

## 📄 Giấy phép (License)
Dự án được phân phối theo giấy phép **MIT License**.
