import logging
import os
from pathlib import Path
import subprocess
import sys
from typing import Optional
import urllib.request

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from core.face_processor import get_ort_provider_info
from routers import get_state
from schemas import ScanRequest
from state import AppState, VALID_IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/api/scan")
def scan_directory(request: ScanRequest, state: AppState = Depends(get_state)):
    source_path = Path(request.source_dir)
    if not source_path.exists() or not source_path.is_dir():
        raise HTTPException(
            status_code=400,
            detail="Thư mục nguồn không tồn tại hoặc không phải là thư mục hợp lệ.",
        )

    started = state.try_start_scan(
        source_path=source_path,
        workers=request.workers,
        detection_model=request.detection_model,
        recognition_model=request.recognition_model,
        clustering_method=request.clustering_method,
        min_sharpness=request.min_sharpness,
        flip_tta=request.flip_tta,
        det_size=request.det_size,
    )
    if not started:
        return {"status": "scanning", "message": "Quá trình quét đang diễn ra, vui lòng chờ."}

    return {
        "status": "started",
        "message": f"Bắt đầu quét ảnh với {request.workers} luồng xử lý song song.",
    }


@router.post("/api/scan/pause")
def pause_scan(state: AppState = Depends(get_state)):
    with state.lock:
        if state.scan_state["status"] != "scanning":
            raise HTTPException(status_code=400, detail="Tiến trình không ở trạng thái đang quét.")
        state.scan_pause_event.clear()
        state.scan_state["status"] = "paused"
    return {"status": "success", "message": "Đã gửi yêu cầu tạm dừng tiến trình."}


@router.post("/api/scan/resume")
def resume_scan(state: AppState = Depends(get_state)):
    with state.lock:
        if state.scan_state["status"] != "paused":
            raise HTTPException(status_code=400, detail="Tiến trình không ở trạng thái tạm dừng.")
        state.scan_pause_event.set()
        state.scan_state["status"] = "scanning"
    return {"status": "success", "message": "Đã gửi yêu cầu tiếp tục tiến trình."}


@router.post("/api/scan/stop")
def stop_scan(state: AppState = Depends(get_state)):
    with state.lock:
        if state.scan_state["status"] not in ("scanning", "paused"):
            raise HTTPException(
                status_code=400, detail="Không có tiến trình quét nào đang chạy để dừng."
            )
        state.scan_stop_event.set()
        state.scan_pause_event.set()
    return {"status": "success", "message": "Đã gửi yêu cầu kết thúc tiến trình."}


@router.get("/api/scan-status")
def get_scan_status(state: AppState = Depends(get_state)):
    return state.get_scan_status_snapshot()


@router.get("/api/system-info")
def get_system_info():
    info = get_ort_provider_info()
    return {
        "cpu_count": os.cpu_count() or 4,
        "provider": info["primary"],
        "device_label": info["device_label"],
        "is_gpu": info["is_gpu"],
        "available_providers": info["available_providers"],
    }


@router.post("/api/choose-directory")
def choose_directory():
    """Launch tkinter folder chooser in a dedicated subprocess (safe off main thread)."""
    script = (
        "import os, sys, tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "d = filedialog.askdirectory(title='Chọn thư mục'); root.destroy(); "
        "out = os.path.abspath(d) if d else ''; "
        "sys.stdout.buffer.write(out.encode('utf-8'))"
    )
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip() or "Môi trường không hỗ trợ hộp thoại đồ họa."
            raise HTTPException(status_code=500, detail=f"Không thể khởi chạy hộp thoại chọn thư mục: {err}")
        directory = (proc.stdout or "").strip()
        return {"directory": directory}
    except HTTPException:
        raise
    except subprocess.TimeoutExpired:
        return {"directory": ""}
    except Exception as e:
        logger.warning("Error selecting folder: %s", e)
        raise HTTPException(
            status_code=500, detail=f"Không thể khởi chạy hộp thoại chọn thư mục: {str(e)}"
        )


@router.post("/api/create-samples")
def create_samples(state: AppState = Depends(get_state)):
    samples_dir = state.base_dir / "sample_photos"
    samples_dir.mkdir(parents=True, exist_ok=True)

    export_default_dir = state.base_dir / "output"
    export_default_dir.mkdir(parents=True, exist_ok=True)

    samples = [
        {
            "name": "barack_obama_1.jpg",
            "url": "https://upload.wikimedia.org/wikipedia/commons/8/8d/President_Barack_Obama.jpg",
        },
        {
            "name": "barack_obama_2.jpg",
            "url": "https://upload.wikimedia.org/wikipedia/commons/e/e9/Official_portrait_of_Barack_Obama%2C_2012.jpg",
        },
        {
            "name": "donald_trump_1.jpg",
            "url": "https://upload.wikimedia.org/wikipedia/commons/5/56/Donald_Trump_official_portrait.jpg",
        },
        {
            "name": "donald_trump_2.jpg",
            "url": "https://upload.wikimedia.org/wikipedia/commons/5/53/Donald_Trump_by_Gage_Skidmore_2017_cropped.jpg",
        },
        {
            "name": "albert_einstein_1.jpg",
            "url": "https://upload.wikimedia.org/wikipedia/commons/3/3e/Einstein_1921_by_F_Schmutzer_-_restoration.jpg",
        },
        {
            "name": "albert_einstein_2.jpg",
            "url": "https://upload.wikimedia.org/wikipedia/commons/d/d3/Albert_Einstein_Head.jpg",
        },
        {
            "name": "ada_lovelace.jpg",
            "url": "https://upload.wikimedia.org/wikipedia/commons/a/a4/Ada_Lovelace_portrait.jpg",
        },
        {
            "name": "marie_curie.jpg",
            "url": "https://upload.wikimedia.org/wikipedia/commons/7/7c/MarieCurie.jpg",
        },
    ]

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"
    }

    downloaded = 0
    for s in samples:
        dest_path = samples_dir / s["name"]
        if dest_path.exists() and dest_path.stat().st_size > 10000:
            downloaded += 1
            continue

        try:
            req = urllib.request.Request(s["url"], headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response, open(dest_path, "wb") as out_file:
                out_file.write(response.read())
            downloaded += 1
        except Exception as e:
            logger.warning("Error downloading sample %s: %s", s["name"], e)

    if downloaded == 0:
        raise HTTPException(
            status_code=500,
            detail="Không thể tải xuống bất kỳ ảnh mẫu nào. Vui lòng kiểm tra kết nối mạng của bạn.",
        )

    return {
        "status": "success",
        "message": f"Đã chuẩn bị thành công {downloaded}/{len(samples)} ảnh mẫu thử nghiệm tại thư mục 'sample_photos'.",
        "source_dir": str(samples_dir),
        "export_dir": str(export_default_dir),
    }


@router.get("/api/cache-info")
def get_cache_info(state: AppState = Depends(get_state)):
    files_deleted, total_bytes = state.cache_dir_stats()
    return {
        "file_count": files_deleted,
        "size_bytes": total_bytes,
        "size_mb": round(total_bytes / (1024 * 1024), 2),
    }


@router.post("/api/clear-cache")
def clear_cache(state: AppState = Depends(get_state)):
    with state.lock:
        if state.scan_state["status"] in ("scanning", "paused"):
            raise HTTPException(
                status_code=400,
                detail="Không thể xóa cache khi đang quét. Hãy dừng hoặc chờ quét xong.",
            )

        files_deleted, bytes_freed = state.clear_face_cache_dir()
        had_session = bool(state.scan_results or state.clustered_groups)
        if had_session:
            state.invalidate_crop_references()

    size_mb = round(bytes_freed / (1024 * 1024), 2)
    return {
        "status": "success",
        "files_deleted": files_deleted,
        "bytes_freed": bytes_freed,
        "size_mb": size_mb,
        "had_session": had_session,
        "message": (
            f"Đã xóa {files_deleted} ảnh crop ({size_mb} MB)."
            + (" Quét lại để tạo thumbnail mới." if had_session else "")
        ),
    }


@router.post("/api/reset")
def reset_application(state: AppState = Depends(get_state)):
    state.reset_session()
    return {
        "status": "success",
        "message": "Đã xóa toàn bộ dữ liệu hiện tại và đưa hệ thống về trạng thái ban đầu.",
    }


@router.get("/api/original-photo")
def get_original_photo(
    face_id: Optional[str] = None,
    path: Optional[str] = None,
    state: AppState = Depends(get_state),
):
    photo_path: Optional[Path] = None

    with state.lock:
        if face_id:
            face = state.face_index.get(face_id)
            if not face or not face.get("original_image"):
                raise HTTPException(status_code=404, detail="Không tìm thấy ảnh của khuôn mặt này.")
            photo_path = Path(face["original_image"]).resolve()
        elif path:
            candidate = Path(path).resolve()
            in_scanned = candidate in state.allowed_original_paths
            in_source_dir = (
                state.current_source_dir is not None
                and candidate.is_relative_to(state.current_source_dir.resolve())
            )
            if not (in_scanned or in_source_dir):
                raise HTTPException(status_code=403, detail="Không có quyền truy cập đường dẫn này.")
            photo_path = candidate
        else:
            raise HTTPException(status_code=400, detail="Thiếu tham số face_id hoặc path.")

    if photo_path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=403, detail="Định dạng tệp không hợp lệ.")
    if not photo_path.exists() or not photo_path.is_file():
        raise HTTPException(status_code=404, detail="Ảnh gốc không tồn tại.")

    return FileResponse(str(photo_path))
