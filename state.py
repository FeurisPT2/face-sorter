from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
import logging
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Dict, List, Optional, Set

from fastapi import HTTPException

from core.clusterer import DEFAULT_EPS, FaceClusterer
from core.face_learning import FaceLearningStore
from core.face_processor import (
    FaceProcessor,
    _init_worker,
    _process_single_image,
    get_ort_provider_info,
)
from core.history import HistoryStore
from schemas import CLUSTER_ID_PATTERN

logger = logging.getLogger(__name__)

_UNSET = object()

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".arw"}


class AppState:
    """Thread-safe container for application scan, clustering, learning, and cache state."""

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        static_dir: Optional[Path] = None,
        models_dir: Optional[Path] = None,
        data_dir: Optional[Path] = None,
    ):
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).parent
        self.cache_dir = Path(cache_dir) if cache_dir else self.base_dir / "cache"
        self.static_dir = Path(static_dir) if static_dir else self.base_dir / "static"
        self.models_dir = Path(models_dir) if models_dir else self.base_dir / "models"
        self.data_dir = Path(data_dir) if data_dir else self.base_dir / "data"

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.static_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.learning_store = FaceLearningStore(self.data_dir / "face_learning.json")
        self.history_store = HistoryStore(self.data_dir / "history.json")

        self.lock = threading.RLock()
        self.processor = FaceProcessor(models_dir=self.models_dir)

        self.scan_state: Dict[str, object] = self._default_scan_state()
        self.scan_results: List[dict] = []
        self.face_index: Dict[str, dict] = {}
        self.allowed_original_paths: Set[Path] = set()
        self.clustered_groups: Dict[str, dict] = {}
        self.person_names: Dict[str, str] = {}
        self.pending_cluster_names: Dict[str, str] = {}
        self.face_person_names: Dict[str, str] = {}
        self.custom_assignments: Dict[str, str] = {}
        self.current_cluster_eps: float = DEFAULT_EPS
        self.current_source_dir: Optional[Path] = None
        self.current_recognition_model: str = "arcface_r50"
        self.current_clustering_method: str = "agglomerative"
        self.current_min_sharpness: float = 120.0
        self.current_flip_tta: bool = False
        self.current_det_size: int = 1280
        self.target_people: Optional[int] = None
        self.group_unidentified: bool = False

        self.scan_pause_event = threading.Event()
        self.scan_pause_event.set()
        self.scan_stop_event = threading.Event()
        self.scan_thread: Optional[threading.Thread] = None

    @staticmethod
    def _default_scan_state() -> Dict[str, object]:
        return {
            "status": "idle",
            "total_files": 0,
            "processed_files": 0,
            "current_file": "",
            "faces_found": 0,
            "error_message": "",
            "optimal_eps": None,
            "optimal_sensitivity": None,
        }

    def get_scan_status_snapshot(self) -> dict:
        with self.lock:
            return dict(self.scan_state)

    def current_session_scope(self) -> str:
        with self.lock:
            if not self.current_source_dir:
                return ""
            try:
                return str(self.current_source_dir.resolve())
            except OSError:
                return str(self.current_source_dir)

    def cache_dir_stats(self):
        if not self.cache_dir.exists():
            return 0, 0
        files = [p for p in self.cache_dir.iterdir() if p.is_file()]
        total_bytes = sum(p.stat().st_size for p in files)
        return len(files), total_bytes

    def clear_face_cache_dir(self):
        files_deleted, bytes_freed = self.cache_dir_stats()
        try:
            if self.cache_dir.exists():
                shutil.rmtree(str(self.cache_dir))
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"Không thể xóa cache: {e}") from e
        return files_deleted, bytes_freed

    def invalidate_crop_references(self):
        with self.lock:
            for group in self.clustered_groups.values():
                for face in group.get("faces", []):
                    face["crop_image"] = ""
            for face in self.scan_results:
                face.pop("crop_path", None)
                face["crop_image"] = ""

    def try_start_scan(
        self,
        source_path: Path,
        workers: int,
        detection_model: str,
        recognition_model: str,
        clustering_method: str = "agglomerative",
        min_sharpness: float = 120.0,
        flip_tta: bool = False,
        det_size: int = 1280,
    ) -> bool:
        """Atomically transition idle/done/error -> scanning and launch background scan thread."""
        with self.lock:
            if self.scan_state["status"] in ("scanning", "paused"):
                return False

            self.scan_pause_event.set()
            self.scan_stop_event.clear()

            self.scan_state = self._default_scan_state()
            self.scan_state["status"] = "scanning"
            self.scan_state["current_file"] = "Đang chuẩn bị quét thư mục..."

            self.scan_results = []
            self.face_index = {}
            self.allowed_original_paths = set()
            self.clustered_groups = {}
            self.person_names = {}
            self.pending_cluster_names = {}
            self.face_person_names = {}
            self.custom_assignments = {}
            self.current_source_dir = source_path.resolve()
            self.current_recognition_model = recognition_model
            self.current_clustering_method = clustering_method
            self.current_min_sharpness = float(min_sharpness)
            self.current_flip_tta = bool(flip_tta)
            self.current_det_size = int(det_size)

            try:
                self.clear_face_cache_dir()
            except HTTPException:
                self.scan_state["status"] = "idle"
                raise

            thread = threading.Thread(
                target=self.run_background_scan,
                args=(
                    source_path,
                    workers,
                    detection_model,
                    recognition_model,
                    clustering_method,
                    min_sharpness,
                    bool(flip_tta),
                    int(det_size),
                ),
                daemon=True,
                name="face-sorter-scan",
            )
            self.scan_thread = thread
            thread.start()
            return True

    def run_background_scan(
        self,
        source_path: Path,
        num_workers: int = 4,
        detection_model: str = "scrfd",
        recognition_model: str = "arcface_r50",
        clustering_method: str = "agglomerative",
        min_sharpness: float = 120.0,
        flip_tta: bool = False,
        det_size: int = 1280,
    ):
        scan_started = time.monotonic()
        try:
            local_processor = FaceProcessor(
                models_dir=self.models_dir,
                detection_model=detection_model,
                recognition_model=recognition_model,
                min_sharpness=min_sharpness,
                flip_tta=flip_tta,
                det_size=det_size,
            )
            with self.lock:
                self.processor = local_processor

            image_files: List[Path] = []
            for root, _, files in os.walk(source_path):
                try:
                    rel_parts = Path(root).relative_to(source_path).parts
                    if any(part.startswith(".") for part in rel_parts):
                        continue
                except Exception:
                    pass
                for f in files:
                    ext = os.path.splitext(f)[1].lower()
                    if ext in VALID_IMAGE_EXTENSIONS:
                        image_files.append(Path(root) / f)

            total = len(image_files)
            with self.lock:
                self.scan_state["total_files"] = total
                if total == 0:
                    self.scan_state["status"] = "error"
                    self.scan_state["error_message"] = (
                        "Không tìm thấy bất kỳ tệp ảnh nào (.jpg, .jpeg, .png, .webp, .bmp, .arw) trong thư mục này."
                    )
                    return
                self.scan_state["current_file"] = (
                    f"Đang kiểm tra và tải các mô hình ({detection_model} & {recognition_model})..."
                )

            local_processor.ensure_models()

            provider_info = get_ort_provider_info()
            use_gpu_pipeline = bool(
                provider_info["is_gpu"]
                and (detection_model != "yunet" or recognition_model != "sface")
            )

            max_workers = min(max(1, num_workers), os.cpu_count() or 4)
            cache_dir_str = str(self.cache_dir)
            models_dir_str = str(self.models_dir)

            faces_accumulator: List[dict] = []
            processed_count = 0

            if use_gpu_pipeline:
                io_workers = min(max(4, num_workers), 12)
                max_in_flight = min(io_workers * 2, 16)
                use_fixed_sq = detection_model in ("scrfd", "retinaface")
                with self.lock:
                    self.scan_state["current_file"] = (
                        f"Đang nạp mô hình lên {provider_info['device_label']}..."
                    )
                local_processor.load_models()
                with self.lock:
                    self.scan_state["current_file"] = (
                        f"Đang quét trên {provider_info['device_label']} ({io_workers} luồng tiền xử lý)..."
                    )

                executor = ThreadPoolExecutor(max_workers=io_workers)
                crop_writer = ThreadPoolExecutor(max_workers=2)
                try:
                    pending_futures = {}
                    img_idx = 0
                    total_imgs = len(image_files)

                    def submit_next_decode():
                        nonlocal img_idx
                        if img_idx < total_imgs:
                            img_file = image_files[img_idx]
                            future = executor.submit(
                                FaceProcessor.prepare_image_for_scan,
                                img_file,
                                detection_model,
                                det_size,
                                1920,
                                use_fixed_sq,
                            )
                            pending_futures[future] = img_file
                            img_idx += 1

                    for _ in range(min(total_imgs, max_in_flight)):
                        submit_next_decode()

                    while pending_futures:
                        if self.scan_stop_event.is_set():
                            break

                        if not self.scan_pause_event.is_set():
                            self.scan_pause_event.wait()
                            if self.scan_stop_event.is_set():
                                break

                        while (
                            len(pending_futures) < max_in_flight
                            and img_idx < total_imgs
                            and not self.scan_stop_event.is_set()
                            and self.scan_pause_event.is_set()
                        ):
                            submit_next_decode()

                        done, _ = wait(
                            list(pending_futures.keys()),
                            return_when=FIRST_COMPLETED,
                            timeout=0.5,
                        )

                        for future in done:
                            if self.scan_stop_event.is_set():
                                break
                            img_file = pending_futures.pop(future, None)
                            if img_file is None:
                                continue

                            processed_count += 1
                            with self.lock:
                                self.scan_state["current_file"] = img_file.name
                                self.scan_state["processed_files"] = processed_count

                            img = None
                            img_enhanced = None
                            try:
                                img, img_enhanced, eff_dim = future.result()
                                if img is not None:
                                    faces = local_processor.scan_decoded_image(
                                        img_file,
                                        img,
                                        self.cache_dir,
                                        precomputed_enhanced=img_enhanced,
                                        effective_max_dim_override=eff_dim,
                                        crop_writer=crop_writer,
                                    )
                                    if faces:
                                        faces_accumulator.extend(faces)
                                        with self.lock:
                                            self.scan_state["faces_found"] = (
                                                int(self.scan_state["faces_found"]) + len(faces)
                                            )
                            except Exception as e:
                                logger.warning("Lỗi khi xử lý ảnh GPU %s: %s", img_file.name, e)
                            finally:
                                del img, img_enhanced
                finally:
                    stopped = self.scan_stop_event.is_set()
                    executor.shutdown(wait=not stopped, cancel_futures=stopped)
                    crop_writer.shutdown(wait=True)
            else:
                with self.lock:
                    self.scan_state["current_file"] = f"Khởi tạo {max_workers} luồng xử lý song song..."

                if max_workers == 1:
                    local_processor.load_models()
                    for idx, img_file in enumerate(image_files):
                        if self.scan_stop_event.is_set():
                            break
                        if not self.scan_pause_event.is_set():
                            self.scan_pause_event.wait()
                            if self.scan_stop_event.is_set():
                                break

                        with self.lock:
                            self.scan_state["current_file"] = img_file.name
                            self.scan_state["processed_files"] = idx + 1
                        try:
                            faces = local_processor.scan_image(img_file, self.cache_dir)
                            if faces:
                                faces_accumulator.extend(faces)
                                with self.lock:
                                    self.scan_state["faces_found"] = int(self.scan_state["faces_found"]) + len(faces)
                        except Exception as e:
                            logger.warning("Lỗi khi xử lý ảnh %s: %s", img_file.name, e)
                else:
                    executor = ProcessPoolExecutor(
                        max_workers=max_workers,
                        initializer=_init_worker,
                        initargs=(
                            models_dir_str,
                            detection_model,
                            recognition_model,
                            min_sharpness,
                            flip_tta,
                            det_size,
                        ),
                    )
                    try:
                        pending_futures = {}
                        img_idx = 0
                        total_imgs = len(image_files)

                        def submit_next():
                            nonlocal img_idx
                            if img_idx < total_imgs:
                                img_file = image_files[img_idx]
                                args = (str(img_file), cache_dir_str)
                                future = executor.submit(_process_single_image, args)
                                pending_futures[future] = img_file.name
                                img_idx += 1

                        for _ in range(min(total_imgs, max_workers * 2)):
                            submit_next()

                        while pending_futures:
                            if self.scan_stop_event.is_set():
                                break

                            if not self.scan_pause_event.is_set():
                                self.scan_pause_event.wait()
                                if self.scan_stop_event.is_set():
                                    break

                            while (
                                len(pending_futures) < max_workers * 2
                                and img_idx < total_imgs
                                and not self.scan_stop_event.is_set()
                                and self.scan_pause_event.is_set()
                            ):
                                submit_next()

                            done, _ = wait(
                                list(pending_futures.keys()),
                                return_when=FIRST_COMPLETED,
                                timeout=0.5,
                            )

                            for future in done:
                                if future in pending_futures:
                                    processed_count += 1
                                    filename = pending_futures.pop(future)
                                    with self.lock:
                                        self.scan_state["current_file"] = filename
                                        self.scan_state["processed_files"] = processed_count

                                    try:
                                        faces = future.result()
                                        if faces:
                                            faces_accumulator.extend(faces)
                                            with self.lock:
                                                self.scan_state["faces_found"] = (
                                                    int(self.scan_state["faces_found"]) + len(faces)
                                                )
                                    except Exception as e:
                                        logger.warning("Lỗi khi xử lý ảnh %s: %s", filename, e)
                    finally:
                        stopped = self.scan_stop_event.is_set()
                        executor.shutdown(wait=not stopped, cancel_futures=stopped)

            # Abort cleanly when stopped — do not mark done, cluster partial data, or log scan history
            if self.scan_stop_event.is_set():
                with self.lock:
                    self.scan_state["status"] = "idle"
                    self.scan_state["current_file"] = "Đã dừng quét."
                return

            with self.lock:
                self.scan_results = faces_accumulator
                self.face_index = {f["id"]: f for f in faces_accumulator}
                self.allowed_original_paths = {
                    Path(f["original_image"]).resolve()
                    for f in faces_accumulator
                    if f.get("original_image")
                }
                self.scan_state["current_file"] = "Đang tối ưu phân nhóm khuôn mặt..."

            if len(faces_accumulator) >= 2:
                optimal_eps = FaceClusterer.auto_tune_epsilon(
                    faces_accumulator,
                    eps_offset=self.learning_store.get_eps_offset(),
                    method=clustering_method,
                    recognition_model=recognition_model,
                )
            else:
                optimal_eps = FaceClusterer.get_model_profile(recognition_model)["default_eps"]

            with self.lock:
                self.current_cluster_eps = optimal_eps
                self.current_clustering_method = clustering_method
                self.run_clustering(eps=optimal_eps, method=clustering_method)
                self.scan_state["optimal_eps"] = round(optimal_eps, 3)
                self.scan_state["optimal_sensitivity"] = round(1.0 - optimal_eps, 2)
                self.scan_state["status"] = "done"

            duration_seconds = round(time.monotonic() - scan_started, 2)
            self.history_store.add_event(
                "scan",
                {
                    "directory": str(source_path),
                    "source_dir": str(source_path),
                    "total_files": total,
                    "files_count": total,
                    "faces_found": len(faces_accumulator),
                    "detection_model": detection_model,
                    "det_model": detection_model,
                    "recognition_model": recognition_model,
                    "rec_model": recognition_model,
                    "clustering_method": clustering_method,
                    "min_sharpness": min_sharpness,
                    "flip_tta": bool(flip_tta),
                    "det_size": int(det_size),
                    "duration_seconds": duration_seconds,
                },
            )

        except Exception as e:
            logger.exception("Background scanning critical error: %s", e)
            with self.lock:
                self.scan_state["status"] = "error"
                self.scan_state["error_message"] = f"Lỗi hệ thống trong quá trình quét: {str(e)}"

    def reset_session(self):
        """Stop any running scan thread safely, then clear all session state and cache."""
        with self.lock:
            thread = self.scan_thread
            if self.scan_state["status"] in ("scanning", "paused"):
                self.scan_stop_event.set()
                self.scan_pause_event.set()

        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=10.0)

        with self.lock:
            self.scan_results.clear()
            self.face_index.clear()
            self.allowed_original_paths.clear()
            self.clustered_groups.clear()
            self.person_names.clear()
            self.pending_cluster_names.clear()
            self.face_person_names.clear()
            self.custom_assignments.clear()
            self.current_source_dir = None
            self.target_people = None
            self.scan_state = self._default_scan_state()
            self.clear_face_cache_dir()

    def apply_learned_must_links(self, face_map: dict):
        """Union-find merge of clusters/faces confirmed as same person within active scope."""
        scope = self.current_session_scope()
        components = self.learning_store.get_must_link_components(session_scope=scope)
        if components:
            for face in face_map.values():
                cid = face["cluster_id"]
                if cid in components:
                    face["cluster_id"] = components[cid]

        face_components = self.learning_store.get_face_must_link_components(session_scope=scope)
        if face_components:
            root_to_cid: Dict[str, str] = {}
            for face in face_map.values():
                sig = FaceLearningStore.face_signature(face)
                if sig in face_components:
                    root = face_components[sig]
                    if root not in root_to_cid:
                        root_to_cid[root] = face["cluster_id"]
                    else:
                        face["cluster_id"] = root_to_cid[root]

    @staticmethod
    def _default_name_for_cluster(cluster_id: str) -> str:
        if cluster_id == "person_unidentified":
            return "Chưa xác định (ảnh lẻ)"
        tail = cluster_id.split("_")[-1]
        if "person_unidentified" in cluster_id:
            return f"Người chưa biết {tail}"
        try:
            num = int(tail) + 1
            return f"Nhóm người {num}"
        except ValueError:
            return f"Nhóm {cluster_id}"

    def run_clustering(
        self,
        eps: Optional[float] = None,
        method: Optional[str] = None,
        target_people=_UNSET,
        group_unidentified=_UNSET,
    ):
        """Run clustering and merge manual overrides & majority-voted person names."""
        with self.lock:
            if eps is None:
                eps = self.current_cluster_eps
            else:
                self.current_cluster_eps = eps

            if method is None:
                method = self.current_clustering_method
            else:
                self.current_clustering_method = method

            if target_people is not _UNSET:
                self.target_people = (
                    int(target_people) if target_people is not None and int(target_people) > 0 else None
                )

            if group_unidentified is not _UNSET and group_unidentified is not None:
                self.group_unidentified = bool(group_unidentified)

            if not self.scan_results:
                self.clustered_groups = {}
                return

            updated_faces, _ = FaceClusterer.cluster_faces(
                self.scan_results,
                eps=eps,
                method=method,
                recognition_model=self.current_recognition_model,
                target_people=self.target_people,
                group_unidentified=self.group_unidentified,
            )
            face_map = {face["id"]: face for face in updated_faces}

            for face_id, target_cluster in self.custom_assignments.items():
                if face_id in face_map:
                    face_map[face_id]["cluster_id"] = target_cluster

            self.apply_learned_must_links(face_map)

            # Group faces by assigned cluster_id before resolving names
            cid_to_faces: Dict[str, List[dict]] = {}
            for face in face_map.values():
                cid_to_faces.setdefault(face["cluster_id"], []).append(face)

            resolved_names: Dict[str, str] = {}
            for cid, faces in cid_to_faces.items():
                if cid in self.pending_cluster_names:
                    resolved_names[cid] = self.pending_cluster_names[cid]
                    continue

                votes = Counter(
                    self.face_person_names[f["id"]]
                    for f in faces
                    if f["id"] in self.face_person_names
                )
                if votes:
                    resolved_names[cid] = votes.most_common(1)[0][0]
                else:
                    resolved_names[cid] = self._default_name_for_cluster(cid)

            name_to_group: Dict[str, dict] = {}
            for cid, faces in cid_to_faces.items():
                person_name = resolved_names[cid]
                if person_name not in name_to_group:
                    name_to_group[person_name] = {
                        "cluster_id": cid,
                        "person_name": person_name,
                        "faces": [],
                    }
                for face in faces:
                    face["person_name"] = person_name
                    name_to_group[person_name]["faces"].append(face)

            new_person_names: Dict[str, str] = {}
            for group in name_to_group.values():
                rep_cluster_id = group["cluster_id"]
                new_person_names[rep_cluster_id] = group["person_name"]
                for face in group["faces"]:
                    face["cluster_id"] = rep_cluster_id

            # Preserve pending empty custom clusters if not yet populated
            for cid, pname in self.pending_cluster_names.items():
                if cid not in new_person_names:
                    new_person_names[cid] = pname

            self.person_names = new_person_names
            sorted_groups = sorted(
                name_to_group.values(),
                key=lambda g: (g["cluster_id"] == "person_unidentified", -len(g["faces"])),
            )
            self.clustered_groups = {g["cluster_id"]: g for g in sorted_groups}

    def merge_clusters(self, source_cluster_id: str, target_cluster_id: str) -> dict:
        """Move all faces from source cluster into target and record prototype."""
        with self.lock:
            if source_cluster_id == target_cluster_id:
                return {"moved_count": 0, "source_name": "", "target_name": ""}
            if (
                source_cluster_id not in self.clustered_groups
                or target_cluster_id not in self.clustered_groups
            ):
                raise HTTPException(status_code=400, detail="Một trong hai nhóm không tồn tại.")

            src_group = self.clustered_groups[source_cluster_id]
            tgt_group = self.clustered_groups[target_cluster_id]
            orig_src_name = self.person_names.get(source_cluster_id) or src_group.get("person_name", "")
            orig_tgt_name = self.person_names.get(target_cluster_id) or tgt_group.get("person_name", "")

            if len(src_group["faces"]) > len(tgt_group["faces"]):
                source_cluster_id, target_cluster_id = target_cluster_id, source_cluster_id
                src_group, tgt_group = tgt_group, src_group

            target_name = self.person_names.get(target_cluster_id) or tgt_group.get("person_name", "")
            moved_count = len(src_group["faces"])

            for face in src_group["faces"]:
                self.custom_assignments[face["id"]] = target_cluster_id
                if (
                    target_name
                    and not target_name.startswith("Nhóm người")
                    and not target_name.startswith("Người chưa")
                    and not target_name.startswith("Chưa xác định")
                ):
                    self.face_person_names[face["id"]] = target_name

            if target_name:
                self.person_names[target_cluster_id] = target_name

            if (
                target_name
                and not target_name.startswith("Nhóm người")
                and not target_name.startswith("Người chưa")
                and not target_name.startswith("Chưa xác định")
            ):
                for face in tgt_group.get("faces", []):
                    raw = self.face_index.get(face["id"])
                    if raw and raw.get("embedding"):
                        self.learning_store.add_person_prototype(
                            target_name,
                            raw["embedding"],
                            recognition_model=self.current_recognition_model,
                        )
                        break

            return {
                "moved_count": moved_count,
                "source_name": orig_src_name,
                "target_name": orig_tgt_name,
            }

    def move_faces(self, face_ids: List[str], target_cluster_id: str) -> dict:
        """Validate and move one or more faces to an existing or named pending cluster."""
        with self.lock:
            if not re.match(CLUSTER_ID_PATTERN, target_cluster_id):
                raise HTTPException(status_code=400, detail="Mã nhóm đích không hợp lệ.")
            if (
                target_cluster_id not in self.clustered_groups
                and target_cluster_id not in self.pending_cluster_names
                and target_cluster_id not in self.person_names
            ):
                raise HTTPException(status_code=400, detail="Nhóm đích không tồn tại.")

            missing = [fid for fid in face_ids if fid not in self.face_index]
            if missing:
                raise HTTPException(status_code=404, detail=f"Không tìm thấy khuôn mặt: {missing[0]}")

            from_group_name = ""
            first_face = self.face_index[face_ids[0]]
            for grp in self.clustered_groups.values():
                if any(f["id"] == face_ids[0] for f in grp.get("faces", [])):
                    from_group_name = grp.get("person_name", "")
                    break

            target_name = (
                self.pending_cluster_names.get(target_cluster_id)
                or self.person_names.get(target_cluster_id)
                or (
                    self.clustered_groups[target_cluster_id].get("person_name", "")
                    if target_cluster_id in self.clustered_groups
                    else ""
                )
            )

            for fid in face_ids:
                self.custom_assignments[fid] = target_cluster_id
                if (
                    target_name
                    and not target_name.startswith("Nhóm người")
                    and not target_name.startswith("Người chưa")
                    and not target_name.startswith("Chưa xác định")
                ):
                    self.face_person_names[fid] = target_name
                else:
                    self.face_person_names.pop(fid, None)

            self.run_clustering()
            # Clean up pending name once faces have populated it
            self.pending_cluster_names.pop(target_cluster_id, None)

            return {
                "moved_count": len(face_ids),
                "from_group_name": from_group_name,
                "to_group_name": target_name,
                "face_crop_image": first_face.get("crop_image", ""),
                "photo_name": first_face.get("original_image_name", ""),
            }

    def assign_unidentified_faces(
        self,
        min_similarity: Optional[float] = None,
        min_margin: float = 0.04,
        named_only: Optional[bool] = None,
    ) -> dict:
        """Auto-assign unidentified faces to named or multi-face anchor groups."""
        with self.lock:
            if not self.scan_results or not self.clustered_groups:
                raise HTTPException(
                    status_code=400, detail="Chưa có dữ liệu phân nhóm để xử lý."
                )

            res = FaceClusterer.assign_unidentified_multiview(
                self.scan_results,
                self.clustered_groups,
                recognition_model=self.current_recognition_model,
                min_similarity=min_similarity,
                min_margin=min_margin,
                named_only=named_only,
            )
            assignments = res["assignments"]
            if assignments:
                for fid, info in assignments.items():
                    target_cid = info["cluster_id"]
                    target_name = info["person_name"]
                    self.custom_assignments[fid] = target_cid
                    if not FaceClusterer._is_default_group_name(target_name):
                        self.face_person_names[fid] = target_name
                self.run_clustering()

            remaining_unid = 0
            for grp in self.clustered_groups.values():
                cid = grp.get("cluster_id", "")
                if cid == "person_unidentified" or cid.startswith("person_unidentified_"):
                    remaining_unid += len(grp.get("faces", []))

            return {
                "assigned_count": len(assignments),
                "remaining_unidentified": remaining_unid,
                "mode": res["mode"],
                "target_groups_count": res["target_groups_count"],
                "groups": list(self.clustered_groups.values()),
            }
