import functools
import gc
import hashlib
import logging
import os
import shutil
import urllib.request
import uuid
from itertools import product
from math import ceil
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

_PROVIDER_PRIORITY = (
    ("CUDAExecutionProvider", "CUDA GPU", True),
    ("DmlExecutionProvider", "DirectML GPU", True),
    ("ROCMExecutionProvider", "ROCm GPU", True),
    ("OpenVINOExecutionProvider", "OpenVINO", False),
    ("CPUExecutionProvider", "CPU", False),
)


def get_ort_provider_info(available_providers=None) -> dict:
    """Select the highest-priority ONNX Runtime execution provider available."""
    if available_providers is None:
        try:
            available_providers = ort.get_available_providers()
        except Exception:
            available_providers = ["CPUExecutionProvider"]

    available = list(available_providers)
    force_cpu = os.environ.get("FACE_SORTER_DEVICE", "").strip().lower() == "cpu"

    if not force_cpu:
        for provider_name, label, is_gpu in _PROVIDER_PRIORITY:
            if provider_name in available:
                providers = [provider_name]
                if provider_name != "CPUExecutionProvider" and "CPUExecutionProvider" in available:
                    providers.append("CPUExecutionProvider")
                elif "CPUExecutionProvider" not in providers:
                    providers.append("CPUExecutionProvider")
                return {
                    "providers": providers,
                    "primary": provider_name,
                    "device_label": label,
                    "is_gpu": is_gpu,
                    "available_providers": available,
                }

    return {
        "providers": ["CPUExecutionProvider"],
        "primary": "CPUExecutionProvider",
        "device_label": "CPU",
        "is_gpu": False,
        "available_providers": available,
    }


# --- Module-level worker support for ProcessPoolExecutor ---
# Each worker process keeps its own FaceProcessor instance in this global variable.
# This avoids re-loading RetinaFace + ArcFace models for every single image.
_worker_processor = None

def _init_worker(
    models_dir_str,
    det_model="scrfd",
    rec_model="arcface_r50",
    min_sharpness=None,
    flip_tta: bool = False,
    det_size: int = 1280,
):
    """Called once when a worker process starts. Loads models into process-local global."""
    global _worker_processor
    _worker_processor = FaceProcessor(
        models_dir=models_dir_str,
        detection_model=det_model,
        recognition_model=rec_model,
        min_sharpness=min_sharpness,
        flip_tta=flip_tta,
        det_size=det_size,
    )
    _worker_processor.load_models()

def _process_single_image(args):
    """
    Top-level function callable by ProcessPoolExecutor.
    Receives (img_path_str, cache_dir_str) and returns list of face dicts.
    Uses the process-local _worker_processor initialized by _init_worker.
    """
    global _worker_processor
    img_path_str, cache_dir_str = args
    try:
        results = _worker_processor.scan_image(img_path_str, cache_dir_str)
        # Explicit GC after processing RAW images to free large buffers in worker memory
        if Path(img_path_str).suffix.lower() == ".arw":
            gc.collect()
        return results
    except Exception as e:
        logger.warning("Worker error processing %s: %s", img_path_str, e)
        return []

class FaceProcessor:
    SCRFD_URL = "https://huggingface.co/yolkailtd/face-swap-models/resolve/main/insightface/models/buffalo_l/det_10g.onnx"
    RETINAFACE_URL = "https://github.com/yakhyo/retinaface-pytorch/releases/download/v0.0.1/retinaface_mv1_0.25.onnx"
    ARCFACE_URL = "https://huggingface.co/yolkailtd/face-swap-models/resolve/main/insightface/models/buffalo_l/w600k_r50.onnx"
    GLINTR100_URL = "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/glintr100.onnx"

    MIN_LAPLACIAN_VAR = 120.0  # Minimum sharpness score (blurry face filter)
    MAX_BLACK_RATIO = 0.10     # Maximum pure black pixels ratio (cropped face filter)
    
    # RetinaFace MobileNet0.25 standard anchor config
    cfg_mnet = {
        'min_sizes': [[16, 32], [64, 128], [256, 512]],
        'steps': [8, 16, 32],
        'variance': [0.1, 0.2],
        'clip': False,
    }
    
    # ArcFace standard 112x112 aligned template landmarks in BGR/RGB order
    # (InsightFace standard eye-nose-mouth reference coordinates, centered at x=56)
    arcface_src_pts = np.array([
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041]   # right mouth corner
    ], dtype=np.float32)

    # Optional known SHA-256 checksums keyed by filename for integrity checks when configured
    MODEL_SHA256 = {}
    
    def __init__(
        self,
        models_dir=None,
        detection_model="scrfd",
        recognition_model="arcface_r50",
        min_sharpness=None,
        flip_tta: bool = False,
        det_size: int = 1280,
    ):
        if models_dir is None:
            models_dir = Path(__file__).parent.parent / "models"

        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.detection_model = detection_model
        self.recognition_model = recognition_model
        self.min_sharpness = (
            self.MIN_LAPLACIAN_VAR if min_sharpness is None else float(min_sharpness)
        )
        self.flip_tta = bool(flip_tta)
        self.det_size = int(det_size)

        # Setup paths based on selected models
        if detection_model == "yunet":
            self.detector_path = self.models_dir / "face_detection_yunet_2023mar.onnx"
            self.detector_url = "https://github.com/opencv/opencv_zoo/raw/master/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
            self.detector_name = "YuNet (Phát hiện khuôn mặt)"
            self.min_det_score = 0.60
        elif detection_model == "retinaface":
            self.detector_path = self.models_dir / "retinaface_mv1_0.25.onnx"
            self.detector_url = self.RETINAFACE_URL
            self.detector_name = "RetinaFace (Phát hiện khuôn mặt)"
            self.min_det_score = 0.72
        else:
            self.detection_model = "scrfd"
            self.detector_path = self.models_dir / "det_10g.onnx"
            self.detector_url = self.SCRFD_URL
            self.detector_name = "SCRFD 10G (Phát hiện khuôn mặt)"
            self.min_det_score = 0.50

        self.secondary_recognizer_path = None
        self.secondary_recognizer_url = None
        self.secondary_recognizer_name = None

        if recognition_model == "ensemble_r100_r50":
            self.recognizer_path = self.models_dir / "glintr100.onnx"
            self.recognizer_url = self.GLINTR100_URL
            self.recognizer_name = "Glint360K ResNet100 FP32 (Ensemble 1/2)"
            self.secondary_recognizer_path = self.models_dir / "w600k_r50.onnx"
            self.secondary_recognizer_url = self.ARCFACE_URL
            self.secondary_recognizer_name = "ArcFace ResNet50 (Ensemble 2/2)"
        elif recognition_model in ("glintr100", "arcface_r100"):
            self.recognizer_path = self.models_dir / "glintr100.onnx"
            self.recognizer_url = self.GLINTR100_URL
            self.recognizer_name = "Glint360K ResNet100 FP32 (Nhận diện khuôn mặt)"
        elif recognition_model == "sface":
            self.recognizer_path = self.models_dir / "face_recognition_sface_2021dec.onnx"
            self.recognizer_url = "https://github.com/opencv/opencv_zoo/raw/master/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
            self.recognizer_name = "SFace (Nhận diện khuôn mặt)"
        else:
            self.recognizer_path = self.models_dir / "w600k_r50.onnx"
            self.recognizer_url = self.ARCFACE_URL
            self.recognizer_name = "ArcFace ResNet50 (Nhận diện khuôn mặt)"

        self.detector_session = None
        self.recognizer_session = None
        self.secondary_recognizer_session = None
        self.secondary_rec_input_name = None
        self.secondary_rec_output_name = None
        self.detector = None
        self.recognizer = None
        self.active_provider = "CPUExecutionProvider"
        self.is_gpu_active = False
        self._rec_supports_batch = None
        self._rec_batch_session_id = None
        self._rec_batch_support = {}

    @staticmethod
    def select_providers(available_providers=None) -> dict:
        return get_ort_provider_info(available_providers=available_providers)

    @staticmethod
    def _build_session_options(provider_info: dict) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in provider_info["providers"]:
            # DirectML requires sequential execution & disabled mem pattern for dynamic input shapes
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if provider_info["is_gpu"]:
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
        else:
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
        return opts

    def _create_ort_session(self, model_path: Path, opts: ort.SessionOptions, provider_info: dict):
        providers = provider_info["providers"]
        try:
            session = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
            active = session.get_providers()
            if active:
                self.active_provider = active[0]
            return session
        except Exception as e:
            if providers != ["CPUExecutionProvider"]:
                logger.warning(
                    "Accelerator provider %s failed for %s (%s); falling back to CPUExecutionProvider.",
                    providers,
                    model_path.name,
                    e,
                )
                cpu_opts = ort.SessionOptions()
                cpu_opts.log_severity_level = 3
                cpu_opts.intra_op_num_threads = 2
                cpu_opts.inter_op_num_threads = 1
                cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.active_provider = "CPUExecutionProvider"
                return ort.InferenceSession(
                    str(model_path), sess_options=cpu_opts, providers=["CPUExecutionProvider"]
                )
            raise

    def ensure_models(self, progress_callback=None):
        """Ensures both selected face detection and recognition model files are downloaded locally."""
        def download_with_progress(url, dest_path, model_name):
            if dest_path.exists():
                # Check if it's not a tiny file (pointer)
                if dest_path.stat().st_size > 1_000_000:
                    return
                dest_path.unlink()

            if progress_callback:
                progress_callback(f"Đang tải mô hình {model_name}...")

            logger.info("Downloading %s from %s to %s...", model_name, url, dest_path)

            # Download with standard browser User-Agent header to bypass HF blocks
            req = urllib.request.Request(
                url,
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}
            )
            tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
            try:
                with urllib.request.urlopen(req, timeout=60) as response, open(tmp_path, 'wb') as out_file:
                    shutil.copyfileobj(response, out_file, length=1024 * 1024)

                # Verify file size
                if tmp_path.stat().st_size < 1_000_000:
                    raise RuntimeError(
                        f"Tải mô hình {model_name} thất bại hoặc tệp tin bị hỏng (kích thước quá nhỏ)."
                    )

                expected_sha = self.MODEL_SHA256.get(dest_path.name)
                if expected_sha:
                    hasher = hashlib.sha256()
                    with open(tmp_path, "rb") as f:
                        for chunk in iter(lambda: f.read(1024 * 1024), b""):
                            hasher.update(chunk)
                    actual_sha = hasher.hexdigest()
                    if actual_sha.lower() != expected_sha.lower():
                        raise RuntimeError(
                            f"Mã kiểm tra SHA-256 của mô hình {model_name} không khớp."
                        )

                os.replace(tmp_path, dest_path)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink()
                raise

        download_with_progress(self.detector_url, self.detector_path, self.detector_name)
        download_with_progress(self.recognizer_url, self.recognizer_path, self.recognizer_name)
        if self.secondary_recognizer_path is not None:
            download_with_progress(
                self.secondary_recognizer_url,
                self.secondary_recognizer_path,
                self.secondary_recognizer_name,
            )

    def load_models(self):
        """Initializes ONNX Runtime sessions or OpenCV structures for selected models."""
        self.ensure_models()

        provider_info = get_ort_provider_info()
        opts = self._build_session_options(provider_info)
        self.active_provider = provider_info["primary"]
        self._rec_supports_batch = None
        self._rec_batch_session_id = None
        self._rec_batch_support = {}
        self.secondary_recognizer_session = None
        self.secondary_rec_input_name = None
        self.secondary_rec_output_name = None

        # Initialize detector session or OpenCV structure
        if self.detection_model == "yunet":
            self.detector = cv2.FaceDetectorYN.create(
                str(self.detector_path),
                "",
                (112, 112),
                scoreThreshold=0.6,
                nmsThreshold=0.3
            )
        elif self.detection_model == "scrfd":
            self.detector_session = self._create_ort_session(self.detector_path, opts, provider_info)
            self.det_input_name = self.detector_session.get_inputs()[0].name
            self.det_output_names = [o.name for o in self.detector_session.get_outputs()]
        else:
            self.detector_session = self._create_ort_session(self.detector_path, opts, provider_info)

            # Query and map input/output names dynamically to be bulletproof against ONNX changes
            self.det_input_name = self.detector_session.get_inputs()[0].name
            self.det_output_names = [o.name for o in self.detector_session.get_outputs()]

            # Resolve output names by analyzing their static output dimension signatures
            self.det_loc_name = None
            self.det_conf_name = None
            self.det_landms_name = None

            for out in self.detector_session.get_outputs():
                shape = out.shape
                if len(shape) == 3:
                    last_dim = shape[2]
                    if last_dim == 4:
                        self.det_loc_name = out.name
                    elif last_dim == 2:
                        self.det_conf_name = out.name
                    elif last_dim == 10:
                        self.det_landms_name = out.name

            # Fallback to index-based ordering if dynamic detection finds anomalies
            if not (self.det_loc_name and self.det_conf_name and self.det_landms_name):
                self.det_loc_name = self.det_output_names[0]
                self.det_conf_name = self.det_output_names[1]
                self.det_landms_name = self.det_output_names[2]
        
        # Initialize recognizer session or OpenCV structure
        if self.recognition_model == "sface":
            self.recognizer = cv2.FaceRecognizerSF.create(
                str(self.recognizer_path),
                ""
            )
        else:
            self.recognizer_session = self._create_ort_session(self.recognizer_path, opts, provider_info)
            self.rec_input_name = self.recognizer_session.get_inputs()[0].name
            self.rec_output_name = self.recognizer_session.get_outputs()[0].name
            if (
                self.recognition_model == "ensemble_r100_r50"
                and self.secondary_recognizer_path is not None
            ):
                self.secondary_recognizer_session = self._create_ort_session(
                    self.secondary_recognizer_path, opts, provider_info
                )
                self.secondary_rec_input_name = self.secondary_recognizer_session.get_inputs()[0].name
                self.secondary_rec_output_name = (
                    self.secondary_recognizer_session.get_outputs()[0].name
                )

        self.is_gpu_active = bool(
            provider_info["is_gpu"] and self.active_provider != "CPUExecutionProvider"
        )

    @staticmethod
    @functools.lru_cache(maxsize=32)
    def _generate_priors_cached(height: int, width: int) -> np.ndarray:
        """Cached MobileNet0.25 anchor box generation for a given (height, width)."""
        min_sizes = FaceProcessor.cfg_mnet['min_sizes']
        steps = FaceProcessor.cfg_mnet['steps']

        feature_maps = [
            [ceil(height / step), ceil(width / step)]
            for step in steps
        ]

        anchors = []
        for k, f in enumerate(feature_maps):
            min_sizes_k = min_sizes[k]
            for i, j in product(range(f[0]), range(f[1])):
                for min_size in min_sizes_k:
                    s_kx = min_size / width
                    s_ky = min_size / height
                    cx = (j + 0.5) * steps[k] / width
                    cy = (i + 0.5) * steps[k] / height
                    anchors.append([cx, cy, s_kx, s_ky])

        return np.array(anchors, dtype=np.float32)

    def _generate_priors(self, image_size):
        """
        Generates anchor boxes (priors) for the given image size (h, w)
        matching the MobileNet0.25 feature strides and scales.
        """
        return self._generate_priors_cached(int(image_size[0]), int(image_size[1]))

    def _decode_boxes(self, loc, priors):
        """
        Decodes bounding boxes from location offsets relative to priors.
        loc shape: [num_anchors, 4] where elements are [dx, dy, dw, dh]
        priors shape: [num_anchors, 4] where elements are [cx, cy, pw, ph]
        Returns: decoded boxes of shape [num_anchors, 4] in corner coordinates [x1, y1, x2, y2]
        """
        variance = self.cfg_mnet['variance']
        boxes = np.zeros_like(loc)
        # cx = prior_cx + dx * var[0] * prior_pw
        # cy = prior_cy + dy * var[0] * prior_ph
        boxes[:, 0:2] = priors[:, 0:2] + loc[:, 0:2] * variance[0] * priors[:, 2:4]
        # w = prior_pw * exp(dw * var[1])
        # h = prior_ph * exp(dh * var[1])
        boxes[:, 2:4] = priors[:, 2:4] * np.exp(loc[:, 2:4] * variance[1])
        
        # Convert [cx, cy, w, h] to [x1, y1, x2, y2]
        boxes[:, 0:2] -= boxes[:, 2:4] / 2
        boxes[:, 2:4] += boxes[:, 0:2]
        return boxes

    def _decode_landmarks(self, pre, priors):
        """
        Decodes facial landmarks from offsets relative to priors.
        pre shape: [num_anchors, 10]
        priors shape: [num_anchors, 4]
        Returns: decoded landmarks of shape [num_anchors, 10] as [x1, y1, ..., x5, y5]
        """
        variance = self.cfg_mnet['variance']
        landms = np.zeros_like(pre)
        for i in range(5):
            idx = i * 2
            # lx = prior_cx + l_dx * var[0] * prior_pw
            # ly = prior_cy + l_dy * var[0] * prior_ph
            landms[:, idx:idx+2] = priors[:, 0:2] + pre[:, idx:idx+2] * variance[0] * priors[:, 2:4]
        return landms

    @staticmethod
    def _apply_clahe(img):
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve
        face detection in challenging lighting conditions common in yearbook photos.
        Operates on the L channel of LAB color space to preserve color.
        """
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_channel)
        
        enhanced_lab = cv2.merge([l_enhanced, a_channel, b_channel])
        enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        return enhanced_bgr

    @staticmethod
    @functools.lru_cache(maxsize=32)
    def _scrfd_anchor_centers(height: int, width: int, stride: int, num_anchors: int = 2) -> np.ndarray:
        """Cached anchor centers for SCRFD 10G feature maps at a given (height, width, stride)."""
        fh, fw = height // stride, width // stride
        centers = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape((-1, 2))
        if num_anchors > 1:
            centers = np.stack([centers] * num_anchors, axis=1).reshape((-1, 2))
        return centers

    @staticmethod
    def _distance2bbox(points: np.ndarray, distance: np.ndarray, max_shape=None) -> np.ndarray:
        """Decode SCRFD distance offsets [left, top, right, bottom] to [x1, y1, x2, y2]."""
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        if max_shape is not None:
            x1 = np.clip(x1, 0, max_shape[1])
            y1 = np.clip(y1, 0, max_shape[0])
            x2 = np.clip(x2, 0, max_shape[1])
            y2 = np.clip(y2, 0, max_shape[0])
        return np.stack([x1, y1, x2, y2], axis=-1)

    @staticmethod
    def _distance2kps(points: np.ndarray, distance: np.ndarray, max_shape=None) -> np.ndarray:
        """Decode SCRFD 5-point facial landmark offsets [dx0, dy0, ..., dx4, dy4]."""
        preds = []
        for i in range(0, distance.shape[1], 2):
            px = points[:, 0] + distance[:, i]
            py = points[:, 1] + distance[:, i + 1]
            if max_shape is not None:
                px = np.clip(px, 0, max_shape[1])
                py = np.clip(py, 0, max_shape[0])
            preds.append(np.stack([px, py], axis=-1))
        return np.concatenate(preds, axis=-1)

    def _detect_faces_scrfd(
        self, img_detect, scale_x, scale_y, score_thresh=0.50, fixed_square_dim=None
    ):
        """Run InsightFace SCRFD 10G inference and decode multi-stride boxes & 5 landmarks."""
        dh, dw = img_detect.shape[:2]
        if fixed_square_dim is not None:
            sq = max(32, ceil(max(dh, dw, int(fixed_square_dim)) / 32) * 32)
            pad_h, pad_w = sq, sq
        else:
            pad_h = max(32, ceil(dh / 32) * 32)
            pad_w = max(32, ceil(dw / 32) * 32)
        if pad_h != dh or pad_w != dw:
            padded = np.zeros((pad_h, pad_w, 3), dtype=np.uint8)
            padded[:dh, :dw] = img_detect
        else:
            padded = img_detect

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        img_input = (rgb.astype(np.float32) - 127.5) / 128.0
        img_input = np.expand_dims(img_input.transpose(2, 0, 1), axis=0)

        try:
            outputs = self.detector_session.run(
                self.det_output_names, {self.det_input_name: img_input}
            )
        except Exception as e:
            logger.warning("SCRFD inference error: %s", e)
            return []

        fmc = 3
        strides = (8, 16, 32)
        num_anchors = 2
        if len(outputs) < fmc * 3:
            logger.warning("Unexpected SCRFD output count: %d", len(outputs))
            return []

        result_faces = []
        inv_box = np.array([scale_x, scale_y, scale_x, scale_y], dtype=np.float32)
        inv_lms = np.array([scale_x, scale_y] * 5, dtype=np.float32)

        for idx, stride in enumerate(strides):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outputs[idx + fmc * 2].reshape(-1, 10) * stride
            centers = self._scrfd_anchor_centers(pad_h, pad_w, stride, num_anchors)

            pos_inds = np.where(scores >= score_thresh)[0]
            if pos_inds.size == 0:
                continue

            bboxes = self._distance2bbox(centers[pos_inds], bbox_preds[pos_inds], max_shape=(dh, dw))
            kps = self._distance2kps(centers[pos_inds], kps_preds[pos_inds], max_shape=(dh, dw))
            pos_scores = scores[pos_inds]

            for i in range(len(bboxes)):
                box = bboxes[i] / inv_box
                lms = kps[i] / inv_lms
                x1, y1, x2, y2 = box
                face_arr = np.zeros(15, dtype=np.float32)
                face_arr[0] = x1
                face_arr[1] = y1
                face_arr[2] = x2 - x1
                face_arr[3] = y2 - y1
                face_arr[4:14] = lms
                face_arr[14] = float(pos_scores[i])
                result_faces.append(face_arr)

        return result_faces

    def _detect_faces_at_scale(
        self, img, max_dim, pre_scaled=False, orig_shape=None, fixed_square_dim=None
    ):
        """
        Detect faces in image at a specific max dimension scale using SCRFD, RetinaFace, or YuNet.
        When pre_scaled=True, `img` is already resized to fit `max_dim` and `orig_shape`
        provides `(orig_h, orig_w)` for mapping coordinates back to original space.
        Returns a list of 15-element arrays compatible with OpenCV YN format.
        """
        if pre_scaled and orig_shape is not None:
            orig_h, orig_w = orig_shape[:2]
            dh, dw = img.shape[:2]
            scale_x = dw / orig_w
            scale_y = dh / orig_h
            img_detect = img
        else:
            h, w = img.shape[:2]
            scale = 1.0
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                new_w = int(w * scale)
                new_h = int(h * scale)
                img_detect = cv2.resize(img, (new_w, new_h))
            else:
                img_detect = img
            dh, dw = img_detect.shape[:2]
            scale_x = scale
            scale_y = scale

        if self.detection_model == "yunet":
            self.detector.setInputSize((dw, dh))
            _, faces = self.detector.detect(img_detect)

            result_faces = []
            if faces is not None:
                for face in faces:
                    face_arr = face.copy()
                    face_arr[0] = face_arr[0] / scale_x
                    face_arr[1] = face_arr[1] / scale_y
                    face_arr[2] = face_arr[2] / scale_x
                    face_arr[3] = face_arr[3] / scale_y
                    face_arr[4:14:2] = face_arr[4:14:2] / scale_x
                    face_arr[5:14:2] = face_arr[5:14:2] / scale_y
                    result_faces.append(face_arr)
            return result_faces

        if self.detection_model == "scrfd":
            return self._detect_faces_scrfd(
                img_detect,
                scale_x,
                scale_y,
                score_thresh=self.min_det_score,
                fixed_square_dim=fixed_square_dim,
            )

        # Preprocessing: BGR mean subtraction, channel transpose, batch expand for RetinaFace ONNX
        if fixed_square_dim is not None:
            sq = max(32, ceil(max(dh, dw, int(fixed_square_dim)) / 32) * 32)
            canvas = np.zeros((sq, sq, 3), dtype=np.float32)
            sub = img_detect.astype(np.float32)
            sub -= np.array([104.0, 117.0, 123.0], dtype=np.float32)
            canvas[:dh, :dw] = sub
            img_input = np.expand_dims(canvas.transpose(2, 0, 1), axis=0)
            infer_h, infer_w = sq, sq
        else:
            img_input = img_detect.astype(np.float32)
            img_input -= np.array([104.0, 117.0, 123.0], dtype=np.float32)
            img_input = img_input.transpose(2, 0, 1)  # (H, W, C) -> (C, H, W)
            img_input = np.expand_dims(img_input, axis=0)  # (1, C, H, W)
            infer_h, infer_w = dh, dw

        try:
            outputs = self.detector_session.run(
                [self.det_loc_name, self.det_conf_name, self.det_landms_name],
                {self.det_input_name: img_input}
            )

            loc = None
            conf = None
            landms = None

            for idx, out_name in enumerate([self.det_loc_name, self.det_conf_name, self.det_landms_name]):
                out_val = outputs[idx]
                if out_name == self.det_loc_name:
                    loc = out_val[0]
                elif out_name == self.det_conf_name:
                    conf = out_val[0]
                elif out_name == self.det_landms_name:
                    landms = out_val[0]
        except Exception as e:
            logger.warning("RetinaFace inference error at scale %s: %s", max_dim, e)
            return []

        priors = self._generate_priors((infer_h, infer_w))

        boxes = self._decode_boxes(loc, priors)
        landmarks = self._decode_landmarks(landms, priors)

        # Scale decoded coordinates from normalized (0..1) to actual pixel coordinates on infer grid
        scale_box = np.array([infer_w, infer_h, infer_w, infer_h], dtype=np.float32)
        boxes = boxes * scale_box

        scale_landms = np.array(
            [infer_w, infer_h, infer_w, infer_h, infer_w, infer_h, infer_w, infer_h, infer_w, infer_h],
            dtype=np.float32,
        )
        landmarks = landmarks * scale_landms

        if conf.shape[1] == 2:
            # Apply softmax to raw logits to convert them to actual probabilities
            exp_conf = np.exp(conf - np.max(conf, axis=1, keepdims=True))
            probs = exp_conf / np.sum(exp_conf, axis=1, keepdims=True)
            scores = probs[:, 1]
        else:
            # Sigmoid fallback for single logit case
            scores = 1.0 / (1.0 + np.exp(-conf[:, 0]))

        # Select candidates with score > 0.5 to forward to strict NMS checks
        idx_keep = np.where(scores > 0.5)[0]

        boxes = boxes[idx_keep]
        scores = scores[idx_keep]
        landmarks = landmarks[idx_keep]

        if fixed_square_dim is not None and len(boxes) > 0:
            cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
            cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
            in_bounds = (cx >= 0.0) & (cx <= dw) & (cy >= 0.0) & (cy <= dh)
            boxes = boxes[in_bounds]
            scores = scores[in_bounds]
            landmarks = landmarks[in_bounds]
            if len(boxes) > 0:
                boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0.0, float(dw))
                boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0.0, float(dh))
                landmarks[:, 0::2] = np.clip(landmarks[:, 0::2], 0.0, float(dw))
                landmarks[:, 1::2] = np.clip(landmarks[:, 1::2], 0.0, float(dh))

        inv_box = np.array([scale_x, scale_y, scale_x, scale_y], dtype=np.float32)
        inv_lms = np.array(
            [scale_x, scale_y, scale_x, scale_y, scale_x, scale_y, scale_x, scale_y, scale_x, scale_y],
            dtype=np.float32,
        )

        result_faces = []
        for i in range(len(boxes)):
            box = boxes[i] / inv_box
            score = scores[i]
            lms = landmarks[i] / inv_lms

            x1, y1, x2, y2 = box

            # Pack into standard 15-element array compatible with OpenCV YN
            face_arr = np.zeros(15, dtype=np.float32)
            face_arr[0] = x1
            face_arr[1] = y1
            face_arr[2] = x2 - x1
            face_arr[3] = y2 - y1
            face_arr[4:14] = lms
            face_arr[14] = score

            result_faces.append(face_arr)

        return result_faces

    def _nms_faces(self, all_faces, iou_threshold=0.4, iom_threshold=0.7):
        """
        Apply Non-Maximum Suppression to merge overlapping face detections
        from multi-scale detection passes. Uses both IoU (Intersection over Union)
        and IoM (Intersection over Minimum) to effectively merge boxes of different scales
        (e.g., tight vs loose scaled bounding boxes on the same face).
        """
        if len(all_faces) == 0:
            return []
        
        # Extract bounding boxes and scores
        boxes = []
        scores = []
        for face in all_faces:
            x, y, w, h = face[0:4]
            boxes.append([float(x), float(y), float(x + w), float(y + h)])
            scores.append(float(face[14]))
        
        boxes = np.array(boxes)
        scores = np.array(scores)
        
        # Sort by score descending
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            if order.size == 1:
                break
            
            # Compute intersection coordinates
            xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
            
            inter_w = np.maximum(0, xx2 - xx1)
            inter_h = np.maximum(0, yy2 - yy1)
            intersection = inter_w * inter_h
            
            # Compute areas
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_rest = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
            
            # IoU (Intersection over Union)
            union = area_i + area_rest - intersection
            iou = intersection / (union + 1e-6)
            
            # IoM (Intersection over Minimum / Self)
            min_area = np.minimum(area_i, area_rest)
            iom = intersection / (min_area + 1e-6)
            
            # Merge if either IoU or IoM exceeds threshold
            remaining = np.where((iou <= iou_threshold) & (iom <= iom_threshold))[0]
            order = order[remaining + 1]
        
        return [all_faces[i] for i in keep]

    def align_crop_face(self, img, face):
        """
        Align and crop face to 112x112 using similarity transform from 5 landmarks.
        `face` is the standard 15-element array where face[4:14] are landmarks.
        """
        landmarks = face[4:14].reshape(5, 2).astype(np.float32)
        
        # Estimate similarity transform matrix M (rotation, translation, scaling)
        M, _ = cv2.estimateAffinePartial2D(landmarks, self.arcface_src_pts)
        if M is None:
            # Fallback to direct box cropping if estimation fails
            x, y, w, h = face[0:4].astype(int)
            x = max(0, x)
            y = max(0, y)
            w = max(10, w)
            h = max(10, h)
            cropped = img[y:y+h, x:x+w]
            if cropped.size > 0:
                return cv2.resize(cropped, (112, 112))
            else:
                return np.zeros((112, 112, 3), dtype=np.uint8)
                
        # Warp the image to the standard 112x112 template
        aligned_face = cv2.warpAffine(img, M, (112, 112))
        return aligned_face

    def _run_recognizer_batch(
        self,
        aligned_faces,
        batch_size: int = 32,
        session=None,
        input_name: str | None = None,
        output_name: str | None = None,
    ):
        """Extract L2-normalized embeddings for aligned faces with per-session batch caching."""
        if not aligned_faces:
            return []

        if self.recognition_model == "sface" and session is None:
            return [self.extract_embedding(face) for face in aligned_faces]

        sess = self.recognizer_session if session is None else session
        in_name = self.rec_input_name if input_name is None else input_name
        out_name = self.rec_output_name if output_name is None else output_name

        sess_id = id(sess)
        if self._rec_batch_support.get(sess_id) is False or (
            sess is self.recognizer_session
            and self._rec_batch_session_id == sess_id
            and self._rec_supports_batch is False
        ):
            effective_batch = 1
        else:
            effective_batch = max(1, int(batch_size))
            try:
                inputs = sess.get_inputs()
                if inputs and len(inputs[0].shape) > 0:
                    dim0 = inputs[0].shape[0]
                    if isinstance(dim0, int) and dim0 == 1:
                        effective_batch = 1
            except Exception:
                pass

        results = []
        for start in range(0, len(aligned_faces), effective_batch):
            chunk = aligned_faces[start : start + effective_batch]
            batch_arr = np.empty((len(chunk), 3, 112, 112), dtype=np.float32)
            for idx, face in enumerate(chunk):
                rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32)
                batch_arr[idx] = ((rgb_face - 127.5) / 127.5).transpose(2, 0, 1)

            try:
                outputs = sess.run(
                    [out_name],
                    {in_name: batch_arr},
                )[0]
                norms = np.linalg.norm(outputs, axis=1, keepdims=True)
                norms = np.where(norms > 0, norms, 1.0)
                normalized = outputs / norms
                results.extend(vec.tolist() for vec in normalized)
            except Exception as e:
                if len(chunk) == 1:
                    raise
                self._rec_batch_support[sess_id] = False
                if sess is self.recognizer_session:
                    self._rec_batch_session_id = sess_id
                    self._rec_supports_batch = False
                logger.warning(
                    "Batched recognition failed (%s); caching batch=1 for this session.", e
                )
                for i in range(len(chunk)):
                    single_out = sess.run(
                        [out_name],
                        {in_name: batch_arr[i : i + 1]},
                    )[0][0]
                    norm = np.linalg.norm(single_out)
                    if norm > 0:
                        single_out = single_out / norm
                    results.append(single_out.tolist())

        return results

    def extract_embeddings_batch(self, aligned_faces, batch_size: int = 32, flip_tta=None):
        """Extract L2-normalized embeddings, supporting Flip TTA and dual-model ensemble."""
        if not aligned_faces:
            return []

        use_tta = self.flip_tta if flip_tta is None else bool(flip_tta)
        flipped = [cv2.flip(face, 1) for face in aligned_faces] if use_tta else None

        def _extract_with_optional_tta(sess, in_name, out_name):
            if not use_tta:
                return self._run_recognizer_batch(
                    aligned_faces,
                    batch_size=batch_size,
                    session=sess,
                    input_name=in_name,
                    output_name=out_name,
                )
            combined = self._run_recognizer_batch(
                list(aligned_faces) + flipped,
                batch_size=batch_size,
                session=sess,
                input_name=in_name,
                output_name=out_name,
            )
            n = len(aligned_faces)
            fused = []
            for orig_vec, flip_vec in zip(combined[:n], combined[n:]):
                avg = np.asarray(orig_vec, dtype=np.float32) + np.asarray(
                    flip_vec, dtype=np.float32
                )
                norm = float(np.linalg.norm(avg))
                if norm > 0:
                    avg = avg / norm
                fused.append(avg.tolist())
            return fused

        primary_embs = _extract_with_optional_tta(
            self.recognizer_session, self.rec_input_name, self.rec_output_name
        )

        if (
            self.recognition_model == "ensemble_r100_r50"
            and self.secondary_recognizer_session is not None
        ):
            secondary_embs = _extract_with_optional_tta(
                self.secondary_recognizer_session,
                self.secondary_rec_input_name,
                self.secondary_rec_output_name,
            )
            w1 = float(np.sqrt(0.60))
            w2 = float(np.sqrt(0.40))
            ensemble_embs = []
            for vec_a, vec_b in zip(primary_embs, secondary_embs):
                merged = np.concatenate(
                    [
                        w1 * np.asarray(vec_a, dtype=np.float32),
                        w2 * np.asarray(vec_b, dtype=np.float32),
                    ]
                )
                norm = float(np.linalg.norm(merged))
                if norm > 0:
                    merged = merged / norm
                ensemble_embs.append(merged.tolist())
            return ensemble_embs

        return primary_embs

    def extract_embedding(self, aligned_face):
        """
        Extracts 512-d or 128-d feature representation from aligned face (112x112).
        Returns L2-normalized embedding vector.
        """
        if self.recognition_model == "sface":
            feature = self.recognizer.feature(aligned_face)
            feature_vector = feature[0]
            norm = np.linalg.norm(feature_vector)
            if norm > 0:
                feature_vector = feature_vector / norm
            return feature_vector.tolist()

        return self.extract_embeddings_batch([aligned_face], batch_size=1)[0]

    @staticmethod
    def decode_image(img_path):
        """Decode an image file (including fast embedded JPEG extraction for Sony .ARW)."""
        img_path = Path(img_path)
        try:
            if img_path.suffix.lower() == ".arw":
                import rawpy

                with rawpy.imread(str(img_path)) as raw:
                    try:
                        thumb = raw.extract_thumb()
                        if thumb.format == rawpy.ThumbFormat.JPEG:
                            decoded = cv2.imdecode(
                                np.frombuffer(thumb.data, dtype=np.uint8), cv2.IMREAD_COLOR
                            )
                            if decoded is not None and decoded.size > 0:
                                return decoded
                    except Exception:
                        pass
                    rgb = raw.postprocess(use_camera_wb=True, half_size=True)
                    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            img_data = np.fromfile(str(img_path), np.uint8)
            return cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.warning("Error reading image %s: %s", img_path, e)
            return None

    @staticmethod
    def prepare_image_for_scan(
        img_path,
        detection_model: str = "scrfd",
        det_size: int = 1280,
        max_dim: int = 1920,
        use_fixed_square: bool = False,
    ):
        """Decode, downscale, and enhance image on CPU workers ahead of GPU inference."""
        img = FaceProcessor.decode_image(img_path)
        if img is None:
            return None, None, int(det_size)
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return None, None, int(det_size)

        if detection_model == "scrfd" or use_fixed_square:
            effective_max_dim = int(det_size)
        elif int(det_size) != 1280:
            effective_max_dim = int(det_size)
        else:
            effective_max_dim = int(max_dim)

        if max(h, w) > effective_max_dim:
            primary_scale = effective_max_dim / max(h, w)
            img_primary = cv2.resize(
                img, (max(1, int(w * primary_scale)), max(1, int(h * primary_scale)))
            )
        else:
            img_primary = img

        img_primary_enhanced = FaceProcessor._apply_clahe(img_primary)
        return img, img_primary_enhanced, effective_max_dim

    @staticmethod
    def _save_face_crop(aligned_face, crop_path: Path) -> bool:
        ok, crop_buf = cv2.imencode(".jpg", aligned_face)
        if not ok:
            return False
        crop_buf.tofile(str(crop_path))
        return True

    def _models_loaded(self) -> bool:
        det_ok = self.detector_session is not None or self.detector is not None
        rec_ok = self.recognizer_session is not None or self.recognizer is not None
        if self.recognition_model == "ensemble_r100_r50":
            rec_ok = rec_ok and self.secondary_recognizer_session is not None
        return det_ok and rec_ok

    def scan_image(self, img_path, cache_dir, max_dim=1920):
        """
        Scans a single image, detects faces, aligns & crops them, and extracts embeddings.
        """
        if not self._models_loaded():
            self.load_models()

        img_path = Path(img_path)
        img = self.decode_image(img_path)
        if img is None:
            logger.warning("Skipping %s: Could not decode image.", img_path)
            return []
        return self.scan_decoded_image(img_path, img, cache_dir, max_dim=max_dim)

    @staticmethod
    def compute_face_quality(
        face_orig,
        aligned_face,
        sharpness_val: float | None = None,
    ) -> dict:
        """
        Compute per-face sharpness, frontal pose symmetry score, and combined quality
        weight in [0.20, 1.0] from bounding box, 5 landmarks, and aligned crop.
        """
        if sharpness_val is None:
            gray_face = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2GRAY)
            sharpness_val = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())

        w = max(0.0, float(face_orig[2]))
        h = max(0.0, float(face_orig[3]))
        face_px = min(w, h)
        det_score = float(np.clip(face_orig[14], 0.0, 1.0))

        lx, ly, rx, ry, nx, ny = [float(face_orig[i]) for i in range(4, 10)]
        eye_dy = abs(ry - ly)
        eye_dist = float(np.hypot(rx - lx, ry - ly))
        if eye_dist < 1e-3:
            pose_score = 0.5
        else:
            min_ex, max_ex = (lx, rx) if lx <= rx else (rx, lx)
            if nx < min_ex or nx > max_ex:
                outside = min(abs(nx - min_ex), abs(nx - max_ex))
                yaw_score = max(0.0, 0.25 - outside / max(eye_dist, 1e-5))
            else:
                dl = abs(nx - lx)
                dr = abs(rx - nx)
                yaw_score = min(dl, dr) / max(dl, dr, 1e-5)
            roll_score = max(0.0, 1.0 - (eye_dy / max(eye_dist, 1e-5)) * 1.5)
            pose_score = float(np.clip(0.75 * yaw_score + 0.25 * roll_score, 0.0, 1.0))

        sharp_norm = float(np.clip(float(sharpness_val) / 400.0, 0.0, 1.0))
        size_norm = float(np.clip(face_px / 120.0, 0.0, 1.0))
        quality = float(
            np.clip(
                0.20 + 0.80 * (0.35 * pose_score + 0.30 * sharp_norm + 0.20 * size_norm + 0.15 * det_score),
                0.20,
                1.0,
            )
        )
        return {
            "sharpness": round(float(sharpness_val), 2),
            "pose_score": round(pose_score, 4),
            "quality": round(quality, 4),
        }

    def scan_decoded_image(
        self,
        img_path,
        img,
        cache_dir,
        max_dim=1920,
        precomputed_enhanced=None,
        effective_max_dim_override=None,
        crop_writer=None,
    ):
        """Run detection, quality filtering, batched embedding extraction, and crop caching."""
        if not self._models_loaded():
            self.load_models()

        img_path = Path(img_path)
        if img is None:
            return []

        h, w, _ = img.shape
        if h == 0 or w == 0:
            return []

        use_fixed_square = bool(
            self.is_gpu_active and self.detection_model in ("scrfd", "retinaface")
        )
        if effective_max_dim_override is not None:
            effective_max_dim = int(effective_max_dim_override)
        elif self.detection_model == "scrfd" or use_fixed_square:
            effective_max_dim = int(self.det_size)
        elif int(self.det_size) != 1280:
            effective_max_dim = int(self.det_size)
        else:
            effective_max_dim = int(max_dim)

        if precomputed_enhanced is not None:
            img_primary_enhanced = precomputed_enhanced
        else:
            # Downscale first before applying CLAHE to avoid full-res LAB/CLAHE overhead on large/RAW photos
            if max(h, w) > effective_max_dim:
                primary_scale = effective_max_dim / max(h, w)
                img_primary = cv2.resize(
                    img, (max(1, int(w * primary_scale)), max(1, int(h * primary_scale)))
                )
            else:
                img_primary = img

            img_primary_enhanced = self._apply_clahe(img_primary)

        fixed_sq = effective_max_dim if use_fixed_square else None

        # SCRFD 10G uses a 3-level FPN (strides 8/16/32) so a single pass suffices;
        # on GPU RetinaFace, use a single fixed-square pass to avoid DirectML dynamic-shape thrashing.
        all_faces = list(
            self._detect_faces_at_scale(
                img_primary_enhanced,
                effective_max_dim,
                pre_scaled=True,
                orig_shape=(h, w),
                fixed_square_dim=fixed_sq,
            )
        )

        # Retain multi-scale pass for CPU RetinaFace and YuNet
        if self.detection_model != "scrfd" and not use_fixed_square:
            secondary_dim = int(effective_max_dim * 0.6)
            if max(h, w) > effective_max_dim and secondary_dim > 0:
                sec_h, sec_w = img_primary_enhanced.shape[:2]
                sec_scale = secondary_dim / max(sec_h, sec_w)
                img_secondary = cv2.resize(
                    img_primary_enhanced,
                    (max(1, int(sec_w * sec_scale)), max(1, int(sec_h * sec_scale))),
                )
                faces_secondary = self._detect_faces_at_scale(
                    img_secondary, secondary_dim, pre_scaled=True, orig_shape=(h, w)
                )
                all_faces.extend(faces_secondary)

        # Apply NMS to remove duplicate detections
        if len(all_faces) > 0:
            merged_faces = self._nms_faces(all_faces, iou_threshold=0.4, iom_threshold=0.7)
        else:
            merged_faces = []

        valid_candidates = []
        for idx, face_orig in enumerate(merged_faces):
            x, y, width, height = face_orig[0:4].astype(int)
            score = float(face_orig[14])

            if score < self.min_det_score:
                continue

            try:
                aligned_face = self.align_crop_face(img, face_orig)

                # 1. Filter out cut off/partially obscured faces on the edge of the frame
                black_pixels = np.all(aligned_face == 0, axis=-1)
                if np.sum(black_pixels) / (112 * 112) > self.MAX_BLACK_RATIO:
                    continue

                # 2. Always compute Laplacian sharpness for quality telemetry and optional filtering
                gray_face = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2GRAY)
                sharpness_val = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())
                if self.min_sharpness > 0 and sharpness_val < self.min_sharpness:
                    continue

                # 2b. Filter out pixelated/mosaic blurred faces
                diff_h = np.all(aligned_face[:, 1:] == aligned_face[:, :-1], axis=-1)
                diff_v = np.all(aligned_face[1:, :] == aligned_face[:-1, :], axis=-1)
                if (np.sum(diff_h) + np.sum(diff_v)) / (112 * 111 * 2) > 0.12:
                    continue

                q = self.compute_face_quality(face_orig, aligned_face, sharpness_val=sharpness_val)
                valid_candidates.append((int(x), int(y), int(width), int(height), score, aligned_face, q))
            except Exception as e:
                logger.warning("Face alignment/filter error on face %s of %s: %s", idx, img_path.name, e)

        if not valid_candidates:
            return []

        try:
            embeddings = self.extract_embeddings_batch([c[5] for c in valid_candidates])
        except Exception as e:
            logger.warning("Recognition batch error on %s: %s", img_path.name, e)
            return []

        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for (x, y, width, height, score, aligned_face, q), feature_list in zip(valid_candidates, embeddings):
            face_id = str(uuid.uuid4())
            crop_filename = f"{face_id}.jpg"
            crop_path = cache_dir / crop_filename

            if crop_writer is not None:
                crop_writer.submit(self._save_face_crop, aligned_face.copy(), crop_path)
            else:
                if not self._save_face_crop(aligned_face, crop_path):
                    logger.warning("Failed to encode face crop for %s", img_path.name)
                    continue

            results.append({
                "id": face_id,
                "original_image": str(img_path),
                "original_image_name": img_path.name,
                "crop_image": f"/static/cache/{crop_filename}",
                "crop_path": str(crop_path),
                "bbox": [x, y, width, height],
                "score": score,
                "sharpness": q["sharpness"],
                "pose_score": q["pose_score"],
                "quality": q["quality"],
                "embedding": feature_list,
            })

        return results
