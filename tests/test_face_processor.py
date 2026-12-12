import numpy as np

from core.face_processor import FaceProcessor, get_ort_provider_info


def test_arcface_template_centered_for_112x112():
    # InsightFace 112x112 template must be centered around x=56 (not 48 from 96x112)
    x_mean = float(np.mean(FaceProcessor.arcface_src_pts[:, 0]))
    assert 55.0 <= x_mean <= 57.0
    assert np.isclose(FaceProcessor.arcface_src_pts[2, 0], 56.0252)


def test_generate_priors_is_cached(tmp_path):
    proc = FaceProcessor(models_dir=tmp_path)
    p1 = proc._generate_priors((480, 640))
    p2 = proc._generate_priors((480, 640))
    assert p1 is p2
    assert p1.ndim == 2 and p1.shape[1] == 4


def test_nms_merges_overlapping_detections(tmp_path):
    proc = FaceProcessor(models_dir=tmp_path)
    # 15-element arrays: [x, y, w, h, 10 landmarks, score]
    f_high = np.zeros(15, dtype=np.float32)
    f_high[0:4] = [100, 100, 80, 80]
    f_high[14] = 0.95

    f_dup = np.zeros(15, dtype=np.float32)
    f_dup[0:4] = [105, 102, 78, 82]
    f_dup[14] = 0.80

    f_other = np.zeros(15, dtype=np.float32)
    f_other[0:4] = [300, 300, 80, 80]
    f_other[14] = 0.90

    kept = proc._nms_faces([f_dup, f_high, f_other])
    assert len(kept) == 2
    assert np.isclose(kept[0][14], 0.95)
    assert np.isclose(kept[1][14], 0.90)


def test_scrfd_and_glintr100_defaults_and_sharpness_config(tmp_path):
    proc = FaceProcessor(models_dir=tmp_path)
    assert proc.detection_model == "scrfd"
    assert proc.detector_path.name == "det_10g.onnx"
    assert proc.min_sharpness == 120.0

    proc_r100 = FaceProcessor(
        models_dir=tmp_path,
        detection_model="scrfd",
        recognition_model="glintr100",
        min_sharpness=80.0,
    )
    assert proc_r100.recognizer_path.name == "glintr100.onnx"
    assert proc_r100.min_sharpness == 80.0


def test_scrfd_anchor_and_decode_mocked_session(tmp_path):
    proc = FaceProcessor(models_dir=tmp_path, detection_model="scrfd")
    centers = proc._scrfd_anchor_centers(64, 64, stride=8, num_anchors=2)
    # 8x8 grid * 2 anchors = 128 centers
    assert centers.shape == (128, 2)

    bboxes = proc._distance2bbox(
        np.array([[20.0, 30.0]], dtype=np.float32),
        np.array([[5.0, 10.0, 15.0, 20.0]], dtype=np.float32),
        max_shape=(64, 64),
    )
    assert np.allclose(bboxes, [[15.0, 20.0, 35.0, 50.0]])

    kps = proc._distance2kps(
        np.array([[20.0, 30.0]], dtype=np.float32),
        np.array([[1, -1, 2, -2, 0, 0, -1, 2, 1, 2]], dtype=np.float32),
        max_shape=(64, 64),
    )
    assert np.allclose(kps, [[21, 29, 22, 28, 20, 30, 19, 32, 21, 32]])

    # Mock 9-output SCRFD session on a 64x64 image (strides 8, 16, 32 -> 128, 32, 8 anchors)
    class MockSession:
        def run(self, out_names, feed):
            s8 = np.zeros((1, 128, 1), dtype=np.float32)
            s16 = np.zeros((1, 32, 1), dtype=np.float32)
            s32 = np.zeros((1, 8, 1), dtype=np.float32)
            s16[0, 10, 0] = 0.85  # center at stride 16: idx 10 -> cell 5 -> (x=16, y=16)

            b8 = np.zeros((1, 128, 4), dtype=np.float32)
            b16 = np.zeros((1, 32, 4), dtype=np.float32)
            b32 = np.zeros((1, 8, 4), dtype=np.float32)
            b16[0, 10] = [0.5, 0.5, 1.0, 1.0]  # *16 -> [8, 8, 16, 16] around (16, 16) -> [8, 8, 32, 32]

            k8 = np.zeros((1, 128, 10), dtype=np.float32)
            k16 = np.zeros((1, 32, 10), dtype=np.float32)
            k32 = np.zeros((1, 8, 10), dtype=np.float32)
            return [s8, s16, s32, b8, b16, b32, k8, k16, k32]

    proc.detector_session = MockSession()
    proc.det_input_name = "input.1"
    proc.det_output_names = [f"o{i}" for i in range(9)]

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    faces = proc._detect_faces_scrfd(img, scale_x=0.5, scale_y=0.5, score_thresh=0.50)
    assert len(faces) == 1
    assert np.isclose(faces[0][14], 0.85)
    # Scaled by 1/0.5 = 2x
    assert np.allclose(faces[0][0:4], [16.0, 16.0, 48.0, 48.0])


def test_ort_provider_selection_priority_and_override(monkeypatch):
    monkeypatch.delenv("FACE_SORTER_DEVICE", raising=False)

    dml = get_ort_provider_info(["DmlExecutionProvider", "CPUExecutionProvider"])
    assert dml["primary"] == "DmlExecutionProvider"
    assert dml["device_label"] == "DirectML GPU"
    assert dml["is_gpu"] is True
    assert dml["providers"] == ["DmlExecutionProvider", "CPUExecutionProvider"]

    cuda = get_ort_provider_info(["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"])
    assert cuda["primary"] == "CUDAExecutionProvider"
    assert cuda["is_gpu"] is True

    rocm = get_ort_provider_info(["ROCMExecutionProvider", "CPUExecutionProvider"])
    assert rocm["primary"] == "ROCMExecutionProvider"
    assert rocm["is_gpu"] is True

    cpu_only = get_ort_provider_info(["CPUExecutionProvider"])
    assert cpu_only["primary"] == "CPUExecutionProvider"
    assert cpu_only["is_gpu"] is False

    monkeypatch.setenv("FACE_SORTER_DEVICE", "cpu")
    forced = get_ort_provider_info(["DmlExecutionProvider", "CPUExecutionProvider"])
    assert forced["primary"] == "CPUExecutionProvider"
    assert forced["is_gpu"] is False


def test_extract_embeddings_batch_chunking_and_fallback(tmp_path):
    proc = FaceProcessor(models_dir=tmp_path, recognition_model="arcface_r50")

    class FakeInput:
        shape = ["None", 3, 112, 112]

    class FakeBatchSession:
        def __init__(self):
            self.batch_sizes = []

        def get_inputs(self):
            return [FakeInput()]

        def run(self, output_names, feed):
            arr = next(iter(feed.values()))
            self.batch_sizes.append(arr.shape[0])
            # Return non-normalized vectors to verify L2 normalization
            out = np.ones((arr.shape[0], 8), dtype=np.float32) * 3.0
            out[:, 0] = np.arange(1, arr.shape[0] + 1, dtype=np.float32)
            return [out]

    sess = FakeBatchSession()
    proc.recognizer_session = sess
    proc.rec_input_name = "input.1"
    proc.rec_output_name = "683"

    faces = [np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(5)]
    embs = proc.extract_embeddings_batch(faces, batch_size=2)
    assert len(embs) == 5
    assert sess.batch_sizes == [2, 2, 1]
    for vec in embs:
        assert len(vec) == 8
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    # Static batch=1 model or runtime error with batch > 1 falls back cleanly to batch=1
    class StaticBatchFailingSession(FakeBatchSession):
        def run(self, output_names, feed):
            arr = next(iter(feed.values()))
            if arr.shape[0] > 1:
                raise RuntimeError("Static batch 1 only")
            return super().run(output_names, feed)

    proc.recognizer_session = StaticBatchFailingSession()
    embs_fb = proc.extract_embeddings_batch(faces[:3], batch_size=3)
    assert len(embs_fb) == 3
    assert all(np.isclose(np.linalg.norm(v), 1.0, atol=1e-5) for v in embs_fb)
