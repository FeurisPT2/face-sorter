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


def test_extract_embeddings_batch_caches_batch_one_fallback(tmp_path):
    proc = FaceProcessor(models_dir=tmp_path, recognition_model="arcface_r50")

    class FakeInput:
        shape = ["None", 3, 112, 112]

    class FailOnceBatchSession:
        def __init__(self):
            self.attempted_batches = []

        def get_inputs(self):
            return [FakeInput()]

        def run(self, output_names, feed):
            arr = next(iter(feed.values()))
            self.attempted_batches.append(arr.shape[0])
            if arr.shape[0] > 1:
                raise RuntimeError("DirectML BN batch>1 unsupported")
            return [np.ones((1, 8), dtype=np.float32)]

    sess = FailOnceBatchSession()
    proc.recognizer_session = sess
    proc.rec_input_name = "input.1"
    proc.rec_output_name = "683"

    faces = [np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(3)]
    proc.extract_embeddings_batch(faces, batch_size=3)
    assert proc._rec_supports_batch is False
    # First call tried batch=3 once, then fell back to 3x batch=1
    assert sess.attempted_batches == [3, 1, 1, 1]

    sess.attempted_batches.clear()
    proc.extract_embeddings_batch(faces[:2], batch_size=8)
    # Second call must skip batch>1 completely and go straight to batch=1
    assert sess.attempted_batches == [1, 1]


def test_extract_embeddings_batch_flip_tta_averages_and_normalizes(tmp_path):
    proc = FaceProcessor(models_dir=tmp_path, recognition_model="arcface_r50", flip_tta=True)

    class FakeInput:
        shape = ["None", 3, 112, 112]

    class AsymmetricFeatureSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, output_names, feed):
            arr = next(iter(feed.values()))
            out = np.zeros((arr.shape[0], 4), dtype=np.float32)
            # Left half brightness in channel 0 distinguishes original vs flipped
            for i in range(arr.shape[0]):
                left_mean = float(np.mean(arr[i, 0, :, :56]))
                if left_mean > 0:
                    out[i] = [1.0, 0.0, 0.0, 0.0]
                else:
                    out[i] = [0.0, 1.0, 0.0, 0.0]
            return [out]

    proc.recognizer_session = AsymmetricFeatureSession()
    proc.rec_input_name = "input.1"
    proc.rec_output_name = "683"

    face = np.zeros((112, 112, 3), dtype=np.uint8)
    face[:, :56, :] = 255  # left half bright -> positive after (x - 127.5) / 127.5

    embs = proc.extract_embeddings_batch([face], batch_size=4)
    assert len(embs) == 1
    expected = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    expected /= np.linalg.norm(expected)
    assert np.allclose(embs[0], expected, atol=1e-5)


def test_scrfd_fixed_square_padding_preserves_coordinates(tmp_path):
    proc = FaceProcessor(models_dir=tmp_path, detection_model="scrfd")
    observed_shapes = []

    class MockSquareSession:
        def run(self, out_names, feed):
            arr = next(iter(feed.values()))
            observed_shapes.append(arr.shape)
            # 128x128 -> strides 8 (2*16*16=512), 16 (2*8*8=128), 32 (2*4*4=32)
            s8 = np.zeros((1, 512, 1), dtype=np.float32)
            s16 = np.zeros((1, 128, 1), dtype=np.float32)
            s32 = np.zeros((1, 32, 1), dtype=np.float32)
            # Stride 16 on 128x128 grid (8 cols x 8 rows, 2 anchors):
            # idx 18 -> cell (row=1, col=1) -> center (16, 16)
            s16[0, 18, 0] = 0.9

            b8 = np.zeros((1, 512, 4), dtype=np.float32)
            b16 = np.zeros((1, 128, 4), dtype=np.float32)
            b32 = np.zeros((1, 32, 4), dtype=np.float32)
            b16[0, 18] = [0.5, 0.5, 1.0, 1.0]  # [8, 8, 32, 32] in resized space

            k8 = np.zeros((1, 512, 10), dtype=np.float32)
            k16 = np.zeros((1, 128, 10), dtype=np.float32)
            k32 = np.zeros((1, 32, 10), dtype=np.float32)
            return [s8, s16, s32, b8, b16, b32, k8, k16, k32]

    proc.detector_session = MockSquareSession()
    proc.det_input_name = "input.1"
    proc.det_output_names = [f"o{i}" for i in range(9)]

    non_square_img = np.zeros((48, 64, 3), dtype=np.uint8)
    faces = proc._detect_faces_scrfd(
        non_square_img, scale_x=0.5, scale_y=0.5, score_thresh=0.50, fixed_square_dim=128
    )
    assert observed_shapes == [(1, 3, 128, 128)]
    assert len(faces) == 1
    assert np.allclose(faces[0][0:4], [16.0, 16.0, 48.0, 48.0])


def test_prepare_image_for_scan_produces_enhanced_image(tmp_path):
    import cv2

    img_path = tmp_path / "sample.jpg"
    sample = np.full((1000, 2000, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(img_path), sample)

    img, enhanced, eff_dim = FaceProcessor.prepare_image_for_scan(
        img_path, detection_model="scrfd", det_size=640, use_fixed_square=True
    )
    assert img is not None and img.shape == (1000, 2000, 3)
    assert enhanced is not None and max(enhanced.shape[:2]) == 640
    assert eff_dim == 640


def test_ensemble_r100_r50_concatenates_weighted_normalized_embeddings(tmp_path):
    proc = FaceProcessor(
        models_dir=tmp_path, recognition_model="ensemble_r100_r50", flip_tta=False
    )

    class FakeInput:
        shape = ["None", 3, 112, 112]

    class ConstSession:
        def __init__(self, vec):
            self.vec = np.asarray(vec, dtype=np.float32)

        def get_inputs(self):
            return [FakeInput()]

        def run(self, out_names, feed):
            arr = next(iter(feed.values()))
            return [np.tile(self.vec, (arr.shape[0], 1))]

    # Primary (512-D) -> unit e0; Secondary (512-D) -> unit e1
    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 3.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[1] = 4.0

    proc.recognizer_session = ConstSession(v1)
    proc.rec_input_name = "in1"
    proc.rec_output_name = "out1"
    proc.secondary_recognizer_session = ConstSession(v2)
    proc.secondary_rec_input_name = "in2"
    proc.secondary_rec_output_name = "out2"

    faces = [np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(2)]
    embs = proc.extract_embeddings_batch(faces, batch_size=2, flip_tta=True)
    assert len(embs) == 2
    for vec in embs:
        arr = np.asarray(vec, dtype=np.float32)
        assert arr.shape == (1024,)
        assert np.isclose(np.linalg.norm(arr), 1.0, atol=1e-5)
        assert np.isclose(arr[0], np.sqrt(0.60), atol=1e-4)
        assert np.isclose(arr[513], np.sqrt(0.40), atol=1e-4)


def test_compute_face_quality_scores_frontal_sharp_above_profile_blurry():
    # Sharp high-frequency checkerboard crop vs uniform low-contrast crop
    y_idx, x_idx = np.indices((112, 112))
    checker = (((x_idx // 4) + (y_idx // 4)) % 2 * 200 + 20).astype(np.uint8)
    sharp_crop = np.stack([checker, checker, checker], axis=-1)
    blurry_crop = np.full((112, 112, 3), 128, dtype=np.uint8)

    # Frontal 140x140 face with symmetric eye-to-nose landmarks and horizontal eyes
    frontal = np.zeros(15, dtype=np.float32)
    frontal[0:4] = [100, 100, 140, 140]
    frontal[4:10] = [140, 150, 200, 150, 170, 175]
    frontal[14] = 0.98

    # Small extreme profile 40x40 face with nose outside left-eye..right-eye span
    profile = np.zeros(15, dtype=np.float32)
    profile[0:4] = [10, 10, 40, 40]
    profile[4:10] = [20, 22, 36, 28, 42, 30]
    profile[14] = 0.60

    q_good = FaceProcessor.compute_face_quality(frontal, sharp_crop)
    q_bad = FaceProcessor.compute_face_quality(profile, blurry_crop)

    assert q_good["pose_score"] > q_bad["pose_score"]
    assert q_good["sharpness"] > q_bad["sharpness"]
    assert 0.2 <= q_bad["quality"] < q_good["quality"] <= 1.0
