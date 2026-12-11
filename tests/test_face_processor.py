import numpy as np

from core.face_processor import FaceProcessor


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
