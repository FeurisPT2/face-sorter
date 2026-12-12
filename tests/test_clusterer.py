import numpy as np

from core.clusterer import DEFAULT_EPS, MAX_EPS, MIN_EPS, FaceClusterer
from tests.conftest import make_perturbed_vec, make_unit_vec


def test_knee_eps_picks_interior_elbow_on_convex_curve():
    # Convex k-NN curve: tight intra-cluster distances [0.05..0.12] then sharp jump to [0.55..0.85]
    k_dists = np.array(
        [0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.55, 0.65, 0.75, 0.85]
    )
    knee = FaceClusterer._knee_eps_from_kdist(k_dists)
    # Must pick the elbow near 0.12 rather than collapsing to endpoint 0.05 or 0.85
    assert 0.08 <= knee <= 0.20


def test_fragmentation_penalty_activates_above_budget():
    rng = np.random.default_rng(42)
    # 9 samples -> expected_max_groups = max(2, 9 // 3) = 3
    # Create 4 distinct clusters (indices 0,1 | 2,3 | 4,5 | 6,7,8) -> fragment_ratio = 4/3 > 1.0
    X = rng.normal(size=(9, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    labels_fragmented = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3])
    labels_compact = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])

    # Make clusters cohesive within each group so base score is clean
    for lbl in range(4):
        idx = np.where(labels_fragmented == lbl)[0]
        X[idx] = X[idx[0]]
    score_frag, _ = FaceClusterer._score_clustering(X, labels_fragmented, min_samples=2)

    X2 = X.copy()
    for lbl in range(3):
        idx = np.where(labels_compact == lbl)[0]
        X2[idx] = X2[idx[0]]
    score_compact, _ = FaceClusterer._score_clustering(X2, labels_compact, min_samples=2)

    assert score_frag < score_compact


def test_cluster_faces_separates_people_and_flags_outlier():
    person_a = make_unit_vec(1)
    person_b = make_unit_vec(2)

    faces = [
        {"id": "a1", "embedding": make_perturbed_vec(person_a, 0.01, 10)},
        {"id": "a2", "embedding": make_perturbed_vec(person_a, 0.01, 11)},
        {"id": "a3", "embedding": make_perturbed_vec(person_a, 0.01, 12)},
        {"id": "b1", "embedding": make_perturbed_vec(person_b, 0.01, 20)},
        {"id": "b2", "embedding": make_perturbed_vec(person_b, 0.01, 21)},
        {"id": "noise", "embedding": make_unit_vec(999)},
    ]

    updated, groups = FaceClusterer.cluster_faces(faces, eps=0.35, min_samples=2)
    assert len(updated) == 6
    assert all("embedding" not in f for f in updated)
    # 2 multi-face clusters + 1 noise singleton
    assert len(groups) == 3

    by_id = {f["id"]: f for f in updated}
    assert by_id["a1"]["cluster_id"] == by_id["a2"]["cluster_id"] == by_id["a3"]["cluster_id"]
    assert by_id["b1"]["cluster_id"] == by_id["b2"]["cluster_id"]
    assert by_id["a1"]["cluster_id"] != by_id["b1"]["cluster_id"]
    assert by_id["noise"]["cluster_id"].startswith("person_unidentified_")


def test_cluster_faces_marks_suspicious_member_with_precomputed_threshold():
    # Build a tight cluster of 4 identical embeddings + 1 borderline member included at loose eps
    base = np.zeros(64, dtype=np.float64)
    base[0] = 1.0
    # Construct vector with cosine similarity ~0.60 to base (cosine distance ~0.40)
    borderline = np.zeros(64, dtype=np.float64)
    borderline[0] = 0.60
    borderline[1] = 0.80

    faces = [
        {"id": f"f{i}", "embedding": base.tolist()} for i in range(4)
    ] + [{"id": "outlier", "embedding": borderline.tolist()}]

    updated, _ = FaceClusterer.cluster_faces(faces, eps=0.45, min_samples=2)
    by_id = {f["id"]: f for f in updated}
    assert by_id["f0"]["cluster_id"] == by_id["outlier"]["cluster_id"]
    assert by_id["outlier"]["is_suspicious"] is True
    assert by_id["f0"]["is_suspicious"] is False


def test_auto_tune_epsilon_within_bounds():
    person_a = make_unit_vec(3)
    person_b = make_unit_vec(4)
    faces = [
        {"id": "a1", "embedding": make_perturbed_vec(person_a, 0.01, 31)},
        {"id": "a2", "embedding": make_perturbed_vec(person_a, 0.01, 32)},
        {"id": "b1", "embedding": make_perturbed_vec(person_b, 0.01, 41)},
        {"id": "b2", "embedding": make_perturbed_vec(person_b, 0.01, 42)},
    ]
    eps = FaceClusterer.auto_tune_epsilon(faces, verbose=False)
    assert MIN_EPS <= eps <= MAX_EPS
    assert FaceClusterer.auto_tune_epsilon([], verbose=False) == DEFAULT_EPS


def test_agglomerative_prevents_chaining_vs_dbscan():
    # Two distinct clusters at cosine distance ~0.60 with a synthetic bridge vector
    # equidistant (~0.32 cosine distance) to both clusters.
    # DBSCAN with eps=0.35 chains A -> bridge -> B into 1 cluster;
    # Agglomerative average linkage keeps A and B separated!
    dim = 16
    u = np.zeros(dim, dtype=np.float64)
    u[0] = 1.0
    v = np.zeros(dim, dtype=np.float64)
    v[0] = 0.40
    v[1] = np.sqrt(1.0 - 0.40 ** 2)

    bridge = (u + v) / np.linalg.norm(u + v)  # cos sim to both u and v is ~0.837 -> dist ~0.163

    faces = [
        {"id": "a1", "embedding": u.tolist()},
        {"id": "a2", "embedding": u.tolist()},
        {"id": "a3", "embedding": u.tolist()},
        {"id": "bridge", "embedding": bridge.tolist()},
        {"id": "b1", "embedding": v.tolist()},
        {"id": "b2", "embedding": v.tolist()},
        {"id": "b3", "embedding": v.tolist()},
    ]

    db_upd, _ = FaceClusterer.cluster_faces(faces, eps=0.30, min_samples=2, method="dbscan")
    db_map = {f["id"]: f["cluster_id"] for f in db_upd}
    assert db_map["a1"] == db_map["b1"]  # DBSCAN chained via bridge

    agg_upd, _ = FaceClusterer.cluster_faces(faces, eps=0.30, min_samples=2, method="agglomerative")
    agg_map = {f["id"]: f["cluster_id"] for f in agg_upd}
    assert agg_map["a1"] != agg_map["b1"]  # Agglomerative average keeps them apart


def test_chinese_whispers_and_model_profiles():
    person_a = make_unit_vec(101, dim=128)
    person_b = make_unit_vec(202, dim=128)
    faces = [
        {"id": "a1", "embedding": make_perturbed_vec(person_a, 0.01, 1)},
        {"id": "a2", "embedding": make_perturbed_vec(person_a, 0.01, 2)},
        {"id": "b1", "embedding": make_perturbed_vec(person_b, 0.01, 3)},
        {"id": "b2", "embedding": make_perturbed_vec(person_b, 0.01, 4)},
    ]

    cw_upd, _ = FaceClusterer.cluster_faces(
        faces, eps=0.45, min_samples=2, method="chinese_whispers", recognition_model="sface"
    )
    cw_map = {f["id"]: f["cluster_id"] for f in cw_upd}
    assert cw_map["a1"] == cw_map["a2"]
    assert cw_map["b1"] == cw_map["b2"]
    assert cw_map["a1"] != cw_map["b1"]

    sface_prof = FaceClusterer.get_model_profile("sface")
    r50_prof = FaceClusterer.get_model_profile("arcface_r50")
    assert sface_prof["default_eps"] > r50_prof["default_eps"]
    assert sface_prof["suspicious_floor"] < r50_prof["suspicious_floor"]


def test_sparse_chinese_whispers_and_large_n_guards(monkeypatch):
    # Exercise the sparse chunked graph path directly on 30 faces across 3 people
    pa = make_unit_vec(11, dim=64)
    pb = make_unit_vec(22, dim=64)
    pc = make_unit_vec(33, dim=64)
    embs = (
        [make_perturbed_vec(pa, 0.01, i) for i in range(10)]
        + [make_perturbed_vec(pb, 0.01, 100 + i) for i in range(10)]
        + [make_perturbed_vec(pc, 0.01, 200 + i) for i in range(10)]
    )
    X = np.array(embs, dtype=np.float32)

    labels_dense = FaceClusterer._fit_chinese_whispers(X, eps=0.40, min_samples=2, sparse_threshold=100)
    labels_sparse = FaceClusterer._fit_chinese_whispers(X, eps=0.40, min_samples=2, sparse_threshold=10)
    assert np.array_equal(labels_dense, labels_sparse)
    assert len(set(labels_sparse)) == 3

    # Verify agglomerative automatically switches to sparse Chinese Whispers above limit
    monkeypatch.setattr("core.clusterer.LARGE_N_AGGLOMERATIVE_LIMIT", 20)
    labels_agg_fallback = FaceClusterer._fit_clusters(X, eps=0.40, min_samples=2, method="agglomerative")
    assert np.array_equal(labels_agg_fallback, labels_dense)

    # Verify auto_tune_epsilon works cleanly when subsampling limit is active
    monkeypatch.setattr("core.clusterer.AUTO_TUNE_MAX_SAMPLE", 18)
    faces = [{"id": f"f{i}", "embedding": v} for i, v in enumerate(embs)]
    eps = FaceClusterer.auto_tune_epsilon(faces, verbose=False)
    assert MIN_EPS <= eps <= MAX_EPS
