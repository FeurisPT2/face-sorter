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


def test_centroid_merge_and_target_people_reduces_50_class_fragmentation():
    rng = np.random.default_rng(2026)
    dim = 128
    faces = []
    fid = 0
    for p in range(50):
        base = np.array(make_unit_vec(1000 + p, dim=dim), dtype=np.float64)
        ortho = rng.normal(size=dim)
        ortho -= np.dot(ortho, base) * base
        ortho /= np.linalg.norm(ortho)

        # Sub-cluster A: frontal shots (~0.97 sim to base, ||mean|| < 1)
        for j in range(3):
            v = make_perturbed_vec(base.tolist(), 0.04, seed=p * 100 + j)
            faces.append({"id": f"f_{fid}", "embedding": v})
            fid += 1

        # Sub-cluster B: angled shots (~0.78 sim to base, splits under raw avg linkage at eps=0.35)
        angled_center = (0.78 * base + np.sqrt(1.0 - 0.78**2) * ortho)
        angled_center /= np.linalg.norm(angled_center)
        for j in range(3):
            v = make_perturbed_vec(angled_center.tolist(), 0.04, seed=p * 100 + 50 + j)
            faces.append({"id": f"f_{fid}", "embedding": v})
            fid += 1

    # Add 15 unrelated noise singletons
    for n in range(15):
        faces.append({"id": f"noise_{n}", "embedding": make_unit_vec(9000 + n, dim=dim)})

    # Without consolidation (raw _fit_clusters at strict eps=0.35) would fragment >90 clusters + 15 singletons.
    # With consolidation + target_people=50 + group_unidentified=True:
    tuned_eps = FaceClusterer.auto_tune_epsilon(faces, verbose=False, target_people=50)
    _, groups = FaceClusterer.cluster_faces(
        faces,
        eps=tuned_eps,
        target_people=50,
        group_unidentified=True,
    )
    main_groups = [cid for cid in groups if cid != "person_unidentified"]
    assert 48 <= len(main_groups) <= 52
    assert "person_unidentified" in groups
    assert len(groups["person_unidentified"]["faces"]) >= 10


def test_target_people_safety_cap_never_forces_distinct_people_merge():
    faces = []
    for p in range(5):
        base = make_unit_vec(500 + p, dim=128)
        for j in range(3):
            faces.append(
                {
                    "id": f"p{p}_{j}",
                    "embedding": make_perturbed_vec(base, 0.01, seed=p * 10 + j),
                }
            )

    _, groups = FaceClusterer.cluster_faces(
        faces,
        eps=0.42,
        target_people=2,
        group_unidentified=True,
    )
    assert len(groups) == 5


def test_rerank_clustering_and_autotune_separate_people():
    dim = 64
    faces = []
    for p in range(6):
        base = make_unit_vec(700 + p, dim=dim)
        for j in range(5):
            faces.append(
                {
                    "id": f"p{p}_{j}",
                    "embedding": make_perturbed_vec(base, 0.03, seed=p * 20 + j),
                }
            )

    tuned = FaceClusterer.auto_tune_epsilon(
        faces,
        verbose=False,
        method="rerank",
        recognition_model="ensemble_r100_r50",
        target_people=6,
    )
    updated, groups = FaceClusterer.cluster_faces(
        faces,
        eps=tuned,
        method="rerank",
        recognition_model="ensemble_r100_r50",
        target_people=6,
        group_unidentified=True,
    )
    assert len(updated) == 30
    main_groups = [cid for cid in groups if cid != "person_unidentified"]
    assert len(main_groups) == 6


def test_assign_unidentified_multiview_matches_angled_face_and_rejects_noise():
    rng = np.random.default_rng(123)
    dim = 128
    pa = np.array(make_unit_vec(810, dim=dim), dtype=np.float64)
    pb = np.array(make_unit_vec(820, dim=dim), dtype=np.float64)
    ortho = rng.normal(size=dim)
    ortho -= np.dot(ortho, pa) * pa
    ortho /= np.linalg.norm(ortho)

    # Angled singleton of person A: ~0.62 similarity to pa
    angled_a = 0.62 * pa + np.sqrt(1.0 - 0.62**2) * ortho
    angled_a /= np.linalg.norm(angled_a)

    faces_meta = [
        {"id": "a1", "embedding": make_perturbed_vec(pa.tolist(), 0.01, 1)},
        {"id": "a2", "embedding": make_perturbed_vec(pa.tolist(), 0.01, 2)},
        {"id": "a3", "embedding": make_perturbed_vec(pa.tolist(), 0.01, 3)},
        {"id": "b1", "embedding": make_perturbed_vec(pb.tolist(), 0.01, 4)},
        {"id": "b2", "embedding": make_perturbed_vec(pb.tolist(), 0.01, 5)},
        {"id": "b3", "embedding": make_perturbed_vec(pb.tolist(), 0.01, 6)},
        {"id": "u_a", "embedding": angled_a.tolist()},
        {"id": "u_noise", "embedding": make_unit_vec(999, dim=dim)},
    ]
    groups = {
        "person_group_0": {
            "cluster_id": "person_group_0",
            "person_name": "Alice",
            "faces": [{"id": "a1"}, {"id": "a2"}, {"id": "a3"}],
        },
        "person_group_1": {
            "cluster_id": "person_group_1",
            "person_name": "Bob",
            "faces": [{"id": "b1"}, {"id": "b2"}, {"id": "b3"}],
        },
        "person_unidentified": {
            "cluster_id": "person_unidentified",
            "person_name": "Chưa xác định (ảnh lẻ)",
            "faces": [{"id": "u_a"}, {"id": "u_noise"}],
        },
    }

    res = FaceClusterer.assign_unidentified_multiview(
        faces_meta,
        groups,
        recognition_model="ensemble_r100_r50",
    )
    assert res["mode"] == "named"
    assert "u_a" in res["assignments"]
    assert res["assignments"]["u_a"]["cluster_id"] == "person_group_0"
    assert "u_noise" not in res["assignments"]
