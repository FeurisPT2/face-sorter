import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import create_app
from state import AppState
from tests.conftest import make_perturbed_vec, make_unit_vec


def _seed_scan_state(app_state: AppState, tmp_path):
    img_dir = tmp_path / "photos"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_a = img_dir / "alice.jpg"
    img_b = img_dir / "bob.jpg"
    blank = np.full((64, 64, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(img_a), blank)
    cv2.imwrite(str(img_b), blank)

    va = make_unit_vec(1)
    vb = make_unit_vec(2)
    faces = [
        {
            "id": "f_a1",
            "original_image": str(img_a),
            "original_image_name": "alice.jpg",
            "crop_image": "/static/cache/f_a1.jpg",
            "bbox": [10, 10, 20, 20],
            "score": 0.98,
            "embedding": make_perturbed_vec(va, 0.01, 1),
        },
        {
            "id": "f_a2",
            "original_image": str(img_a),
            "original_image_name": "alice.jpg",
            "crop_image": "/static/cache/f_a2.jpg",
            "bbox": [30, 10, 20, 20],
            "score": 0.97,
            "embedding": make_perturbed_vec(va, 0.01, 2),
        },
        {
            "id": "f_b1",
            "original_image": str(img_b),
            "original_image_name": "bob.jpg",
            "crop_image": "/static/cache/f_b1.jpg",
            "bbox": [10, 10, 20, 20],
            "score": 0.96,
            "embedding": make_perturbed_vec(vb, 0.01, 3),
        },
        {
            "id": "f_b2",
            "original_image": str(img_b),
            "original_image_name": "bob.jpg",
            "crop_image": "/static/cache/f_b2.jpg",
            "bbox": [30, 10, 20, 20],
            "score": 0.95,
            "embedding": make_perturbed_vec(vb, 0.01, 4),
        },
    ]

    with app_state.lock:
        app_state.current_source_dir = img_dir.resolve()
        app_state.scan_results = faces
        app_state.face_index = {f["id"]: f for f in faces}
        app_state.allowed_original_paths = {img_a.resolve(), img_b.resolve()}
        app_state.run_clustering(eps=0.35)
    return img_a, img_b


def test_original_photo_blocks_lfi_and_allows_face_id(isolated_app):
    client, app_state, tmp_path = isolated_app
    img_a, _ = _seed_scan_state(app_state, tmp_path)

    # Arbitrary file read must be blocked
    r_etc = client.get("/api/original-photo", params={"path": "/etc/passwd"})
    assert r_etc.status_code == 403

    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("secret", encoding="utf-8")
    r_secret = client.get("/api/original-photo", params={"path": str(secret_file)})
    assert r_secret.status_code == 403

    # Valid face_id returns 200
    r_ok = client.get("/api/original-photo", params={"face_id": "f_a1"})
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"].startswith("image/")

    # Valid scanned path also works
    r_path = client.get("/api/original-photo", params={"path": str(img_a)})
    assert r_path.status_code == 200


def test_pydantic_validation_rejects_invalid_scan_and_export_inputs(isolated_app):
    client, _, tmp_path = isolated_app
    src = tmp_path / "imgs"
    src.mkdir()

    assert client.post("/api/scan", json={"source_dir": str(src), "workers": 0}).status_code == 422
    assert (
        client.post(
            "/api/scan", json={"source_dir": str(src), "detection_model": "invalid_model"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/export",
            json={"export_dir": str(tmp_path / "out"), "structure_type": "evil"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/export",
            json={"export_dir": str(tmp_path / "out"), "group_threshold": 0},
        ).status_code
        == 422
    )


def test_rename_preserves_name_across_eps_recluster(isolated_app):
    client, app_state, tmp_path = isolated_app
    _seed_scan_state(app_state, tmp_path)

    groups = client.get("/api/cluster").json()
    alice_cluster = next(
        g["cluster_id"] for g in groups if any(f["id"] == "f_a1" for f in g["faces"])
    )

    r = client.post("/api/rename", json={"cluster_id": alice_cluster, "new_name": "Alice"})
    assert r.status_code == 200

    # Re-cluster with a slightly different eps -> Alice must still be named Alice
    re_groups = client.get("/api/cluster", params={"eps": 0.42}).json()
    alice_group = next(g for g in re_groups if any(f["id"] == "f_a1" for f in g["faces"]))
    assert alice_group["person_name"] == "Alice"


def test_move_face_validates_target_and_supports_batch_custom_group(isolated_app):
    client, app_state, tmp_path = isolated_app
    _seed_scan_state(app_state, tmp_path)

    # Path traversal or unknown cluster rejected
    assert (
        client.post(
            "/api/move-face",
            json={"face_id": "f_a1", "target_cluster_id": "../../evil"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/move-face",
            json={"face_id": "f_a1", "target_cluster_id": "nonexistent_group"},
        ).status_code
        == 400
    )

    # Create a custom group via rename, then batch move faces into it
    assert (
        client.post(
            "/api/rename",
            json={"cluster_id": "custom_group_999", "new_name": "Custom VIP"},
        ).status_code
        == 200
    )
    r_batch = client.post(
        "/api/move-faces",
        json={"face_ids": ["f_a1", "f_b1"], "target_cluster_id": "custom_group_999"},
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["moved_count"] == 2

    groups = client.get("/api/cluster").json()
    vip = next(g for g in groups if g["person_name"] == "Custom VIP")
    assert {f["id"] for f in vip["faces"]} == {"f_a1", "f_b1"}


def test_reset_clears_state_and_index_fallback_works(tmp_path):
    # Separate app with empty static dir to test HTMLResponse fallback (previously crashed NameError)
    app_state = AppState(base_dir=tmp_path)
    client = TestClient(create_app(app_state))

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Giao diện đang được khởi tạo" in r_home.text

    _seed_scan_state(app_state, tmp_path)
    r_reset = client.post("/api/reset")
    assert r_reset.status_code == 200
    assert client.get("/api/scan-status").json()["status"] == "idle"
    assert client.get("/api/cluster").json() == []


def test_cluster_and_autotune_support_new_methods_and_validation(isolated_app):
    client, app_state, tmp_path = isolated_app
    _seed_scan_state(app_state, tmp_path)

    for method in ("agglomerative", "chinese_whispers", "dbscan"):
        r_cl = client.get("/api/cluster", params={"eps": 0.40, "method": method})
        assert r_cl.status_code == 200
        assert len(r_cl.json()) == 2

        r_at = client.post("/api/auto-tune", params={"method": method})
        assert r_at.status_code == 200
        assert r_at.json()["method"] == method

    # Invalid clustering method or sharpness rejected by Pydantic
    src = tmp_path / "imgs"
    src.mkdir(exist_ok=True)
    assert (
        client.post(
            "/api/scan",
            json={
                "source_dir": str(src),
                "detection_model": "scrfd",
                "recognition_model": "glintr100",
                "clustering_method": "bad_algo",
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/scan",
            json={
                "source_dir": str(src),
                "min_sharpness": -5.0,
            },
        ).status_code
        == 422
    )


def test_system_info_reports_ort_provider_fields(isolated_app):
    client, _, _ = isolated_app
    resp = client.get("/api/system-info")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["cpu_count"], int) and data["cpu_count"] >= 1
    assert isinstance(data["provider"], str) and data["provider"]
    assert isinstance(data["device_label"], str) and data["device_label"]
    assert isinstance(data["is_gpu"], bool)
    assert isinstance(data["available_providers"], list)
