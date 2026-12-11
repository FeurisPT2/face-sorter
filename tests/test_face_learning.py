import json

from core.face_learning import FaceLearningStore
from tests.conftest import make_unit_vec


def test_atomic_save_and_dismissed_cleared_on_feedback(tmp_path):
    store_path = tmp_path / "face_learning.json"
    store = FaceLearningStore(store_path)

    # First skip -> added to dismissed
    store.record_feedback(
        "person_group_0",
        "person_group_1",
        same=None,
        similarity=0.55,
        skipped=True,
        session_scope=str(tmp_path / "dir_a"),
    )
    assert store.is_dismissed("person_group_0", "person_group_1", session_scope=str(tmp_path / "dir_a"))

    # Then confirm same -> must be removed from dismissed on disk too!
    store.record_feedback(
        "person_group_0",
        "person_group_1",
        same=True,
        similarity=0.55,
        skipped=False,
        session_scope=str(tmp_path / "dir_a"),
    )
    assert not store.is_dismissed(
        "person_group_0", "person_group_1", session_scope=str(tmp_path / "dir_a")
    )

    reloaded = FaceLearningStore(store_path)
    assert not reloaded.is_dismissed(
        "person_group_0", "person_group_1", session_scope=str(tmp_path / "dir_a")
    )
    assert reloaded.is_must_link(
        "person_group_0", "person_group_1", session_scope=str(tmp_path / "dir_a")
    )
    # Valid JSON on disk and no leftover .tmp
    assert json.loads(store_path.read_text(encoding="utf-8"))
    assert not store_path.with_suffix(".tmp").exists()


def test_scoped_must_link_does_not_leak_across_directories(tmp_path):
    store = FaceLearningStore(tmp_path / "face_learning.json")
    dir_a = str(tmp_path / "album_a")
    dir_b = str(tmp_path / "album_b")

    store.record_feedback(
        "person_group_0",
        "person_group_1",
        same=True,
        similarity=0.58,
        session_scope=dir_a,
    )

    assert store.is_must_link("person_group_0", "person_group_1", session_scope=dir_a)
    assert not store.is_must_link("person_group_0", "person_group_1", session_scope=dir_b)
    assert store.get_must_link_components(session_scope=dir_b) == {}


def test_cross_model_prototypes_do_not_crash(tmp_path):
    store = FaceLearningStore(tmp_path / "face_learning.json")
    vec_512 = make_unit_vec(10, dim=512)
    vec_128 = make_unit_vec(20, dim=128)

    # Save ArcFace 512-D and SFace 128-D prototypes under the same name
    store.add_person_prototype("Alice", vec_512, recognition_model="arcface_r50")
    store.add_person_prototype("Alice", vec_128, recognition_model="sface")

    # Query hints with 128-D scan results — must match 128-D prototype without ValueError
    scan_results = [{"id": "f1", "embedding": vec_128}]
    clustered_groups = {
        "person_group_0": {
            "cluster_id": "person_group_0",
            "person_name": "Nhóm người 1",
            "faces": [{"id": "f1", "original_image": "a.jpg", "bbox": [0, 0, 10, 10]}],
        }
    }
    hints = store.prototype_hints_for_clusters(scan_results, clustered_groups)
    assert len(hints) == 1
    assert hints[0]["suggested_name"] == "Alice"
    assert hints[0]["similarity"] > 0.99
