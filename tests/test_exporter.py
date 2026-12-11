from pathlib import Path
import pytest

from core.exporter import FaceExporter


def _create_dummy_img(path: Path, content: bytes = b"img"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_export_layouts_and_group_photo_separation(tmp_path):
    src = tmp_path / "src"
    img_solo = src / "12A" / "solo.jpg"
    img_group = src / "12A" / "class_photo.jpg"
    _create_dummy_img(img_solo, b"solo")
    _create_dummy_img(img_group, b"group")

    groups = {
        "g1": {
            "cluster_id": "g1",
            "person_name": "Nguyen Van A",
            "faces": [
                {"id": "f1", "original_image": str(img_solo)},
                {"id": "f2", "original_image": str(img_group)},
            ],
        },
        "g2": {
            "cluster_id": "g2",
            "person_name": "Tran Thi B",
            "faces": [
                {"id": "f3", "original_image": str(img_group)},
            ],
        },
        "g3": {
            "cluster_id": "g3",
            "person_name": "Le Van C",
            "faces": [
                {"id": "f4", "original_image": str(img_group)},
            ],
        },
    }

    # Test person_first with group_threshold=3 and exclude_groups_from_individuals=True
    out_pf = tmp_path / "out_pf"
    summary = FaceExporter.export_clusters(
        groups,
        out_pf,
        source_dir=src,
        structure_type="person_first",
        group_threshold=3,
        exclude_groups_from_individuals=True,
    )
    assert summary["success"] is True
    assert summary["total_group_photos"] == 1
    assert (out_pf / "Ảnh tập thể" / "12A" / "class_photo.jpg").exists()
    assert (out_pf / "Nguyen Van A" / "12A" / "solo.jpg").exists()
    assert not (out_pf / "Nguyen Van A" / "12A" / "class_photo.jpg").exists()

    # Test subdir_first
    out_sf = tmp_path / "out_sf"
    FaceExporter.export_clusters(
        groups,
        out_sf,
        source_dir=src,
        structure_type="subdir_first",
        group_threshold=5,
        exclude_groups_from_individuals=False,
    )
    assert (out_sf / "12A" / "Nguyen Van A" / "solo.jpg").exists()


def test_export_blocks_malicious_cluster_id_traversal(tmp_path):
    src = tmp_path / "src"
    img = src / "photo.jpg"
    _create_dummy_img(img)

    export_dir = tmp_path / "export"
    groups = {
        "evil": {
            "cluster_id": "../../outside_evil",
            "person_name": "!!!",  # Sanitizes to empty -> falls back to Group_<sanitized_cid>
            "faces": [{"id": "f1", "original_image": str(img)}],
        }
    }

    summary = FaceExporter.export_clusters(groups, export_dir, source_dir=src)
    assert summary["success"] is True
    assert not (tmp_path / "outside_evil").exists()
    exported_folders = [p.name for p in export_dir.iterdir() if p.is_dir()]
    assert len(exported_folders) == 1
    assert exported_folders[0].startswith("Group_")
