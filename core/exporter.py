import logging
import re
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _relative_parent(orig_img_path: Path, source_path: Optional[Path]) -> Optional[Path]:
    """Return safe relative parent path under source_path, or None if outside/root."""
    if not source_path:
        return None
    try:
        rel_path = orig_img_path.resolve().relative_to(source_path.resolve())
        if rel_path.parent != Path(".") and ".." not in rel_path.parts:
            return rel_path.parent
    except Exception:
        pass
    return None


def _unique_dest_path(dest_dir: Path, filename: str) -> Path:
    """Return a collision-safe destination path inside dest_dir."""
    dest_file_path = dest_dir / filename
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while dest_file_path.exists():
        dest_file_path = dest_dir / f"{stem}_{counter}{suffix}"
        counter += 1
    return dest_file_path


def _assert_within_root(dest_dir: Path, export_root: Path) -> Path:
    resolved = dest_dir.resolve()
    if not resolved.is_relative_to(export_root):
        raise ValueError(f"Đường dẫn xuất không hợp lệ (nằm ngoài thư mục gốc): {dest_dir}")
    return resolved


class FaceExporter:
    @staticmethod
    def export_clusters(
        cluster_groups,
        export_dir,
        source_dir=None,
        structure_type="flat",
        group_threshold=5,
        exclude_groups_from_individuals=False,
    ):
        """
        Copies the original photos of each cluster group into organized folders,
        and automatically groups collective/group photos into a separate directory,
        optionally preserving original subdirectory structure.
        """
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        export_root = export_dir.resolve()

        source_path = Path(source_dir) if source_dir else None

        summary = {
            "success": True,
            "total_groups": 0,
            "total_files_copied": 0,
            "total_group_photos": 0,
            "message": "",
            "details": [],
        }

        groups_list = cluster_groups.values() if isinstance(cluster_groups, dict) else cluster_groups

        # 1. Count faces per original image to identify group photos
        faces_per_image = {}
        unique_image_paths = {}
        for group in groups_list:
            for face in group.get("faces", []):
                img_path_str = face["original_image"]
                img_path = Path(img_path_str)
                unique_image_paths[img_path_str] = img_path
                faces_per_image.setdefault(img_path_str, set()).add(face["id"])

        group_photos_paths = {
            img_path_str
            for img_path_str, face_ids in faces_per_image.items()
            if len(face_ids) >= group_threshold
        }

        # 2. Export Group Photos to a dedicated folder if any exist
        if group_photos_paths:
            group_photos_dir = export_dir / "Ảnh tập thể"
            _assert_within_root(group_photos_dir, export_root)
            group_photos_dir.mkdir(parents=True, exist_ok=True)

            copied_group_photos = 0
            for img_path_str in group_photos_paths:
                orig_img_path = unique_image_paths[img_path_str]
                if not orig_img_path.exists():
                    continue

                rel_parent = _relative_parent(orig_img_path, source_path)
                dest_dir = group_photos_dir / rel_parent if rel_parent else group_photos_dir
                _assert_within_root(dest_dir, export_root)
                dest_dir.mkdir(parents=True, exist_ok=True)

                dest_file_path = _unique_dest_path(dest_dir, orig_img_path.name)
                try:
                    shutil.copy2(orig_img_path, dest_file_path)
                    copied_group_photos += 1
                except Exception as e:
                    logger.warning("Error copying group photo %s: %s", orig_img_path, e)
                    summary["success"] = False

            summary["total_group_photos"] = copied_group_photos

        # 3. Export individual groups
        for group in groups_list:
            person_name = group.get("person_name", "Chưa xác định").strip()
            safe_name = "".join(
                c for c in person_name if c.isalnum() or c in (" ", "_", "-")
            ).strip()
            if not safe_name or safe_name in (".", ".."):
                safe_cid = re.sub(r"[^A-Za-z0-9_-]", "_", str(group.get("cluster_id") or "unknown"))
                safe_name = f"Group_{safe_cid}"

            copied_in_group = set()
            group_copied_count = 0

            for face in group.get("faces", []):
                img_path_str = face["original_image"]
                orig_img_path = Path(img_path_str)

                if exclude_groups_from_individuals and img_path_str in group_photos_paths:
                    continue

                if not orig_img_path.exists():
                    logger.warning("Original image not found: %s", orig_img_path)
                    continue

                if orig_img_path in copied_in_group:
                    continue

                rel_parent = _relative_parent(orig_img_path, source_path)

                if rel_parent:
                    if structure_type == "person_first":
                        dest_dir = export_dir / safe_name / rel_parent
                    elif structure_type == "subdir_first":
                        dest_dir = export_dir / rel_parent / safe_name
                    else:  # flat
                        dest_dir = export_dir / safe_name
                else:
                    dest_dir = export_dir / safe_name

                _assert_within_root(dest_dir, export_root)
                dest_dir.mkdir(parents=True, exist_ok=True)

                dest_file_path = _unique_dest_path(dest_dir, orig_img_path.name)

                try:
                    shutil.copy2(orig_img_path, dest_file_path)
                    copied_in_group.add(orig_img_path)
                    group_copied_count += 1
                except Exception as e:
                    logger.warning("Error copying %s to %s: %s", orig_img_path, dest_file_path, e)
                    summary["success"] = False

            if group_copied_count > 0:
                summary["total_groups"] += 1
                summary["total_files_copied"] += group_copied_count
                summary["details"].append(
                    {
                        "person_name": person_name,
                        "folder_name": safe_name,
                        "photos_count": group_copied_count,
                    }
                )

        msg_parts = []
        if summary["total_group_photos"] > 0:
            msg_parts.append(
                f"đã phân loại {summary['total_group_photos']} ảnh vào thư mục 'Ảnh tập thể'"
            )
        if summary["total_files_copied"] > 0:
            msg_parts.append(
                f"xuất {summary['total_files_copied']} ảnh cá nhân vào {summary['total_groups']} thư mục riêng"
            )

        if msg_parts:
            summary["message"] = "Đã xuất thành công: " + ", và ".join(msg_parts) + "."
        else:
            summary["message"] = "Không có ảnh nào được xuất."

        return summary
