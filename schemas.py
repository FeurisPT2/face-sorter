from typing import List, Literal, Optional
from pydantic import BaseModel, Field

CLUSTER_ID_PATTERN = r"^[A-Za-z0-9_-]{1,80}$"


class ScanRequest(BaseModel):
    source_dir: str = Field(min_length=1)
    workers: int = Field(default=4, ge=1, le=64)
    detection_model: Literal["scrfd", "retinaface", "yunet"] = "scrfd"
    recognition_model: Literal["arcface_r50", "glintr100", "arcface_r100", "sface"] = "arcface_r50"
    clustering_method: Literal["agglomerative", "chinese_whispers", "dbscan"] = "agglomerative"
    min_sharpness: float = Field(default=120.0, ge=0.0, le=500.0)


class AutoTuneRequest(BaseModel):
    method: Optional[Literal["agglomerative", "chinese_whispers", "dbscan"]] = None


class RenameRequest(BaseModel):
    cluster_id: str = Field(pattern=CLUSTER_ID_PATTERN)
    new_name: str = Field(min_length=1, max_length=200)


class MoveRequest(BaseModel):
    face_id: str = Field(min_length=1)
    target_cluster_id: str = Field(pattern=CLUSTER_ID_PATTERN)


class BatchMoveRequest(BaseModel):
    face_ids: List[str] = Field(min_length=1)
    target_cluster_id: str = Field(pattern=CLUSTER_ID_PATTERN)


class LearnFeedbackRequest(BaseModel):
    cluster_a: str = Field(pattern=CLUSTER_ID_PATTERN)
    cluster_b: str = Field(pattern=CLUSTER_ID_PATTERN)
    same: Optional[bool] = None
    skipped: bool = False
    similarity: Optional[float] = None


class MergeClustersRequest(BaseModel):
    source_cluster_id: str = Field(pattern=CLUSTER_ID_PATTERN)
    target_cluster_id: str = Field(pattern=CLUSTER_ID_PATTERN)


class ExportRequest(BaseModel):
    export_dir: str = Field(min_length=1)
    source_dir: Optional[str] = None
    structure_type: Literal["flat", "person_first", "subdir_first"] = "flat"
    group_threshold: int = Field(default=5, ge=1, le=100)
    exclude_groups_from_individuals: bool = False
