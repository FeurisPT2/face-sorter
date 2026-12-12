from typing import Literal, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query

from core.clusterer import FaceClusterer
from routers import get_state
from schemas import (
    AssignUnidentifiedRequest,
    AutoTuneRequest,
    BatchMoveRequest,
    MergeClustersRequest,
    MoveRequest,
    RenameRequest,
)
from state import AppState

router = APIRouter()


@router.get("/api/cluster")
def get_clusters(
    eps: Optional[float] = Query(
        None,
        ge=0.05,
        le=1.0,
        description="Distance threshold; omit to use last auto-tuned value",
    ),
    method: Optional[Literal["agglomerative", "chinese_whispers", "dbscan", "rerank"]] = Query(
        None,
        description="Clustering algorithm; omit to use active method",
    ),
    target_people: Optional[int] = Query(
        None,
        ge=0,
        le=2000,
        description="Expected number of people (0 or omit to disable)",
    ),
    group_unidentified: Optional[bool] = Query(
        None,
        description="Group unmatched 1-photo faces into one bucket",
    ),
    state: AppState = Depends(get_state),
):
    with state.lock:
        kwargs = {}
        if target_people is not None:
            kwargs["target_people"] = target_people
        if group_unidentified is not None:
            kwargs["group_unidentified"] = group_unidentified
        state.run_clustering(eps=eps, method=method, **kwargs)
        return list(state.clustered_groups.values())


@router.post("/api/auto-tune")
def auto_tune_clustering(
    method: Optional[Literal["agglomerative", "chinese_whispers", "dbscan", "rerank"]] = Query(None),
    target_people: Optional[int] = Query(None, ge=0, le=2000),
    group_unidentified: Optional[bool] = Query(None),
    body: Optional[AutoTuneRequest] = Body(default=None),
    state: AppState = Depends(get_state),
):
    with state.lock:
        if not state.scan_results:
            raise HTTPException(status_code=400, detail="Chưa có dữ liệu ảnh quét để tối ưu hóa.")
        results_snapshot = list(state.scan_results)
        resolved_method = method or (body.method if body else None) or state.current_clustering_method
        rec_model = state.current_recognition_model
        raw_target = target_people if target_people is not None else (body.target_people if body else None)
        if raw_target is None:
            resolved_target = state.target_people
        elif raw_target <= 0:
            resolved_target = None
        else:
            resolved_target = int(raw_target)
        raw_group_unid = (
            group_unidentified
            if group_unidentified is not None
            else (body.group_unidentified if body else None)
        )
        resolved_group_unid = state.group_unidentified if raw_group_unid is None else bool(raw_group_unid)

    optimal_eps = FaceClusterer.auto_tune_epsilon(
        results_snapshot,
        eps_offset=state.learning_store.get_eps_offset(),
        method=resolved_method,
        recognition_model=rec_model,
        target_people=resolved_target,
    )
    optimal_eps_rounded = round(optimal_eps, 3)
    optimal_sensitivity = float(round(1.0 - optimal_eps, 2))

    with state.lock:
        state.current_cluster_eps = optimal_eps
        state.current_clustering_method = resolved_method
        state.run_clustering(
            eps=optimal_eps,
            method=resolved_method,
            target_people=resolved_target,
            group_unidentified=resolved_group_unid,
        )
        total_groups = len(state.clustered_groups)
        main_groups = sum(1 for cid in state.clustered_groups if cid != "person_unidentified")

    return {
        "status": "success",
        "optimal_eps": optimal_eps_rounded,
        "optimal_sensitivity": optimal_sensitivity,
        "method": resolved_method,
        "total_groups": total_groups,
        "main_groups": main_groups,
        "message": f"Đã tìm thấy độ nhạy tối ưu: {optimal_sensitivity} (eps: {optimal_eps_rounded})",
    }


@router.post("/api/rename")
def rename_person(request: RenameRequest, state: AppState = Depends(get_state)):
    cluster_id = request.cluster_id
    new_name = request.new_name.strip()

    if not new_name:
        raise HTTPException(status_code=400, detail="Tên không được để trống.")

    with state.lock:
        exists_in_groups = cluster_id in state.clustered_groups
        old_name = state.person_names.get(cluster_id) or (
            state.clustered_groups[cluster_id].get("person_name") if exists_in_groups else ""
        )

        if exists_in_groups:
            group_faces = state.clustered_groups[cluster_id].get("faces", [])
            for face in group_faces:
                state.face_person_names[face["id"]] = new_name
            for face in group_faces:
                raw = state.face_index.get(face["id"])
                if raw and raw.get("embedding"):
                    state.learning_store.add_person_prototype(
                        new_name,
                        raw["embedding"],
                        recognition_model=state.current_recognition_model,
                    )
                    break
            state.run_clustering()
        else:
            state.pending_cluster_names[cluster_id] = new_name
            state.person_names[cluster_id] = new_name

    state.history_store.add_event(
        "rename",
        {
            "cluster_id": cluster_id,
            "old_name": old_name,
            "new_name": new_name,
        },
    )

    return {"status": "success", "message": f"Đã đổi tên nhóm thành '{new_name}'"}


@router.post("/api/merge-clusters")
def api_merge_clusters(request: MergeClustersRequest, state: AppState = Depends(get_state)):
    with state.lock:
        info = state.merge_clusters(request.source_cluster_id, request.target_cluster_id)
        state.run_clustering()
        groups_snapshot = list(state.clustered_groups.values())

    state.history_store.add_event(
        "merge",
        {
            "source_cluster_id": request.source_cluster_id,
            "target_cluster_id": request.target_cluster_id,
            "source_group_name": info["source_name"],
            "target_group_name": info["target_name"],
            "source_name": info["source_name"],
            "target_name": info["target_name"],
            "faces_moved_count": info["moved_count"],
        },
    )
    return {
        "status": "success",
        "groups": groups_snapshot,
    }


@router.post("/api/move-face")
def move_face_to_group(request: MoveRequest, state: AppState = Depends(get_state)):
    info = state.move_faces([request.face_id], request.target_cluster_id)

    state.history_store.add_event(
        "move",
        {
            "face_id": request.face_id,
            "target_cluster_id": request.target_cluster_id,
            "from_group_name": info["from_group_name"],
            "to_group_name": info["to_group_name"],
            "target_name": info["to_group_name"],
            "face_crop_image": info["face_crop_image"],
            "photo_name": info["photo_name"],
        },
    )

    return {"status": "success", "message": "Đã chuyển khuôn mặt sang nhóm mới."}


@router.post("/api/move-faces")
def move_faces_batch(request: BatchMoveRequest, state: AppState = Depends(get_state)):
    info = state.move_faces(request.face_ids, request.target_cluster_id)

    state.history_store.add_event(
        "move",
        {
            "face_ids": request.face_ids,
            "moved_count": info["moved_count"],
            "target_cluster_id": request.target_cluster_id,
            "from_group_name": info["from_group_name"],
            "to_group_name": info["to_group_name"],
            "target_name": info["to_group_name"],
            "face_crop_image": info["face_crop_image"],
            "photo_name": info["photo_name"],
        },
    )

    return {
        "status": "success",
        "moved_count": info["moved_count"],
        "message": f"Đã chuyển {info['moved_count']} khuôn mặt sang nhóm mới.",
    }


@router.post("/api/assign-unidentified")
def assign_unidentified(
    body: Optional[AssignUnidentifiedRequest] = Body(default=None),
    state: AppState = Depends(get_state),
):
    req = body or AssignUnidentifiedRequest()
    res = state.assign_unidentified_faces(
        min_similarity=req.min_similarity,
        min_margin=req.min_margin,
        named_only=req.named_only,
    )
    if res["assigned_count"] > 0:
        state.history_store.add_event(
            "move",
            {
                "moved_count": res["assigned_count"],
                "from_group_name": "Chưa xác định (ảnh lẻ)",
                "to_group_name": f"{res['target_groups_count']} nhóm ({res['mode']})",
                "target_name": "Tự động phân loại ảnh lẻ",
            },
        )
    return {
        "status": "success",
        "assigned_count": res["assigned_count"],
        "remaining_unidentified": res["remaining_unidentified"],
        "mode": res["mode"],
        "target_groups_count": res["target_groups_count"],
        "message": (
            f"Đã tự động phân loại {res['assigned_count']} ảnh lẻ; còn lại {res['remaining_unidentified']} ảnh lẻ."
        ),
        "groups": res["groups"],
    }
