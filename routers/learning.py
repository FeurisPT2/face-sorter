import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from core.clusterer import FaceClusterer
from core.face_learning import FaceLearningStore
from routers import get_state
from schemas import LearnFeedbackRequest
from state import AppState

router = APIRouter()


def _learn_feedback_response(state: AppState, merged: bool, stale: bool = False, message: str = ""):
    with state.lock:
        scan_results = list(state.scan_results)
        clustered_groups = dict(state.clustered_groups)
        current_eps = state.current_cluster_eps
        rec_model = state.current_recognition_model
    profile = FaceClusterer.get_model_profile(rec_model)
    scope = state.current_session_scope()
    suggestions = state.learning_store.suggest_pairs(
        scan_results,
        clustered_groups,
        limit=12,
        session_scope=scope,
        sim_min=profile["suggest_min"],
        sim_max=profile["suggest_max"],
    )
    return {
        "status": "stale" if stale else "success",
        "merged": merged,
        "stale": stale,
        "message": message,
        "optimal_eps": round(current_eps, 3),
        "optimal_sensitivity": round(1.0 - current_eps, 2),
        "stats": state.learning_store.get_stats(),
        "remaining_suggestions": len(suggestions),
        "suggestions": suggestions,
        "groups": list(clustered_groups.values()),
    }


@router.get("/api/learn/suggestions")
def learn_suggestions(
    limit: int = Query(8, ge=1, le=20),
    state: AppState = Depends(get_state),
):
    with state.lock:
        if not state.scan_results or not state.clustered_groups:
            return {"suggestions": [], "stats": state.learning_store.get_stats()}
        scan_results = list(state.scan_results)
        clustered_groups = dict(state.clustered_groups)
        rec_model = state.current_recognition_model

    profile = FaceClusterer.get_model_profile(rec_model)
    scope = state.current_session_scope()
    suggestions = state.learning_store.suggest_pairs(
        scan_results,
        clustered_groups,
        limit=limit,
        session_scope=scope,
        sim_min=profile["suggest_min"],
        sim_max=profile["suggest_max"],
    )
    return {
        "suggestions": suggestions,
        "stats": state.learning_store.get_stats(),
        "name_hints": state.learning_store.prototype_hints_for_clusters(
            scan_results, clustered_groups
        ),
    }


@router.get("/api/learn/stats")
def learn_stats(state: AppState = Depends(get_state)):
    return state.learning_store.get_stats()


@router.post("/api/learn/feedback")
def learn_feedback(request: LearnFeedbackRequest, state: AppState = Depends(get_state)):
    if request.cluster_a == request.cluster_b:
        raise HTTPException(status_code=400, detail="Hai nhóm phải khác nhau.")

    with state.lock:
        a_exists = request.cluster_a in state.clustered_groups
        b_exists = request.cluster_b in state.clustered_groups
        scan_results = list(state.scan_results)
        clustered_groups = dict(state.clustered_groups)
        person_names = dict(state.person_names)

    centroids, _ = FaceLearningStore.build_cluster_centroids(scan_results, clustered_groups)
    sim = float(request.similarity) if request.similarity is not None else 0.5
    if request.cluster_a in centroids and request.cluster_b in centroids:
        if centroids[request.cluster_a].shape == centroids[request.cluster_b].shape:
            sim = float(np.dot(centroids[request.cluster_a], centroids[request.cluster_b]))

    faces_a = clustered_groups[request.cluster_a].get("faces", []) if a_exists else []
    faces_b = clustered_groups[request.cluster_b].get("faces", []) if b_exists else []
    scope = state.current_session_scope()

    state.learning_store.record_feedback(
        request.cluster_a,
        request.cluster_b,
        same=request.same,
        similarity=sim,
        skipped=request.skipped,
        session_scope=scope,
        faces_a=faces_a,
        faces_b=faces_b,
    )

    name_a = person_names.get(request.cluster_a) or (
        clustered_groups[request.cluster_a].get("person_name") if a_exists else ""
    )
    name_b = person_names.get(request.cluster_b) or (
        clustered_groups[request.cluster_b].get("person_name") if b_exists else ""
    )
    crop_a = faces_a[0].get("crop_image", "") if faces_a else ""
    crop_b = faces_b[0].get("crop_image", "") if faces_b else ""

    state.history_store.add_event(
        "learn",
        {
            "cluster_a": request.cluster_a,
            "cluster_b": request.cluster_b,
            "name_a": name_a,
            "name_b": name_b,
            "face_a_name": name_a,
            "face_b_name": name_b,
            "face_a_crop": crop_a,
            "face_b_crop": crop_b,
            "same": request.same,
            "is_same": None if request.skipped else request.same,
            "skipped": request.skipped,
            "similarity": sim,
        },
    )

    merged = False
    stale = not (a_exists and b_exists)

    if request.same is True and not request.skipped and a_exists and b_exists:
        state.merge_clusters(request.cluster_a, request.cluster_b)
        merged = True

    with state.lock:
        results_snapshot = list(state.scan_results)
        method = state.current_clustering_method
        rec_model = state.current_recognition_model

    if len(results_snapshot) >= 2:
        new_eps = FaceClusterer.auto_tune_epsilon(
            results_snapshot,
            eps_offset=state.learning_store.get_eps_offset(),
            verbose=False,
            method=method,
            recognition_model=rec_model,
        )
        with state.lock:
            state.current_cluster_eps = new_eps
            state.run_clustering(eps=new_eps, method=method)
    else:
        with state.lock:
            state.run_clustering()

    if stale:
        return _learn_feedback_response(
            state,
            merged=False,
            stale=True,
            message="Một hoặc hai nhóm đã được gộp/thay đổi. Đã ghi nhận phản hồi và tải câu hỏi mới.",
        )

    return _learn_feedback_response(state, merged=merged)


@router.post("/api/learn/reset")
def learn_reset_all(state: AppState = Depends(get_state)):
    """Xóa toàn bộ dữ liệu AI đã học (file data/face_learning.json)."""
    state.learning_store.clear_all()

    with state.lock:
        results_snapshot = list(state.scan_results)
        method = state.current_clustering_method
        rec_model = state.current_recognition_model

    if results_snapshot and len(results_snapshot) >= 2:
        new_eps = FaceClusterer.auto_tune_epsilon(
            results_snapshot,
            eps_offset=0.0,
            verbose=False,
            method=method,
            recognition_model=rec_model,
        )
        with state.lock:
            state.current_cluster_eps = new_eps
            state.run_clustering(eps=new_eps, method=method)
    elif results_snapshot:
        with state.lock:
            state.run_clustering()

    with state.lock:
        groups_snapshot = list(state.clustered_groups.values())
        current_eps = state.current_cluster_eps

    return {
        "status": "success",
        "message": "Đã xóa toàn bộ dữ liệu AI đã học.",
        "stats": state.learning_store.get_stats(),
        "groups": groups_snapshot,
        "optimal_eps": round(current_eps, 3),
        "optimal_sensitivity": round(1.0 - current_eps, 2),
    }
