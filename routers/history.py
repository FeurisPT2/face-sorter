from fastapi import APIRouter, Depends, HTTPException

from routers import get_state
from state import AppState

router = APIRouter()


@router.get("/api/history")
def get_history(state: AppState = Depends(get_state)):
    return state.history_store.get_all_events()


@router.post("/api/history/clear")
def clear_history(state: AppState = Depends(get_state)):
    state.history_store.clear_history()
    return {"status": "success", "message": "Đã xoá toàn bộ lịch sử hoạt động."}


@router.post("/api/history/delete/{event_id}")
def delete_history_event(event_id: int, state: AppState = Depends(get_state)):
    success = state.history_store.delete_event(event_id)
    if not success:
        raise HTTPException(status_code=404, detail="Không tìm thấy sự kiện lịch sử.")
    return {"status": "success", "message": "Đã xoá sự kiện lịch sử thành công."}
