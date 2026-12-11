from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from core.exporter import FaceExporter
from routers import get_state
from schemas import ExportRequest
from state import AppState

router = APIRouter()


@router.post("/api/export")
def export_images(request: ExportRequest, state: AppState = Depends(get_state)):
    with state.lock:
        if not state.clustered_groups:
            raise HTTPException(
                status_code=400,
                detail="Chưa có dữ liệu phân cụm để xuất. Vui lòng quét thư mục ảnh trước.",
            )
        groups_snapshot = dict(state.clustered_groups)

    export_path = Path(request.export_dir)
    try:
        summary = FaceExporter.export_clusters(
            groups_snapshot,
            export_path,
            source_dir=request.source_dir,
            structure_type=request.structure_type,
            group_threshold=request.group_threshold,
            exclude_groups_from_individuals=request.exclude_groups_from_individuals,
        )
        return JSONResponse(content=summary)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi khi xuất ảnh: {str(e)}")
