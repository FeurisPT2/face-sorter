from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from routers import clusters, export, history, learning, scan
from state import AppState


def create_app(app_state: Optional[AppState] = None) -> FastAPI:
    """Create and configure the FastAPI application with an explicit AppState."""
    application = FastAPI(title="Yearbook Face Sorter API")
    resolved_state = app_state or AppState(base_dir=Path(__file__).parent)
    application.state.app_state = resolved_state

    # Mount cache for cropped face thumbnails
    application.mount(
        "/static/cache",
        StaticFiles(directory=str(resolved_state.cache_dir)),
        name="cache",
    )

    # Register domain routers
    application.include_router(scan.router)
    application.include_router(clusters.router)
    application.include_router(learning.router)
    application.include_router(export.router)
    application.include_router(history.router)

    @application.get("/")
    def serve_index(request: Request):
        current_state: AppState = request.app.state.app_state
        index_file = current_state.static_dir / "index.html"
        if not index_file.exists():
            return HTMLResponse(
                "<html><body><h1>Giao diện đang được khởi tạo...</h1></body></html>"
            )
        return FileResponse(str(index_file))

    # Mount static directory for JS/CSS assets after explicit routes
    application.mount(
        "/static",
        StaticFiles(directory=str(resolved_state.static_dir)),
        name="static",
    )

    return application


app = create_app()
state = app.state.app_state
