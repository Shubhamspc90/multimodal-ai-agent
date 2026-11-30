from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from backend.app.api.routes.auth import router as auth_router
from backend.app.api.routes.conversations import (
    router as conversations_router,
)
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.image import router as image_router
from backend.app.api.routes.text import router as text_router
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging

settings = get_settings()
configure_logging(settings.log_level)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown."""

    yield


app = FastAPI(
    title=settings.app_name,
    lifespan=lifespan,
)

app.include_router(health_router, prefix="/api/v1")
app.include_router(text_router, prefix="/api/v1")
app.include_router(image_router, prefix="/api/v1")
if settings.enable_audio:
    from backend.app.api.routes.audio import router as audio_router

    app.include_router(audio_router, prefix="/api/v1")
if settings.enable_documents:
    from backend.app.api.routes.documents import router as documents_router

    app.include_router(documents_router, prefix="/api/v1")
app.include_router(conversations_router, prefix="/api/v1")
app.include_router(auth_router, prefix="/api/v1")

# Serve the production React build from the same origin as the API.
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@app.get("/{full_path:path}", include_in_schema=False)
def serve_frontend(full_path: str):
    """Serve frontend assets and support React client-side routing."""

    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not Found")

    frontend_root = FRONTEND_DIST.resolve()
    index_file = frontend_root / "index.html"

    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Frontend build not found")

    requested_file = (frontend_root / full_path).resolve()

    if requested_file.is_relative_to(frontend_root) and requested_file.is_file():
        return FileResponse(requested_file)

    if full_path == "assets" or full_path.startswith("assets/"):
        raise HTTPException(status_code=404, detail="Asset not found")

    return FileResponse(index_file)
