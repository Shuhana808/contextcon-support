"""FastAPI application entrypoint for the two-tier Meko support service."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from app.api.routes import router
from app.services.meko_client import meko_client

logger = logging.getLogger(__name__)
DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage the shared persistent Meko MCP session across the app lifecycle."""
    try:
        await meko_client.connect()
    except Exception as exc:
        logger.warning("Failed to open persistent Meko MCP session at startup: %s", exc)
    try:
        yield
    finally:
        await meko_client.close()


app = FastAPI(
    title="Never Solve It Twice — Meko Agentic Support",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router, prefix="/api")


@app.get("/", include_in_schema=False)
async def dashboard():
    """Serve the single-page support operations and benchmark dashboard."""
    return FileResponse(DASHBOARD_PATH, media_type="text/html")


@app.get("/health")
async def health():
    """Return service liveness status."""
    return {"status": "ok"}