from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(
    title="Never Solve It Twice — Meko Agentic Support",
    version="0.1.0",
)

app.include_router(router, prefix="/api")


@app.get("/health")
async def health():
    return {"status": "ok"}