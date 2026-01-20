"""FastAPI application for Bowling RAG Assistant."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.api.routes import router
from src.core.config import get_settings

# Static files directory
STATIC_DIR = Path(__file__).parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown tasks."""
    # Startup
    settings = get_settings()
    print("=" * 50)
    print("Bowling RAG Assistant starting...")
    print(f"LLM Model: {settings.llm.model}")
    print(f"Embeddings: {settings.embeddings.model}")
    print(f"Qdrant: {settings.qdrant.host}:{settings.qdrant.port}")
    print("=" * 50)

    yield

    # Shutdown
    print("Bowling RAG Assistant shutting down...")


app = FastAPI(
    title="Bowling RAG Assistant",
    description="RAG-система для боулинг-сообщества. Классифицирует запросы, ищет в базе знаний, генерирует ответы.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router)

# Mount static files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def root():
    """Serve the chat interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
async def api_info():
    """API information endpoint."""
    return {
        "name": "Bowling RAG Assistant",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "ask": "POST /api/ask",
            "ingest": "POST /api/ingest",
            "health": "GET /api/health",
            "config": "GET /api/config"
        }
    }
