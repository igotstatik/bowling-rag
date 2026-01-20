"""ARQ background tasks for async processing."""

import os
from pathlib import Path

from arq import cron
from arq.connections import RedisSettings

from src.services.pipeline import RAGPipeline, PipelineResult
from src.ingestion.loader import load_pdf, load_markdown
from src.ingestion.chunker import create_chunks
from src.ingestion.indexer import Indexer


async def process_query(ctx: dict, query: str, use_fallback_llm: bool = False) -> dict:
    """Background task for processing user queries.

    Used for long-running queries that might timeout in HTTP request.

    Args:
        ctx: ARQ context with Redis connection
        query: User's question
        use_fallback_llm: Whether to use fallback LLM

    Returns:
        Dict with pipeline result
    """
    pipeline = RAGPipeline()
    result = await pipeline.process(query=query, use_fallback_llm=use_fallback_llm)

    return {
        "answer": result.answer,
        "intent": result.intent.value,
        "sources": result.sources,
        "confidence": result.confidence,
        "latency_ms": result.latency_ms
    }


async def ingest_document(ctx: dict, file_path: str) -> dict:
    """Background task for document ingestion.

    Args:
        ctx: ARQ context
        file_path: Path to document file

    Returns:
        Dict with ingestion result
    """
    path = Path(file_path)

    if not path.exists():
        return {"status": "error", "message": f"File not found: {file_path}"}

    # Load document
    if path.suffix.lower() == ".pdf":
        documents = load_pdf(path)
    elif path.suffix.lower() in [".md", ".markdown"]:
        documents = load_markdown(path)
    else:
        return {"status": "error", "message": f"Unsupported file type: {path.suffix}"}

    # Create chunks and index
    chunks = create_chunks(documents)
    indexer = Indexer()
    indexer.index_chunks(chunks)

    return {
        "status": "success",
        "chunks_added": len(chunks),
        "document": path.name
    }


async def startup(ctx: dict):
    """ARQ worker startup hook."""
    print("ARQ Worker starting...")
    print("Loading models...")

    # Pre-load models to warm up
    pipeline = RAGPipeline()
    # Touch retriever to load embedding model
    _ = pipeline.retriever.embedding_model

    print("ARQ Worker ready!")


async def shutdown(ctx: dict):
    """ARQ worker shutdown hook."""
    print("ARQ Worker shutting down...")


class WorkerSettings:
    """ARQ Worker settings."""

    # Redis connection
    redis_settings = RedisSettings.from_dsn(
        os.getenv("REDIS_URL", "redis://localhost:6379")
    )

    # Register task functions
    functions = [
        process_query,
        ingest_document,
    ]

    # Startup/shutdown hooks
    on_startup = startup
    on_shutdown = shutdown

    # Worker settings
    max_jobs = 10
    job_timeout = 300  # 5 minutes max per job
    keep_result = 3600  # Keep results for 1 hour
