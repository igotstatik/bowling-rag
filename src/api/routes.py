"""API routes for Bowling RAG Assistant."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from qdrant_client.http.exceptions import UnexpectedResponse

from src.models.schemas import (
    QueryRequest,
    QueryResponse,
    IngestRequest,
    IngestResponse,
    HealthResponse,
    ConfigResponse,
    SourceInfo,
)
from src.services.pipeline import RAGPipeline
from src.ingestion.loader import load_pdf, load_markdown
from src.ingestion.chunker import create_chunks
from src.ingestion.indexer import Indexer
from src.core.config import get_settings


router = APIRouter(prefix="/api")

# Lazy-loaded components
_pipeline: RAGPipeline | None = None
_indexer: Indexer | None = None


def get_pipeline() -> RAGPipeline:
    """Get or create RAG pipeline instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


def get_indexer() -> Indexer:
    """Get or create Indexer instance."""
    global _indexer
    if _indexer is None:
        _indexer = Indexer()
    return _indexer


@router.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest) -> QueryResponse:
    """Process a user question through the RAG pipeline.

    Args:
        request: Query request with user's question

    Returns:
        Response with answer, intent, sources, and metrics
    """
    pipeline = get_pipeline()

    result = await pipeline.process(
        query=request.query,
        use_fallback_llm=request.use_fallback_llm
    )

    return QueryResponse(
        answer=result.answer,
        intent=result.intent.value,
        sources=[
            SourceInfo(
                document=s["document"],
                page=s["page"],
                chunk=s["chunk"],
                score=s["score"]
            )
            for s in result.sources
        ],
        confidence=result.confidence,
        latency_ms=result.latency_ms
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(request: IngestRequest) -> IngestResponse:
    """Ingest a new document into the knowledge base.

    Args:
        request: Ingest request with file path

    Returns:
        Response with ingestion status
    """
    file_path = Path(request.file_path)

    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")

    # Load document based on extension
    if file_path.suffix.lower() == ".pdf":
        documents = load_pdf(file_path)
    elif file_path.suffix.lower() in [".md", ".markdown"]:
        documents = load_markdown(file_path)
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_path.suffix}"
        )

    # Create chunks
    chunks = create_chunks(documents)

    # Index chunks
    indexer = get_indexer()
    indexer.index_chunks(chunks)

    return IngestResponse(
        status="success",
        chunks_added=len(chunks),
        document=file_path.name
    )


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check service health and component status."""
    settings = get_settings()
    qdrant_status = "unknown"
    models_loaded = False

    try:
        indexer = get_indexer()
        # Try to get collection info
        info = indexer.get_collection_info()
        qdrant_status = "connected"
        models_loaded = True
    except UnexpectedResponse:
        qdrant_status = "collection_not_found"
    except Exception as e:
        qdrant_status = f"error: {str(e)}"

    return HealthResponse(
        status="healthy" if qdrant_status == "connected" else "degraded",
        qdrant=qdrant_status,
        models_loaded=models_loaded
    )


@router.get("/config", response_model=ConfigResponse)
async def get_config() -> ConfigResponse:
    """Get current configuration (for debugging)."""
    settings = get_settings()

    return ConfigResponse(
        llm_model=settings.llm.model,
        embeddings_model=settings.embeddings.model,
        reranker_model=settings.reranker.model,
        qdrant_collection=settings.qdrant.collection,
        chunk_size=settings.chunking.chunk_size,
        chunk_overlap=settings.chunking.chunk_overlap
    )
