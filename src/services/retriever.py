"""Retrieval service with Qdrant and reranking."""

from dataclasses import dataclass

from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import CrossEncoder
from qdrant_client import QdrantClient

from src.core.config import get_settings


@dataclass
class RetrievedChunk:
    """Represents a retrieved document chunk."""
    content: str
    source: str
    page: int
    score: float
    rerank_score: float = 0.0


class Retriever:
    """Handles semantic search and reranking."""

    def __init__(self):
        self.settings = get_settings()
        self._embedding_model = None
        self._reranker = None
        self._client = None

    @property
    def embedding_model(self) -> BGEM3FlagModel:
        """Lazy load embedding model."""
        if self._embedding_model is None:
            print(f"Loading embedding model: {self.settings.embeddings.model}")
            self._embedding_model = BGEM3FlagModel(
                self.settings.embeddings.model,
                use_fp16=False
            )
        return self._embedding_model

    @property
    def reranker(self) -> CrossEncoder:
        """Lazy load reranker model."""
        if self._reranker is None:
            print(f"Loading reranker: {self.settings.reranker.model}")
            self._reranker = CrossEncoder(self.settings.reranker.model)
        return self._reranker

    @property
    def client(self) -> QdrantClient:
        """Lazy load Qdrant client."""
        if self._client is None:
            self._client = QdrantClient(
                host=self.settings.qdrant.host,
                port=self.settings.qdrant.port
            )
        return self._client

    def retrieve(self, query: str, top_k: int = None) -> list[RetrievedChunk]:
        """Retrieve relevant chunks for a query.

        Args:
            query: User's question
            top_k: Number of chunks to retrieve (default from config)

        Returns:
            List of RetrievedChunk objects sorted by relevance
        """
        if top_k is None:
            top_k = self.settings.retrieval.top_k

        # Generate query embedding
        query_embedding = self.embedding_model.encode(
            [query],
            max_length=self.settings.embeddings.max_length
        )["dense_vecs"][0]

        # Search in Qdrant
        results = self.client.query_points(
            collection_name=self.settings.qdrant.collection,
            query=query_embedding.tolist(),
            limit=top_k
        ).points

        # Convert to RetrievedChunk objects
        chunks = []
        for result in results:
            chunks.append(RetrievedChunk(
                content=result.payload.get("content", ""),
                source=result.payload.get("source", ""),
                page=result.payload.get("page", 0),
                score=result.score
            ))

        return chunks

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int = None) -> list[RetrievedChunk]:
        """Rerank chunks using cross-encoder.

        Args:
            query: User's question
            chunks: List of retrieved chunks
            top_k: Number of top chunks to return (default from config)

        Returns:
            Reranked list of chunks
        """
        if top_k is None:
            top_k = self.settings.reranker.top_k

        if not chunks:
            return []

        # Prepare pairs for reranking
        pairs = [(query, chunk.content) for chunk in chunks]

        # Get rerank scores
        scores = self.reranker.predict(pairs)

        # Update chunks with rerank scores
        for chunk, score in zip(chunks, scores):
            chunk.rerank_score = float(score)

        # Sort by rerank score and return top_k
        chunks.sort(key=lambda x: x.rerank_score, reverse=True)
        return chunks[:top_k]

    def retrieve_and_rerank(self, query: str) -> list[RetrievedChunk]:
        """Full retrieval pipeline: search + rerank.

        Args:
            query: User's question

        Returns:
            Top reranked chunks
        """
        # First stage: retrieve more candidates
        chunks = self.retrieve(query)

        # Second stage: rerank to get best matches
        reranked = self.rerank(query, chunks)

        return reranked
