"""Indexing chunks into Qdrant vector database."""

import uuid
from datetime import datetime

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)

from src.ingestion.chunker import Chunk
from src.core.config import get_settings


class Indexer:
    """Handles embedding generation and Qdrant indexing."""

    def __init__(self):
        self.settings = get_settings()
        self._model = None
        self._client = None

    @property
    def model(self) -> BGEM3FlagModel:
        """Lazy load embedding model."""
        if self._model is None:
            print(f"Loading embedding model: {self.settings.embeddings.model}")
            self._model = BGEM3FlagModel(
                self.settings.embeddings.model,
                use_fp16=False  # CPU doesn't support FP16
            )
        return self._model

    @property
    def client(self) -> QdrantClient:
        """Lazy load Qdrant client."""
        if self._client is None:
            self._client = QdrantClient(
                host=self.settings.qdrant.host,
                port=self.settings.qdrant.port
            )
        return self._client

    def create_collection(self, recreate: bool = False):
        """Create Qdrant collection if it doesn't exist.

        Args:
            recreate: If True, delete existing collection and create new
        """
        collection_name = self.settings.qdrant.collection

        # Check if collection exists
        collections = self.client.get_collections().collections
        exists = any(c.name == collection_name for c in collections)

        if exists and recreate:
            print(f"Deleting existing collection: {collection_name}")
            self.client.delete_collection(collection_name)
            exists = False

        if not exists:
            print(f"Creating collection: {collection_name}")
            # BGE-M3 produces 1024-dimensional dense vectors
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=1024,
                    distance=Distance.COSINE
                )
            )
        else:
            print(f"Collection {collection_name} already exists")

    def index_chunks(self, chunks: list[Chunk], batch_size: int = 32):
        """Generate embeddings and index chunks into Qdrant.

        Args:
            chunks: List of Chunk objects to index
            batch_size: Number of chunks to process at once
        """
        collection_name = self.settings.qdrant.collection

        print(f"Indexing {len(chunks)} chunks into {collection_name}")

        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            # Extract texts for embedding
            texts = [chunk.content for chunk in batch]

            # Generate embeddings using BGE-M3
            # We use dense vectors only for simplicity
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                max_length=self.settings.embeddings.max_length
            )["dense_vecs"]

            # Create points for Qdrant
            points = []
            for j, (chunk, embedding) in enumerate(zip(batch, embeddings)):
                point_id = str(uuid.uuid4())

                points.append(PointStruct(
                    id=point_id,
                    vector=embedding.tolist(),
                    payload={
                        "content": chunk.content,
                        "source": chunk.metadata.get("source", ""),
                        "page": chunk.metadata.get("page", 0),
                        "chunk_id": chunk.metadata.get("chunk_id", 0),
                        "file_type": chunk.metadata.get("file_type", ""),
                        "indexed_at": datetime.utcnow().isoformat()
                    }
                ))

            # Upsert batch to Qdrant
            self.client.upsert(
                collection_name=collection_name,
                points=points
            )

            print(f"Indexed batch {i // batch_size + 1}/{(len(chunks) - 1) // batch_size + 1}")

        print(f"Successfully indexed {len(chunks)} chunks")

    def get_collection_info(self) -> dict:
        """Get information about the collection."""
        collection_name = self.settings.qdrant.collection
        info = self.client.get_collection(collection_name)
        return {
            "name": collection_name,
            "points_count": info.points_count,
            "status": info.status.value
        }
