"""Text chunking for document processing."""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.loader import Document
from src.core.config import get_settings


@dataclass
class Chunk:
    """Represents a text chunk."""
    content: str
    metadata: dict


def create_chunks(documents: list[Document]) -> list[Chunk]:
    """Split documents into chunks.

    Args:
        documents: List of Document objects

    Returns:
        List of Chunk objects
    """
    settings = get_settings()

    # Use LangChain's RecursiveCharacterTextSplitter
    # It tries to split on paragraphs, then sentences, then words
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunking.chunk_size,
        chunk_overlap=settings.chunking.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []
    chunk_id = 0

    for doc in documents:
        # Split document content
        texts = splitter.split_text(doc.content)

        for i, text in enumerate(texts):
            if text.strip():  # Skip empty chunks
                chunks.append(Chunk(
                    content=text,
                    metadata={
                        **doc.metadata,
                        "chunk_id": chunk_id,
                        "chunk_index": i,
                        "total_chunks_in_page": len(texts)
                    }
                ))
                chunk_id += 1

    print(f"Created {len(chunks)} chunks from {len(documents)} document pages")
    return chunks
