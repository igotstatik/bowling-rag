#!/usr/bin/env python3
"""CLI script for document ingestion."""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.loader import load_documents
from src.ingestion.chunker import create_chunks
from src.ingestion.indexer import Indexer


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into Qdrant")
    parser.add_argument(
        "--docs-dir",
        type=str,
        default="docs_raw",
        help="Directory containing documents to ingest"
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate collection (delete existing data)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation"
    )

    args = parser.parse_args()

    # Resolve docs directory
    docs_dir = Path(args.docs_dir)
    if not docs_dir.is_absolute():
        docs_dir = Path(__file__).parent.parent / docs_dir

    if not docs_dir.exists():
        print(f"Error: Directory {docs_dir} does not exist")
        sys.exit(1)

    print(f"=== Bowling RAG Ingestion ===")
    print(f"Documents directory: {docs_dir}")
    print()

    # Step 1: Load documents
    print("Step 1: Loading documents...")
    documents = load_documents(docs_dir)

    if not documents:
        print("No documents found!")
        sys.exit(1)

    print()

    # Step 2: Create chunks
    print("Step 2: Creating chunks...")
    chunks = create_chunks(documents)
    print()

    # Step 3: Index into Qdrant
    print("Step 3: Indexing into Qdrant...")
    indexer = Indexer()
    indexer.create_collection(recreate=args.recreate)
    indexer.index_chunks(chunks, batch_size=args.batch_size)
    print()

    # Show collection info
    print("=== Collection Info ===")
    info = indexer.get_collection_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    print()
    print("Done!")


if __name__ == "__main__":
    main()
