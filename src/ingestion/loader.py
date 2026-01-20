"""Document loaders for PDF and Markdown files."""

from pathlib import Path
from dataclasses import dataclass

import fitz  # PyMuPDF


@dataclass
class Document:
    """Represents a loaded document."""
    content: str
    metadata: dict


def load_pdf(file_path: Path) -> list[Document]:
    """Load PDF file and extract text page by page.

    Args:
        file_path: Path to PDF file

    Returns:
        List of Document objects, one per page
    """
    documents = []

    with fitz.open(file_path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text")

            if text.strip():  # Skip empty pages
                documents.append(Document(
                    content=text,
                    metadata={
                        "source": file_path.name,
                        "page": page_num,
                        "total_pages": len(pdf),
                        "file_type": "pdf"
                    }
                ))

    return documents


def load_markdown(file_path: Path) -> list[Document]:
    """Load Markdown file.

    Args:
        file_path: Path to Markdown file

    Returns:
        List with single Document object
    """
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    return [Document(
        content=content,
        metadata={
            "source": file_path.name,
            "page": 1,
            "total_pages": 1,
            "file_type": "markdown"
        }
    )]


def load_documents(directory: Path) -> list[Document]:
    """Load all supported documents from directory.

    Args:
        directory: Path to directory with documents

    Returns:
        List of all loaded Document objects
    """
    documents = []

    # Load PDFs
    for pdf_path in directory.glob("*.pdf"):
        print(f"Loading PDF: {pdf_path.name}")
        documents.extend(load_pdf(pdf_path))

    # Load Markdown files
    for md_path in directory.glob("*.md"):
        print(f"Loading Markdown: {md_path.name}")
        documents.extend(load_markdown(md_path))

    print(f"Loaded {len(documents)} document pages total")
    return documents
