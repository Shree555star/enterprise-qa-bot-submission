"""Split loaded documents into chunks for embedding.

The retriever will eventually search chunks, not whole manuals. Smaller chunks
make it easier for Pinecone to find the exact policy paragraph that matters.
"""

from dataclasses import dataclass
import re

from src.config.settings import CHUNK_OVERLAP, CHUNK_SIZE
from src.ingestion.loader import LoadedDocument


@dataclass(frozen=True)
class DocumentChunk:
    """A searchable piece of a larger source document."""

    id: str
    source_filename: str
    doc_type: str
    namespace: str
    chunk_index: int
    text: str


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Create text chunks while keeping each chunk's metadata attached."""

    chunks: list[DocumentChunk] = []

    for document in documents:
        document_chunks = _split_text(document.text, chunk_size, chunk_overlap)

        for index, chunk_text in enumerate(document_chunks):
            chunks.append(
                DocumentChunk(
                    id=_make_chunk_id(document.source_filename, index),
                    source_filename=document.source_filename,
                    doc_type=document.doc_type,
                    namespace=document.namespace,
                    chunk_index=index,
                    text=chunk_text,
                )
            )

    return chunks


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text by paragraphs first, then fall back to character windows."""

    if chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    # Keep paragraph boundaries where possible so policy sections stay readable.
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_text(paragraph, chunk_size, chunk_overlap))
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a very long paragraph into overlapping character windows."""

    pieces: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        pieces.append(text[start:end].strip())
        start = end - chunk_overlap

    return [piece for piece in pieces if piece]


def _make_chunk_id(source_filename: str, chunk_index: int) -> str:
    """Create a stable Pinecone vector ID for a document chunk."""

    safe_name = source_filename.replace(".txt", "").replace("_", "-")
    return f"{safe_name}-chunk-{chunk_index:04d}"
