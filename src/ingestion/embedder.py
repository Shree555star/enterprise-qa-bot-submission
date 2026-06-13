"""Create HuggingFace embeddings for document chunks.

This module uses the required `sentence-transformers/all-MiniLM-L6-v2` model.
That model returns 384-dimensional vectors, which must match the Pinecone index.
"""

from dataclasses import dataclass
from typing import Union

from sentence_transformers import SentenceTransformer

from src.config.settings import EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME
from src.ingestion.chunker import DocumentChunk


@dataclass(frozen=True)
class EmbeddedChunk:
    """A document chunk plus the vector that Pinecone will store."""

    id: str
    values: list[float]
    namespace: str
    metadata: dict[str, Union[str, int]]


def load_embedding_model() -> SentenceTransformer:
    """Load the HuggingFace embedding model required by the architecture."""

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed_chunks(
    chunks: list[DocumentChunk],
    model: SentenceTransformer,
) -> list[EmbeddedChunk]:
    """Turn document chunks into 384-dimensional vectors."""

    if not chunks:
        return []

    texts = [chunk.text for chunk in chunks]

    # normalize_embeddings=True makes cosine/dot-product retrieval more stable.
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embedded_chunks: list[EmbeddedChunk] = []

    for chunk, vector in zip(chunks, vectors):
        values = vector.tolist()
        confirm_embedding_dimension(values)

        embedded_chunks.append(
            EmbeddedChunk(
                id=chunk.id,
                values=values,
                namespace=chunk.namespace,
                metadata={
                    "source_filename": chunk.source_filename,
                    "doc_type": chunk.doc_type,
                    "chunk_text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                },
            )
        )

    return embedded_chunks


def confirm_embedding_dimension(vector: list[float]) -> None:
    """Raise an error if the embedding dimension is not exactly 384."""

    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            "Unexpected embedding dimension. "
            f"Expected {EMBEDDING_DIMENSION}, got {len(vector)}."
        )
