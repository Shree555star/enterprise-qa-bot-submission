"""Pinecone upload and search helpers.

The ingestion pipeline uses this module to upload vectors. The retriever node
uses the search helpers below to find the document chunks most relevant to a
user's question.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Optional

from pinecone import Pinecone

from src.config.settings import (
    EMBEDDING_DIMENSION,
    NAMESPACE_COMPLIANCE,
    NAMESPACE_HR,
    NAMESPACE_TECHNICAL,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    TOP_K_GENERAL,
    TOP_K_PER_NAMESPACE,
)
from src.ingestion.embedder import (
    EmbeddedChunk,
    confirm_embedding_dimension,
    load_embedding_model,
)


# `general` is not a Pinecone namespace. It means "search every enterprise
# namespace that currently contains documents for this first retrieval pass."
NAMESPACE_GENERAL = "general"

# Keep the allowed options in one place so beginner readers can quickly see the
# routing contract the retriever expects.
SUPPORTED_RETRIEVAL_NAMESPACES = {
    NAMESPACE_HR,
    NAMESPACE_COMPLIANCE,
    NAMESPACE_TECHNICAL,
    NAMESPACE_GENERAL,
}


@dataclass(frozen=True)
class RetrievedChunk:
    """One chunk returned from Pinecone search.

    Attributes:
        text: The actual document text that can later be passed to an answer
            generator.
        score: Pinecone's similarity score. Higher means the chunk is a closer
            semantic match to the question.
        namespace: The Pinecone namespace where the chunk was found.
        source_filename: The original file name from the `data/` folder.
        doc_type: A friendly document category saved during ingestion.
        chunk_index: The chunk's position inside the source document.
        id: The vector id stored in Pinecone.
    """

    text: str
    score: float
    namespace: str
    source_filename: str
    doc_type: str
    chunk_index: int
    id: str


def _read_response_field(value, field_name: str, default):
    """Read a field from either a dict-like or object-like Pinecone response."""

    if isinstance(value, dict):
        return value.get(field_name, default)

    return getattr(value, field_name, default)


def get_pinecone_index():
    """Connect to the required Pinecone index."""

    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is missing. Add it to your .env or shell.")

    pinecone = Pinecone(api_key=PINECONE_API_KEY)

    if PINECONE_INDEX_NAME not in pinecone.list_indexes().names():
        raise ValueError(
            f"Pinecone index '{PINECONE_INDEX_NAME}' was not found. "
            "Create it before running ingestion."
        )

    index_description = pinecone.describe_index(PINECONE_INDEX_NAME)
    index_dimension = getattr(index_description, "dimension", None)

    if index_dimension != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Pinecone index '{PINECONE_INDEX_NAME}' has dimension "
            f"{index_dimension}; expected {EMBEDDING_DIMENSION}."
        )

    return pinecone.Index(PINECONE_INDEX_NAME)


def upsert_embedded_chunks(
    embedded_chunks: Iterable[EmbeddedChunk],
    batch_size: int = 100,
) -> dict[str, int]:
    """Upload embedded chunks to Pinecone, grouped by namespace."""

    index = get_pinecone_index()
    chunks_by_namespace: dict[str, list[EmbeddedChunk]] = defaultdict(list)

    for chunk in embedded_chunks:
        chunks_by_namespace[chunk.namespace].append(chunk)

    uploaded_counts: dict[str, int] = {}

    for namespace, namespace_chunks in chunks_by_namespace.items():
        uploaded_counts[namespace] = 0

        for start in range(0, len(namespace_chunks), batch_size):
            batch = namespace_chunks[start : start + batch_size]
            vectors = [
                {
                    "id": chunk.id,
                    "values": chunk.values,
                    "metadata": chunk.metadata,
                }
                for chunk in batch
            ]

            index.upsert(vectors=vectors, namespace=namespace)
            uploaded_counts[namespace] += len(vectors)

    return uploaded_counts


def embed_question(question: str) -> list[float]:
    """Turn a user question into the same vector format used for documents.

    Pinecone can only compare vectors with vectors. Because ingestion embedded
    document chunks with `sentence-transformers/all-MiniLM-L6-v2`, retrieval
    must embed the question with that exact same model.
    """

    clean_question = question.strip()

    if not clean_question:
        raise ValueError("Question is empty. Provide a question before retrieval.")

    model = load_embedding_model()

    # normalize_embeddings=True matches ingestion. This helps cosine/dot-product
    # search behave consistently between stored chunks and new questions.
    vector = model.encode(clean_question, normalize_embeddings=True)
    values = vector.tolist()
    confirm_embedding_dimension(values)

    return values


def namespaces_for_retrieval(namespace: str) -> list[str]:
    """Convert the requested retrieval target into Pinecone namespaces.

    Namespace behavior required by the architecture:
    - `hr` searches only the `hr` namespace.
    - `compliance` searches only the `compliance` namespace.
    - `technical` searches only the `technical` namespace.
    - `general` searches every enterprise namespace and merges the best results.
    """

    clean_namespace = namespace.strip().lower()

    if clean_namespace == NAMESPACE_GENERAL:
        return [NAMESPACE_HR, NAMESPACE_COMPLIANCE, NAMESPACE_TECHNICAL]

    if clean_namespace in {NAMESPACE_HR, NAMESPACE_COMPLIANCE, NAMESPACE_TECHNICAL}:
        return [clean_namespace]

    allowed_namespaces = ", ".join(sorted(SUPPORTED_RETRIEVAL_NAMESPACES))
    raise ValueError(
        f"Unsupported namespace '{namespace}'. Use one of: {allowed_namespaces}."
    )


def default_top_k_for_namespace(namespace: str) -> int:
    """Pick the configured default result count for a retrieval namespace.

    `general` searches across multiple namespaces, so it uses its own smaller
    default. Direct namespace searches use the per-namespace default.
    """

    clean_namespace = namespace.strip().lower()

    if clean_namespace == NAMESPACE_GENERAL:
        return TOP_K_GENERAL

    # Reuse validation from the namespace resolver so unsupported values fail
    # with the same helpful error message everywhere in retrieval code.
    namespaces_for_retrieval(clean_namespace)

    return TOP_K_PER_NAMESPACE


def query_pinecone(
    question: str,
    namespace: str = NAMESPACE_GENERAL,
    top_k: Optional[int] = None,
) -> list[RetrievedChunk]:
    """Search Pinecone for chunks that best match a user question.

    Args:
        question: The user's natural-language question.
        namespace: `hr`, `compliance`, `technical`, or `general`.
        top_k: Maximum number of chunks to return after sorting by score. When
            omitted, `general` uses TOP_K_GENERAL and direct namespace searches
            use TOP_K_PER_NAMESPACE.

    Returns:
        A list of `RetrievedChunk` objects ordered from most relevant to least
        relevant.
    """

    resolved_top_k = (
        default_top_k_for_namespace(namespace) if top_k is None else top_k
    )

    if resolved_top_k < 1:
        raise ValueError("top_k must be at least 1.")

    index = get_pinecone_index()
    query_vector = embed_question(question)
    search_namespaces = namespaces_for_retrieval(namespace)
    retrieved_chunks: list[RetrievedChunk] = []

    for search_namespace in search_namespaces:
        # include_metadata=True is important because the chunk text lives in
        # metadata as `chunk_text`; Pinecone vector values alone are not useful
        # to a human or a generator.
        response = index.query(
            vector=query_vector,
            namespace=search_namespace,
            top_k=resolved_top_k,
            include_metadata=True,
        )

        matches = _read_response_field(response, "matches", [])

        for match in matches:
            metadata = _read_response_field(match, "metadata", {}) or {}

            retrieved_chunks.append(
                RetrievedChunk(
                    text=str(metadata.get("chunk_text", "")),
                    score=float(_read_response_field(match, "score", 0.0)),
                    namespace=search_namespace,
                    source_filename=str(metadata.get("source_filename", "")),
                    doc_type=str(metadata.get("doc_type", "")),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    id=str(_read_response_field(match, "id", "")),
                )
            )

    # When `general` searches multiple namespaces, each namespace returns its own
    # best matches. Sort all matches together, then keep only the overall top_k.
    retrieved_chunks.sort(key=lambda chunk: chunk.score, reverse=True)

    return retrieved_chunks[:resolved_top_k]
