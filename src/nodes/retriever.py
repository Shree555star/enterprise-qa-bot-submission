"""Retriever node for the Enterprise Q&A Bot.

This file intentionally implements only retrieval. It does not implement the
router, grader, generator, checker, LangGraph workflow, or Streamlit UI.
"""

from typing import Any, Optional

from src.retrieval.pinecone_client import (
    NAMESPACE_GENERAL,
    RetrievedChunk,
    query_pinecone,
)


def format_retrieved_chunk(chunk: RetrievedChunk) -> dict[str, Any]:
    """Convert a `RetrievedChunk` dataclass into a plain dictionary.

    Plain dictionaries are easy for beginners to print, inspect, and pass
    between future LangGraph nodes. The original dataclass is still useful
    inside the retrieval layer because it documents the fields Pinecone returns.
    """

    return {
        "text": chunk.text,
        "score": chunk.score,
        "namespace": chunk.namespace,
        "source_filename": chunk.source_filename,
        "doc_type": chunk.doc_type,
        "chunk_index": chunk.chunk_index,
        "id": chunk.id,
    }


def retrieve(
    question: str,
    namespace: str = NAMESPACE_GENERAL,
    top_k: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Retrieve the most relevant enterprise document chunks for a question.

    Args:
        question: The user's natural-language question.
        namespace: Search target from the architecture:
            - `hr` searches the `hr` Pinecone namespace.
            - `compliance` searches the `compliance` Pinecone namespace.
            - `technical` searches the `technical` Pinecone namespace.
            - `general` searches all enterprise namespaces and returns the best matches.
        top_k: Maximum number of chunks to return. When omitted, retrieval
            uses the defaults configured in `src.config.settings`.

    Returns:
        A list of dictionaries ordered by relevance, with the most relevant
        chunk first.
    """

    chunks = query_pinecone(question=question, namespace=namespace, top_k=top_k)

    return [format_retrieved_chunk(chunk) for chunk in chunks]


def retriever_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph-style node wrapper around the standalone `retrieve` function.

    This keeps the implementation ready for a future workflow without building
    that workflow now. The function expects the state to contain:
    - `question`: the user's question.
    - `namespace`: optional search target. Defaults to `general`.
    - `top_k`: optional number of chunks. Defaults come from settings.

    It returns a new state dictionary with an added `retrieved_chunks` key.
    """

    question = str(state.get("question", "")).strip()
    namespace = str(state.get("namespace", NAMESPACE_GENERAL)).strip().lower()
    top_k_value = state.get("top_k")
    top_k = int(top_k_value) if top_k_value is not None else None

    retrieved_chunks = retrieve(
        question=question,
        namespace=namespace,
        top_k=top_k,
    )

    # Copy the state instead of changing it in place. This makes the node easier
    # to reason about when it is eventually plugged into a graph.
    return {
        **state,
        "namespace": namespace,
        "retrieved_chunks": retrieved_chunks,
    }
