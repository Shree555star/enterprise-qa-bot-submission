"""Simple end-to-end RAG pipeline without LangGraph.

This module intentionally avoids grader, checker, LangGraph StateGraph, and
Streamlit UI wiring. It provides a small callable pipeline for terminal tests.
"""

from typing import Any

from src.nodes.generator import generate_answer
from src.nodes.retriever import retrieve
from src.nodes.router import route_question


def source_chunk_metadata(retrieved_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return source metadata for retrieved chunks without the chunk text."""

    metadata: list[dict[str, Any]] = []

    for chunk in retrieved_chunks:
        metadata.append(
            {
                "score": chunk.get("score"),
                "namespace": chunk.get("namespace"),
                "source_filename": chunk.get("source_filename"),
                "doc_type": chunk.get("doc_type"),
                "chunk_index": chunk.get("chunk_index"),
                "id": chunk.get("id"),
            }
        )

    return metadata


def run_simple_rag(question: str) -> dict[str, Any]:
    """Run router, retriever, and generator for one user question."""

    clean_question = question.strip()

    if not clean_question:
        raise ValueError("Question is empty. Provide a question before running RAG.")

    routed_namespace = route_question(clean_question)
    retrieved_chunks = retrieve(clean_question, namespace=routed_namespace)
    answer = generate_answer(clean_question, retrieved_chunks)

    return {
        "question": clean_question,
        "routed_namespace": routed_namespace,
        "answer": answer,
        "source_chunks_metadata": source_chunk_metadata(retrieved_chunks),
    }
