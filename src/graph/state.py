"""Shared LangGraph state for the Enterprise Q&A Bot."""

from typing import Any, TypedDict


class RAGState(TypedDict, total=False):
    """State passed between Enterprise RAG workflow nodes."""

    question: str
    doc_type: str
    documents: list[dict[str, Any]]
    generation: str
    grading_result: str
    hallucination_result: str
    retry_count: int
