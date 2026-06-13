"""LangGraph workflow for the Enterprise Q&A Bot."""

from typing import Literal

try:
    from langgraph.graph import END, StateGraph
except ModuleNotFoundError:
    END = "__end__"
    StateGraph = None

from src.graph.state import RAGState
from src.nodes.checker import (
    HALLUCINATION_GROUNDED,
    HALLUCINATION_NOT_GROUNDED,
    check_hallucination,
)
from src.nodes.generator import generate_answer
from src.nodes.grader import (
    GRADING_NOT_RELEVANT,
    GRADING_RELEVANT,
    grade_retrieved_chunks,
)
from src.nodes.retriever import retrieve
from src.nodes.router import NAMESPACE_GENERAL, route_question


MAX_RETRIES = 2


def router_node(state: RAGState) -> RAGState:
    """Route the question to one document namespace."""

    question = state["question"].strip()

    return {
        **state,
        "question": question,
        "doc_type": route_question(question),
        "retry_count": int(state.get("retry_count", 0)),
    }


def retriever_node(state: RAGState) -> RAGState:
    """Retrieve chunks from the routed namespace."""

    question = state["question"]
    doc_type = state.get("doc_type", NAMESPACE_GENERAL)

    return {
        **state,
        "documents": retrieve(question, namespace=doc_type),
    }


def retry_retrieve_node(state: RAGState) -> RAGState:
    """Retry retrieval across all namespaces."""

    retry_count = int(state.get("retry_count", 0)) + 1
    question = state["question"]

    return {
        **state,
        "doc_type": NAMESPACE_GENERAL,
        "documents": retrieve(question, namespace=NAMESPACE_GENERAL),
        "retry_count": retry_count,
    }


def grader_node(state: RAGState) -> RAGState:
    """Grade retrieved chunks and keep only relevant documents."""

    grading = grade_retrieved_chunks(
        question=state["question"],
        retrieved_chunks=state.get("documents", []),
    )

    return {
        **state,
        "documents": grading["retrieved_chunks"],
        "grading_result": grading["grading_result"],
    }


def generator_node(state: RAGState) -> RAGState:
    """Generate an answer from the current document set."""

    generation = generate_answer(
        question=state["question"],
        retrieved_chunks=state.get("documents", []),
    )

    return {
        **state,
        "generation": generation,
    }


def checker_node(state: RAGState) -> RAGState:
    """Check whether the generated answer is grounded in the documents."""

    checker_result = check_hallucination(
        question=state["question"],
        generated_answer=state.get("generation", ""),
        retrieved_chunks=state.get("documents", []),
        retry_count=int(state.get("retry_count", 0)),
    )

    return {
        **state,
        "hallucination_result": checker_result["hallucination_result"],
    }


def retry_generate_node(state: RAGState) -> RAGState:
    """Increment retry count before regenerating an ungrounded answer."""

    return {
        **state,
        "retry_count": int(state.get("retry_count", 0)) + 1,
    }


def route_after_grading(
    state: RAGState,
) -> Literal["generator", "retry_retrieve", "__end__"]:
    """Choose the next step after relevance grading."""

    if state.get("grading_result") == GRADING_RELEVANT:
        return "generator"

    if (
        state.get("grading_result") == GRADING_NOT_RELEVANT
        and int(state.get("retry_count", 0)) < MAX_RETRIES
    ):
        return "retry_retrieve"

    if state.get("grading_result") == GRADING_NOT_RELEVANT:
        return "generator"

    return END


def route_after_checking(state: RAGState) -> Literal["retry_generate", "__end__"]:
    """Choose the next step after hallucination checking."""

    if state.get("hallucination_result") == HALLUCINATION_GROUNDED:
        return END

    if (
        state.get("hallucination_result") == HALLUCINATION_NOT_GROUNDED
        and int(state.get("retry_count", 0)) < MAX_RETRIES
    ):
        return "retry_generate"

    return END


def build_workflow():
    """Build and compile the Enterprise RAG LangGraph workflow."""

    if StateGraph is None:
        raise ModuleNotFoundError(
            "LangGraph is not installed. Install it with `pip install langgraph` "
            "before running the workflow."
        )

    workflow = StateGraph(RAGState)

    workflow.add_node("router", router_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("retry_retrieve", retry_retrieve_node)
    workflow.add_node("grader", grader_node)
    workflow.add_node("generator", generator_node)
    workflow.add_node("retry_generate", retry_generate_node)
    workflow.add_node("checker", checker_node)

    workflow.set_entry_point("router")
    workflow.add_edge("router", "retriever")
    workflow.add_edge("retriever", "grader")
    workflow.add_conditional_edges(
        "grader",
        route_after_grading,
        {
            "generator": "generator",
            "retry_retrieve": "retry_retrieve",
            END: END,
        },
    )
    workflow.add_edge("retry_retrieve", "grader")
    workflow.add_edge("generator", "checker")
    workflow.add_conditional_edges(
        "checker",
        route_after_checking,
        {
            "retry_generate": "retry_generate",
            END: END,
        },
    )
    workflow.add_edge("retry_generate", "generator")

    return workflow.compile()


def run_rag(question: str) -> dict:
    """Run the compiled Enterprise RAG workflow for one question."""

    clean_question = question.strip()

    if not clean_question:
        raise ValueError("Question is empty. Provide a question before running RAG.")

    app = build_workflow()
    initial_state: RAGState = {
        "question": clean_question,
        "doc_type": NAMESPACE_GENERAL,
        "documents": [],
        "generation": "",
        "grading_result": "",
        "hallucination_result": "",
        "retry_count": 0,
    }

    return dict(app.invoke(initial_state))
