"""Relevance grader node for the Enterprise Q&A Bot.

This file intentionally implements only relevance grading. It does not
implement the checker, LangGraph workflow, or Streamlit UI.
"""

import json
import os
from typing import Any, Optional

from groq import Groq

from src.config.settings import _load_local_env_file


GRADING_RELEVANT = "relevant"
GRADING_NOT_RELEVANT = "not_relevant"

GRADER_SYSTEM_PROMPT = """
You are the Enterprise Q&A Bot relevance grader.

Evaluate whether the retrieved Pinecone document chunk is relevant to the user question.
The chunk is relevant when it contains information that can help answer the question.

Return only one JSON object, with no markdown and no extra text:
{"score": "yes"} if the chunk is relevant.
{"score": "no"} if the chunk is not relevant.
""".strip()


def _get_groq_client() -> Groq:
    """Create a Groq client using `GROQ_API_KEY` from the environment."""

    _load_local_env_file()
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env or shell.")

    return Groq(api_key=api_key)


def _get_groq_model() -> str:
    """Read the required Groq model name from `GROQ_MODEL`."""

    _load_local_env_file()
    model = os.getenv("GROQ_MODEL", "").strip()

    if not model:
        raise ValueError("GROQ_MODEL is missing. Add it to your .env or shell.")

    return model


def build_grader_messages(question: str, chunk_text: str) -> list[dict[str, str]]:
    """Build the Groq chat messages for one relevance grading decision."""

    user_prompt = f"""
Question:
{question}

Retrieved chunk:
{chunk_text}
""".strip()

    return [
        {"role": "system", "content": GRADER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def parse_grader_score(model_output: str) -> Optional[str]:
    """Parse Groq JSON output into yes/no, or None when parsing fails."""

    try:
        parsed_output = json.loads(model_output)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed_output, dict):
        return None

    score = parsed_output.get("score")

    if score in {"yes", "no"}:
        return score

    return None


def grade_chunk(
    question: str,
    retrieved_chunk: dict[str, Any],
    client: Optional[Groq] = None,
    model: Optional[str] = None,
) -> bool:
    """Return True when a chunk should be kept after relevance grading.

    If Groq returns malformed or unexpected JSON, this fails open by keeping the
    chunk instead of risking accidental context loss.
    """

    chunk_text = str(retrieved_chunk.get("text", "")).strip()

    if not chunk_text:
        return False

    groq_client = client or _get_groq_client()
    groq_model = model or _get_groq_model()
    messages = build_grader_messages(question=question, chunk_text=chunk_text)

    response = groq_client.chat.completions.create(
        model=groq_model,
        messages=messages,
        temperature=0,
    )

    model_output = response.choices[0].message.content or ""
    score = parse_grader_score(model_output.strip())

    if score is None:
        return True

    return score == "yes"


def grade_retrieved_chunks(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Grade each retrieved chunk and keep chunks scored relevant."""

    clean_question = question.strip()

    if not clean_question:
        raise ValueError("Question is empty. Provide a question before grading.")

    client = _get_groq_client()
    model = _get_groq_model()
    kept_chunks: list[dict[str, Any]] = []

    for chunk in retrieved_chunks:
        if grade_chunk(clean_question, chunk, client=client, model=model):
            kept_chunks.append(chunk)

    grading_result = GRADING_RELEVANT if kept_chunks else GRADING_NOT_RELEVANT

    return {
        "retrieved_chunks": kept_chunks,
        "grading_result": grading_result,
    }


def grader_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph-style node wrapper around `grade_retrieved_chunks`.

    Expected state keys:
    - `question`: the user's original question.
    - `retrieved_chunks`: chunks returned by the retriever.

    Returns a copied state dictionary with filtered `retrieved_chunks` and a
    `grading_result` value.
    """

    question = str(state.get("question", "")).strip()
    retrieved_chunks = state.get("retrieved_chunks", [])

    if not isinstance(retrieved_chunks, list):
        raise ValueError("retrieved_chunks must be a list of retrieval results.")

    grading = grade_retrieved_chunks(
        question=question,
        retrieved_chunks=retrieved_chunks,
    )

    return {
        **state,
        **grading,
    }
