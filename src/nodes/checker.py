"""Hallucination checker node for the Enterprise Q&A Bot.

This file intentionally implements only hallucination checking. It does not
implement the LangGraph workflow or Streamlit UI.
"""

import json
import os
from typing import Any, Optional

from groq import Groq

from src.config.settings import _load_local_env_file


MAX_RETRIES = 2
HALLUCINATION_GROUNDED = "grounded"
HALLUCINATION_NOT_GROUNDED = "not_grounded"

CHECKER_SYSTEM_PROMPT = """
You are the Enterprise Q&A Bot hallucination checker.

Review the generated draft answer.
Check that the answer is grounded in the retrieved enterprise context.
Identify unsupported, missing, or unsafe answer content.

Return only one JSON object, with no markdown and no extra text:
{"score": "yes"} if the answer is grounded in the retrieved context.
{"score": "no"} if the answer is not grounded in the retrieved context.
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


def format_checker_context(retrieved_chunks: list[dict[str, Any]]) -> str:
    """Turn retrieved chunks into plain context text for hallucination checking."""

    context_blocks: list[str] = []

    for chunk in retrieved_chunks:
        chunk_text = str(chunk.get("text", "")).strip()

        if chunk_text:
            context_blocks.append(chunk_text)

    return "\n\n---\n\n".join(context_blocks)


def build_checker_messages(
    question: str,
    generated_answer: str,
    context: str,
) -> list[dict[str, str]]:
    """Build the Groq chat messages for hallucination checking."""

    user_prompt = f"""
Question:
{question}

Generated answer:
{generated_answer}

Retrieved context:
{context}
""".strip()

    return [
        {"role": "system", "content": CHECKER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def parse_checker_score(model_output: str) -> Optional[str]:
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


def check_hallucination(
    question: str,
    generated_answer: str,
    retrieved_chunks: list[dict[str, Any]],
    retry_count: int = 0,
) -> dict[str, str]:
    """Check whether a generated answer is grounded in retrieved context."""

    clean_question = question.strip()
    clean_answer = generated_answer.strip()

    if not clean_question:
        raise ValueError("Question is empty. Provide a question before checking.")

    if retry_count >= MAX_RETRIES:
        return {"hallucination_result": HALLUCINATION_GROUNDED}

    context = format_checker_context(retrieved_chunks)

    if not context:
        return {"hallucination_result": HALLUCINATION_GROUNDED}

    client = _get_groq_client()
    model = _get_groq_model()
    messages = build_checker_messages(
        question=clean_question,
        generated_answer=clean_answer,
        context=context,
    )

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
    )

    model_output = response.choices[0].message.content or ""
    score = parse_checker_score(model_output.strip())

    if score == "yes":
        hallucination_result = HALLUCINATION_GROUNDED
    else:
        hallucination_result = HALLUCINATION_NOT_GROUNDED

    return {"hallucination_result": hallucination_result}


def checker_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph-style node wrapper around `check_hallucination`.

    Expected state keys:
    - `question`: the user's original question.
    - `generated_answer`: answer produced by the generator.
    - `retrieved_chunks`: chunks kept after retrieval/grading.
    - `retry_count`: number of generation retries attempted so far.

    Returns a copied state dictionary with `hallucination_result`.
    """

    question = str(state.get("question", "")).strip()
    generated_answer = str(state.get("generated_answer", "")).strip()
    retrieved_chunks = state.get("retrieved_chunks", [])
    retry_count = int(state.get("retry_count", 0))

    if not isinstance(retrieved_chunks, list):
        raise ValueError("retrieved_chunks must be a list of retrieval results.")

    checker_result = check_hallucination(
        question=question,
        generated_answer=generated_answer,
        retrieved_chunks=retrieved_chunks,
        retry_count=retry_count,
    )

    return {
        **state,
        **checker_result,
    }
