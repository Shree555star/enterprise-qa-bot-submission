"""Generator node for the Enterprise Q&A Bot.

This file intentionally implements only answer generation. It does not
implement the router, grader, checker, LangGraph workflow, or Streamlit UI.
"""

import os
from typing import Any

from groq import Groq

from src.config.settings import _load_local_env_file


# This exact text is used both in the prompt and in local validation. Keeping it
# in one constant prevents small spelling differences from confusing tests or
# future workflow nodes.
FALLBACK_MESSAGE = (
    "I couldn't find a definitive answer in the knowledge base. The question "
    "may be out of scope or not covered in the available documents."
)


def _get_groq_client() -> Groq:
    """Create a Groq client using `GROQ_API_KEY` from the environment.

    The settings module already knows how to load the project's local `.env`
    file. Calling that helper here keeps this node beginner-friendly: users can
    put `GROQ_API_KEY=...` in `.env` and run a terminal test without exporting
    variables manually.
    """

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


def format_context(retrieved_chunks: list[dict[str, Any]]) -> str:
    """Turn retrieved chunks into plain context text for the model.

    The retriever returns helpful metadata such as filenames and vector ids, but
    the generator prompt says not to mention filenames. To reduce that risk, the
    prompt receives only the chunk text and not the metadata.
    """

    context_blocks: list[str] = []

    for chunk in retrieved_chunks:
        chunk_text = str(chunk.get("text", "")).strip()

        if chunk_text:
            context_blocks.append(chunk_text)

    return "\n\n---\n\n".join(context_blocks)


def build_generator_messages(question: str, context: str) -> list[dict[str, str]]:
    """Build the Groq chat messages for grounded answer generation."""

    system_prompt = f"""
You are the Enterprise Q&A Bot generator.

Follow these rules exactly:
- Answer only from the provided context.
- Do not use prior knowledge.
- If the context is insufficient, return exactly: {FALLBACK_MESSAGE}
- Do not mention filenames.
- Keep the answer concise and directly useful.
""".strip()

    user_prompt = f"""
Question:
{question}

Context:
{context}
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def generate_answer(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> str:
    """Generate an answer from retrieved chunks using Groq.

    Args:
        question: The user's original question.
        retrieved_chunks: Chunks returned by the retriever. Each chunk should
            include a `text` field.

    Returns:
        A final answer string. If there is no usable context, this function
        returns the fallback message without calling Groq.
    """

    clean_question = question.strip()

    if not clean_question:
        raise ValueError("Question is empty. Provide a question before generation.")

    context = format_context(retrieved_chunks)

    # If retrieval found no usable text, there is nothing to ground the answer
    # in, so calling the model would only invite guessing.
    if not context:
        return FALLBACK_MESSAGE

    client = _get_groq_client()
    model = _get_groq_model()
    messages = build_generator_messages(question=clean_question, context=context)

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
    )

    answer = response.choices[0].message.content.strip()

    return answer or FALLBACK_MESSAGE


def generator_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph-style node wrapper around `generate_answer`.

    This keeps the generator ready for a future workflow without building that
    workflow now. Expected state keys:
    - `question`: the user's original question.
    - `retrieved_chunks`: the context chunks returned by the retriever.

    It returns a copied state dictionary with a new `generated_answer` key.
    """

    question = str(state.get("question", "")).strip()
    retrieved_chunks = state.get("retrieved_chunks", [])

    if not isinstance(retrieved_chunks, list):
        raise ValueError("retrieved_chunks must be a list of retrieval results.")

    generated_answer = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
    )

    # Copy the state instead of mutating it. That makes the node easier to test
    # and safer to plug into a graph later.
    return {
        **state,
        "generated_answer": generated_answer,
    }
