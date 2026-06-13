"""Router node for the Enterprise Q&A Bot.

This file intentionally implements only routing. It does not implement the
grader, checker, LangGraph workflow, or Streamlit UI.
"""

import os
from typing import Any

from groq import Groq

from src.config.settings import (
    NAMESPACE_COMPLIANCE,
    NAMESPACE_HR,
    NAMESPACE_TECHNICAL,
    _load_local_env_file,
)


NAMESPACE_GENERAL = "general"
SUPPORTED_ROUTER_NAMESPACES = {
    NAMESPACE_HR,
    NAMESPACE_TECHNICAL,
    NAMESPACE_COMPLIANCE,
    NAMESPACE_GENERAL,
}

ROUTER_SYSTEM_PROMPT = """
You are the Enterprise Q&A Bot router.

Inspect the incoming enterprise question.
Select the most appropriate Pinecone namespace: hr, technical, compliance, or general.
Store the selected namespace in the shared graph state.

Use these routing rules:
- hr: employee policies, PTO, benefits, onboarding, performance, payroll, workplace conduct, or HR contacts.
- technical: APIs, authentication, integrations, developer docs, systems, infrastructure, troubleshooting, or engineering operations.
- compliance: GDPR, SOC 2, audits, data retention, security controls, regulatory obligations, incidents, or legal compliance.
- general: broad, unclear, mixed-domain, or policy questions that should search across all enterprise namespaces.

Return exactly one lowercase label and nothing else:
hr
technical
compliance
general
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


def build_router_messages(question: str) -> list[dict[str, str]]:
    """Build the Groq chat messages for namespace routing."""

    return [
        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def normalize_router_output(model_output: str) -> str:
    """Return a supported namespace, falling back to general for surprises."""

    namespace = model_output.strip().lower()

    if namespace in SUPPORTED_ROUTER_NAMESPACES:
        return namespace

    return NAMESPACE_GENERAL


def route_question(question: str) -> str:
    """Classify a user question into one enterprise retrieval namespace."""

    clean_question = question.strip()

    if not clean_question:
        raise ValueError("Question is empty. Provide a question before routing.")

    client = _get_groq_client()
    model = _get_groq_model()
    messages = build_router_messages(clean_question)

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
    )

    model_output = response.choices[0].message.content or ""

    return normalize_router_output(model_output)


def router_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph-style node wrapper around `route_question`.

    Expected state keys:
    - `question`: the user's original question.

    Returns a copied state dictionary with the selected `namespace`.
    """

    question = str(state.get("question", "")).strip()
    namespace = route_question(question)

    return {
        **state,
        "namespace": namespace,
    }
