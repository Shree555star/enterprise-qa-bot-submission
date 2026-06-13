"""Run the Enterprise Q&A Bot evaluation questions and save raw results.

This script intentionally does not score answers automatically. It records the
question, generated answer, routed namespace, and source documents used so a
human reviewer can evaluate the output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.graph.workflow import run_rag


EVALUATION_QUESTIONS = [
    "How many days of annual leave do full-time employees get per year?",
    "How many days per week can employees work remotely?",
    "How does the 401k matching work?",
    'What happens after two consecutive "Below Expectations" ratings?',
    "How do I authenticate with the ACME API?",
    "What is the rate limit for the standard tier?",
    "What is the difference between a 401 and a 403 error?",
    "How long must employee personal data be retained?",
    "Within how many hours must a GDPR breach be reported?",
    "What steps are involved in approving a new vendor?",
    "How do remote work and security policies interact?",
    "What is the company stock price today?",
    "Tell me about policies.",
    "What is the API uptime SLA and how does that relate to incident response?",
    "What is the IRS contribution limit for 401k?",
]

REPORT_PATH = Path("evaluation_report.json")


def source_documents_from_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract source document metadata from a RAG workflow result."""

    source_documents: list[dict[str, Any]] = []

    for document in result.get("documents", []):
        source_documents.append(
            {
                "source_filename": document.get("source_filename", ""),
                "namespace": document.get("namespace", ""),
                "doc_type": document.get("doc_type", ""),
                "chunk_index": document.get("chunk_index"),
                "score": document.get("score"),
                "id": document.get("id", ""),
            }
        )

    return source_documents


def evaluate_question(question: str) -> dict[str, Any]:
    """Run one evaluation question through the RAG workflow."""

    try:
        result = run_rag(question)
    except Exception as error:
        return {
            "question": question,
            "answer": "",
            "routed_namespace": "",
            "source_documents_used": [],
            "error": str(error),
        }

    return {
        "question": question,
        "answer": result.get("generation", ""),
        "routed_namespace": result.get("doc_type", ""),
        "source_documents_used": source_documents_from_result(result),
    }


def main() -> None:
    """Run all evaluation questions and write evaluation_report.json."""

    results = [evaluate_question(question) for question in EVALUATION_QUESTIONS]

    report = {
        "total_questions": len(EVALUATION_QUESTIONS),
        "results": results,
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved evaluation results to {REPORT_PATH}")


if __name__ == "__main__":
    main()
