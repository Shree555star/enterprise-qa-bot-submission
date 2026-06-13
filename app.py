"""Streamlit UI for the Enterprise Q&A Bot."""

from html import escape
from typing import Any

import streamlit as st

from src.graph.workflow import run_rag


PAGE_TITLE = "Enterprise Q&A Bot"
EXAMPLE_QUESTIONS = [
    "How many PTO days do employees receive?",
    "How do I authenticate with the ACME API?",
    "Within how many hours must a GDPR breach be reported?",
]


def apply_enterprise_styling() -> None:
    """Apply compact enterprise styling to the Streamlit app."""

    st.markdown(
        """
        <style>
        :root {
            --app-border: #d7dde8;
            --app-muted: #5e6b7a;
            --app-surface: #f7f9fc;
            --app-ink: #17202c;
            --app-accent: #1463ff;
        }

        .block-container {
            max-width: 1080px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3 {
            color: var(--app-ink);
            letter-spacing: 0;
        }

        .app-subtitle {
            color: var(--app-muted);
            font-size: 0.98rem;
            margin-top: -0.55rem;
            margin-bottom: 1.5rem;
        }

        .answer-panel {
            border: 1px solid var(--app-border);
            background: #ffffff;
            border-radius: 8px;
            padding: 1rem 1.1rem;
            margin: 1rem 0;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.04);
        }

        .answer-label {
            color: var(--app-muted);
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            margin-bottom: 0.45rem;
            text-transform: uppercase;
        }

        .answer-text {
            color: var(--app-ink);
            font-size: 1.02rem;
            line-height: 1.6;
            white-space: pre-wrap;
        }

        .source-row {
            border: 1px solid var(--app-border);
            border-radius: 8px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.7rem;
            background: #ffffff;
        }

        .source-meta {
            color: var(--app-muted);
            font-size: 0.82rem;
            margin-bottom: 0.45rem;
        }

        .source-preview {
            color: var(--app-ink);
            font-size: 0.92rem;
            line-height: 1.45;
        }

        div[data-testid="stMetric"] {
            border: 1px solid var(--app-border);
            background: var(--app-surface);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }

        div[data-testid="stMetricLabel"] {
            color: var(--app-muted);
        }

        .stButton button {
            border-radius: 6px;
            font-weight: 700;
            border-color: var(--app-accent);
            background: var(--app-accent);
            color: #ffffff;
        }

        .stButton button:hover {
            border-color: #0d4ed8;
            background: #0d4ed8;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def chunk_preview(text: str, limit: int = 420) -> str:
    """Return a compact source preview."""

    clean_text = " ".join(text.split())

    if len(clean_text) <= limit:
        return clean_text

    return f"{clean_text[:limit].rstrip()}..."


def format_score(score: Any) -> str:
    """Format a Pinecone score for display."""

    if isinstance(score, (float, int)):
        return f"{score:.4f}"

    return "n/a"


def render_answer(result: dict[str, Any]) -> None:
    """Render the final answer and workflow status."""

    answer = str(result.get("generation", "")).strip()
    display_answer = escape(answer or "No answer was generated.")

    st.markdown(
        f"""
        <div class="answer-panel">
            <div class="answer-label">Final Answer</div>
            <div class="answer-text">{display_answer}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_doc_type, col_grading, col_grounding, col_retries = st.columns(4)
    col_doc_type.metric("Routed namespace", str(result.get("doc_type", "")) or "n/a")
    col_grading.metric("Grading", str(result.get("grading_result", "")) or "n/a")
    col_grounding.metric(
        "Grounding",
        str(result.get("hallucination_result", "")) or "n/a",
    )
    col_retries.metric("Retries", str(result.get("retry_count", 0)))


def render_sources(documents: list[dict[str, Any]]) -> None:
    """Render source documents separately from the final answer."""

    st.subheader("Source Documents")

    if not documents:
        st.info("No source documents were kept for this answer.")
        return

    for index, document in enumerate(documents, start=1):
        source_filename = escape(str(document.get("source_filename", "Unknown source")))
        namespace = escape(str(document.get("namespace", "n/a")))
        score = format_score(document.get("score"))
        preview = escape(chunk_preview(str(document.get("text", ""))))

        st.markdown(
            f"""
            <div class="source-row">
                <div class="source-meta">
                    <strong>{index}. {source_filename}</strong>
                    &nbsp;|&nbsp; namespace: {namespace}
                    &nbsp;|&nbsp; score: {score}
                </div>
                <div class="source-preview">{preview or "No preview available."}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """Run the Streamlit app."""

    st.set_page_config(
        page_title=PAGE_TITLE,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    apply_enterprise_styling()

    st.title(PAGE_TITLE)
    st.markdown(
        '<div class="app-subtitle">Ask grounded questions across HR, technical, and compliance knowledge.</div>',
        unsafe_allow_html=True,
    )

    with st.form("question_form"):
        question = st.text_input(
            "Question",
            placeholder="Ask an enterprise policy, compliance, or technical question",
        )
        submitted = st.form_submit_button("Ask", use_container_width=False)

    if not submitted:
        st.caption("Examples: " + " | ".join(EXAMPLE_QUESTIONS))
        return

    clean_question = question.strip()

    if not clean_question:
        st.warning("Enter a question before asking.")
        return

    with st.spinner("Searching the knowledge base..."):
        try:
            result = run_rag(clean_question)
        except Exception as error:
            st.error(f"Unable to answer the question: {error}")
            return

    render_answer(result)
    render_sources(result.get("documents", []))


if __name__ == "__main__":
    main()
