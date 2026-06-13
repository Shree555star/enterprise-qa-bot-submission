"""Central settings for the Enterprise Q&A Bot ingestion pipeline.

This file does not implement LangGraph nodes. It only stores the values needed
to read documents, embed them, and upload them to Pinecone.
"""

from pathlib import Path
import os


# The project root is two folders above this file:
# src/config/settings.py -> src/config -> src -> project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# All source documents for ingestion live in this folder.
DATA_DIR = PROJECT_ROOT / "data"


def _load_local_env_file() -> None:
    """Load simple KEY=value lines from `.env` if the file exists.

    This keeps the project beginner-friendly: you can put PINECONE_API_KEY in
    `.env` and then run `python ingest.py` without exporting variables manually.
    Existing shell environment variables still win.
    """

    env_path = PROJECT_ROOT / ".env"

    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        clean_line = line.strip()

        if not clean_line or clean_line.startswith("#") or "=" not in clean_line:
            continue

        key, value = clean_line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_local_env_file()

# Pinecone configuration required for this ingestion step.
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "enterprise-rag")

# The architecture requires this exact embedding model and dimension.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# These are the only namespaces used by this ingestion pipeline right now.
NAMESPACE_HR = "hr"
NAMESPACE_COMPLIANCE = "compliance"
NAMESPACE_TECHNICAL = "technical"
PINECONE_INGESTION_NAMESPACES = (
    NAMESPACE_HR,
    NAMESPACE_COMPLIANCE,
    NAMESPACE_TECHNICAL,
)

# This map is the source of truth for document-to-namespace ingestion.
DOCUMENT_NAMESPACE_MAP = {
    "hr_policy.txt": NAMESPACE_HR,
    "compliance_manual.txt": NAMESPACE_COMPLIANCE,
    "technical_manual.txt": NAMESPACE_TECHNICAL,
}

# doc_type is saved in Pinecone metadata so future retrieval can explain where
# a chunk came from at a human-friendly level.
DOCUMENT_TYPE_MAP = {
    "hr_policy.txt": "hr_policy",
    "compliance_manual.txt": "compliance_manual",
    "technical_manual.txt": "technical_manual",
}

# Chunking values are intentionally simple for the first ingestion pass.
CHUNK_SIZE = 1_000
CHUNK_OVERLAP = 150

# Retrieval defaults used when callers do not pass an explicit top_k value.
TOP_K_PER_NAMESPACE = 8
TOP_K_GENERAL = 4
