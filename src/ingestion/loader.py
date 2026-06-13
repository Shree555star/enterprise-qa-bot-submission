"""Load text documents for the Enterprise Q&A Bot ingestion pipeline.

This module reads `.txt` files from `data/` and attaches the namespace and
document type that Pinecone will need later.
"""

from dataclasses import dataclass
from pathlib import Path

from src.config.settings import (
    DATA_DIR,
    DOCUMENT_NAMESPACE_MAP,
    DOCUMENT_TYPE_MAP,
)


@dataclass(frozen=True)
class LoadedDocument:
    """A document after it has been read from disk."""

    source_filename: str
    doc_type: str
    namespace: str
    text: str


def load_documents(data_dir: Path = DATA_DIR) -> list[LoadedDocument]:
    """Read the approved `.txt` files from the data folder.

    Only files listed in DOCUMENT_NAMESPACE_MAP are loaded. This prevents a
    random text file from being uploaded to the wrong namespace by accident.
    """

    documents: list[LoadedDocument] = []

    for filename, namespace in DOCUMENT_NAMESPACE_MAP.items():
        file_path = data_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Missing required data file: {file_path}")

        text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            raise ValueError(f"Data file is empty: {file_path}")

        documents.append(
            LoadedDocument(
                source_filename=filename,
                doc_type=DOCUMENT_TYPE_MAP[filename],
                namespace=namespace,
                text=text,
            )
        )

    return documents
