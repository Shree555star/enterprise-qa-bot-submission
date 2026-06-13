"""Run the Enterprise Q&A Bot ingestion pipeline.

This script reads approved `.txt` files from `data/`, chunks them, embeds them
with HuggingFace MiniLM, and uploads the vectors to Pinecone namespaces.
"""

import argparse

from pinecone import NotFoundException

from src.config.settings import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_NAME,
    PINECONE_INGESTION_NAMESPACES,
    PINECONE_INDEX_NAME,
)
from src.ingestion.chunker import chunk_documents
from src.ingestion.embedder import embed_chunks, load_embedding_model
from src.ingestion.loader import load_documents
from src.retrieval.pinecone_client import (
    get_pinecone_index,
    upsert_embedded_chunks,
)


def parse_args() -> argparse.Namespace:
    """Parse ingestion command-line options."""

    parser = argparse.ArgumentParser(
        description="Run the Enterprise Q&A Bot ingestion pipeline."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing vectors from ingestion namespaces before uploading.",
    )
    return parser.parse_args()


def is_namespace_not_found_error(error: Exception) -> bool:
    """Return True when Pinecone reports a missing namespace during reset."""

    return isinstance(error, NotFoundException) or "Namespace not found" in str(error)


def delete_ingestion_namespaces() -> None:
    """Delete all vectors from ingestion namespaces without deleting the index."""

    index = get_pinecone_index()

    for namespace in PINECONE_INGESTION_NAMESPACES:
        try:
            index.delete(delete_all=True, namespace=namespace)
        except Exception as error:
            if is_namespace_not_found_error(error):
                print(f"Namespace '{namespace}': not found, skipping.")
                continue

            raise

        print(f"Namespace '{namespace}': deleted existing vectors.")


def main() -> None:
    """Run ingestion from start to finish."""

    args = parse_args()

    print("Starting Enterprise Q&A Bot ingestion...")

    documents = load_documents()
    print(f"Loaded {len(documents)} documents from data/.")

    chunks = chunk_documents(documents)
    print(f"Created {len(chunks)} text chunks.")

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    model = load_embedding_model()

    embedded_chunks = embed_chunks(chunks, model)
    print(f"Confirmed embedding dimension: {EMBEDDING_DIMENSION}")

    if args.reset:
        print("Reset requested. Deleting existing vectors from ingestion namespaces...")
        delete_ingestion_namespaces()

    print(f"Uploading vectors to Pinecone index: {PINECONE_INDEX_NAME}")
    uploaded_counts = upsert_embedded_chunks(embedded_chunks)

    print("Ingestion complete.")
    for namespace, count in sorted(uploaded_counts.items()):
        print(f"Namespace '{namespace}': uploaded {count} vectors.")


if __name__ == "__main__":
    main()
