"""Document ingestion package.

Purpose:
    Provides a home for document loading and indexing code.

Future responsibility:
    This package will read enterprise documents, split them into chunks,
    generate HuggingFace MiniLM embeddings, and write vectors to Pinecone.

Architecture fit:
    Ingestion prepares the knowledge base that the LangGraph retriever node
    will later query by namespace.
"""
