"""Enterprise Q&A Bot source package.

Purpose:
    Marks `src` as the main application package.

Future responsibility:
    Shared application code will live under this package as the LangGraph,
    retrieval, ingestion, and node layers are implemented.

Architecture fit:
    This package will organize the LangGraph StateGraph workflow around
    Pinecone retrieval, HuggingFace embeddings, and Groq generation.
"""
