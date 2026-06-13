"""Retrieval package.

Purpose:
    Provides a home for vector search and namespace retrieval code.

Future responsibility:
    This package will query Pinecone using the same HuggingFace embedding model
    used during ingestion.

Architecture fit:
    The LangGraph `retriever` node will call this layer to fetch relevant
    context from `hr`, `technical`, or `compliance` namespaces.
"""
