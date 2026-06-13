"""Configuration layer for the Enterprise Q&A Bot.

Purpose:
    Provides a home for environment, model, namespace, and service settings.

Future responsibility:
    This package will centralize configuration for Pinecone, HuggingFace
    `sentence-transformers/all-MiniLM-L6-v2`, Groq `llama-3.1-70b`, and the
    `hr`, `technical`, and `compliance` namespaces.

Architecture fit:
    Other layers will import settings from here instead of hard-coding service
    names or credentials.
"""
