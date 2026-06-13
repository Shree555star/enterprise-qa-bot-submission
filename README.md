# Enterprise Q&A Bot

Purpose: This repository will contain an enterprise question-answering bot.

Future responsibility: The project will use LangGraph StateGraph orchestration, Pinecone vector search, HuggingFace `sentence-transformers/all-MiniLM-L6-v2` embeddings, and Groq `llama-3.1-70b` generation.

Architecture fit: The planned workflow contains five LangGraph nodes: `router`, `retriever`, `grader`, `generator`, and `checker`. Enterprise documents will be organized for retrieval through the `hr`, `technical`, and `compliance` Pinecone namespaces.
