# Enterprise Q&A Bot Project Report

## Overview

The Enterprise Q&A Bot is a retrieval-augmented generation (RAG) application designed to answer employee, technical, compliance, and security questions from controlled enterprise knowledge sources. The project combines document ingestion, semantic search, namespace-based routing, LLM-driven answer generation, relevance grading, and hallucination checking into a single question-answering workflow.

The implementation uses three internal ACME Corporation knowledge documents as the source corpus:

- `hr_policy.txt`: HR policies covering leave, remote work, benefits, onboarding, performance reviews, and workplace procedures.
- `technical_manual.txt`: platform documentation covering API authentication, rate limits, system architecture, deployment, schemas, webhooks, SDKs, and uptime SLAs.
- `compliance_manual.txt`: compliance and security policies covering GDPR, data retention, access control, incident response, vendor management, audits, acceptable use, and business continuity.

The system is intended to provide concise, grounded answers that are supported by retrieved enterprise context. When the available knowledge base does not contain a definitive answer, the bot returns a clear fallback message rather than attempting to answer from general model knowledge.

## Architecture

The project follows a modular RAG architecture with separate responsibilities for ingestion, retrieval, orchestration, generation, validation, and user interaction.

At a high level, the system contains two major flows:

1. **Ingestion flow**
   - Load approved enterprise `.txt` files from the `data/` directory.
   - Split documents into manageable chunks while preserving metadata.
   - Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
   - Store embedded chunks in Pinecone under domain-specific namespaces.

2. **Question-answering flow**
   - Accept a natural-language question through the Streamlit UI.
   - Route the question to an appropriate knowledge namespace.
   - Retrieve semantically relevant chunks from Pinecone.
   - Grade retrieved chunks for relevance.
   - Generate an answer using Groq-hosted LLM completion.
   - Check whether the answer is grounded in the retrieved context.
   - Retry retrieval or generation when needed, up to the configured retry limit.
   - Display the final answer, routing metadata, grounding status, retry count, and source document previews.

The architecture separates workflow orchestration from individual node behavior. This makes the implementation easier to test, extend, and reason about because each node has a clear contract.

## Technology Stack

| Area | Technology |
| --- | --- |
| Programming language | Python |
| Web interface | Streamlit |
| Workflow orchestration | LangGraph `StateGraph` |
| Vector database | Pinecone |
| Embedding model | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding dimension | 384 |
| LLM provider | Groq |
| Configuration | Environment variables and local `.env` loading |
| Data format | Plain-text enterprise documents |
| Core dependencies | `pinecone`, `sentence-transformers`, `python-dotenv`, `groq`, `langgraph`, `streamlit` |

The project uses environment variables for service credentials and runtime configuration:

- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`
- `GROQ_API_KEY`
- `GROQ_MODEL`

## Pinecone Design

Pinecone is used as the vector search layer for enterprise document retrieval. The implementation assumes a Pinecone index named `enterprise-rag` by default, although the index name can be overridden through the `PINECONE_INDEX_NAME` environment variable.

The Pinecone index must use a 384-dimensional vector configuration because the selected embedding model, `sentence-transformers/all-MiniLM-L6-v2`, produces 384-dimensional embeddings. The retrieval client validates the index dimension before use, which prevents mismatches between stored vectors and query vectors.

### Namespaces

The system uses three real Pinecone namespaces:

| Namespace | Source document | Purpose |
| --- | --- | --- |
| `hr` | `hr_policy.txt` | Human resources policies, leave, benefits, remote work, reviews, and employee procedures |
| `technical` | `technical_manual.txt` | API documentation, authentication, rate limits, infrastructure, deployment, and SLAs |
| `compliance` | `compliance_manual.txt` | GDPR, security controls, incident response, vendor management, audits, and acceptable use |

The project also uses a logical routing option called `general`. This is not a physical Pinecone namespace. Instead, `general` searches across all three enterprise namespaces, merges the returned matches, sorts them by similarity score, and keeps the best overall results.

### Metadata Strategy

Each embedded chunk is stored with metadata that supports traceability and UI display:

- `source_filename`
- `doc_type`
- `chunk_text`
- `chunk_index`

This metadata allows the bot to display source previews after answering, while the generator itself receives only the chunk text to reduce the chance that it references file names in the final response.

### Chunking Strategy

The ingestion pipeline uses a chunk size of 1,000 characters and an overlap of 150 characters. It first attempts to preserve paragraph boundaries so that retrieved context remains semantically coherent. Very long paragraphs are split into overlapping character windows.

Stable vector IDs are generated from the source filename and chunk index, for example:

```text
hr-policy-chunk-0000
technical-manual-chunk-0000
compliance-manual-chunk-0000
```

This design makes ingestion repeatable and keeps vectors traceable to their original source documents.

## LangGraph Workflow

The production RAG workflow is implemented with LangGraph in `src/graph/workflow.py`. It uses a shared `RAGState` typed dictionary to pass information between nodes.

The workflow state includes:

- `question`
- `doc_type`
- `documents`
- `generation`
- `grading_result`
- `hallucination_result`
- `retry_count`

### Workflow Steps

1. **Router**
   - Cleans the user question.
   - Uses the Groq model to classify the question into `hr`, `technical`, `compliance`, or `general`.
   - Stores the selected namespace in the shared state as `doc_type`.

2. **Retriever**
   - Embeds the user question with the same MiniLM model used during ingestion.
   - Queries Pinecone using the routed namespace.
   - Returns retrieved chunks as dictionaries containing text, score, namespace, source filename, document type, chunk index, and vector ID.

3. **Grader**
   - Uses the Groq model to evaluate whether each retrieved chunk is relevant to the question.
   - Keeps only chunks scored as relevant.
   - Marks the result as `relevant` or `not_relevant`.

4. **Conditional Retrieval Retry**
   - If no relevant chunks are found and the retry limit has not been reached, the workflow retries retrieval using `general`.
   - This allows a narrowly routed question to recover by searching across all namespaces.

5. **Generator**
   - Builds a context block from the kept chunk text.
   - Uses the Groq model to answer only from the retrieved context.
   - Returns a fixed fallback response when context is missing or insufficient.

6. **Checker**
   - Uses the Groq model to check whether the generated answer is grounded in the retrieved context.
   - Returns `grounded` or `not_grounded`.

7. **Conditional Generation Retry**
   - If the answer is not grounded and the retry limit has not been reached, the workflow retries generation.
   - The maximum retry count is configured as `MAX_RETRIES = 2`.

8. **End**
   - The workflow returns the final state, including the answer, source documents, routing decision, relevance grading status, hallucination result, and retry count.

## Component Explanations

### Streamlit Application

The user interface is implemented in `app.py`. It provides a professional enterprise-style question form, example prompts, answer display, workflow metrics, and source document previews. The UI calls `run_rag()` from the LangGraph workflow and renders both the final answer and supporting retrieval metadata.

Displayed metrics include:

- Routed namespace
- Relevance grading result
- Grounding result
- Retry count

### Configuration

Central configuration is stored in `src/config/settings.py`. This file defines the project root, data directory, Pinecone index name, embedding model, embedding dimension, namespace constants, document-to-namespace mapping, document type mapping, chunk size, chunk overlap, and retrieval defaults.

The settings module also includes lightweight `.env` loading so the project can be run locally without manually exporting every variable.

### Document Loader

The loader in `src/ingestion/loader.py` reads only approved files listed in `DOCUMENT_NAMESPACE_MAP`. This prevents accidental ingestion of unrelated text files. Each loaded document is represented with source filename, document type, namespace, and raw text.

### Chunker

The chunker in `src/ingestion/chunker.py` splits documents into searchable chunks. It preserves paragraph boundaries where possible and falls back to overlapping character windows for long text blocks. Each chunk retains metadata required for retrieval and traceability.

### Embedder

The embedder in `src/ingestion/embedder.py` loads the `sentence-transformers/all-MiniLM-L6-v2` model and converts chunks into normalized 384-dimensional vectors. It validates every embedding dimension before upload.

### Ingestion Script

The ingestion entry point is `ingest.py`. It loads documents, chunks them, embeds them, optionally resets existing vectors in the configured namespaces, and uploads the resulting vectors to Pinecone in batches.

The optional `--reset` flag deletes existing vectors from the ingestion namespaces before uploading new vectors, without deleting the Pinecone index itself.

### Pinecone Client

The retrieval layer in `src/retrieval/pinecone_client.py` handles Pinecone index validation, vector upserts, question embedding, namespace resolution, and query execution. It supports both direct namespace searches and the logical `general` search mode.

### Router Node

The router in `src/nodes/router.py` uses a deterministic Groq call with temperature `0` to classify incoming questions. Its prompt explicitly defines routing rules for HR, technical, compliance, and general questions. Unexpected model outputs are normalized to `general`.

### Retriever Node

The retriever in `src/nodes/retriever.py` wraps Pinecone search and converts retrieved dataclass objects into dictionaries suitable for LangGraph state passing and UI rendering.

### Grader Node

The grader in `src/nodes/grader.py` evaluates each retrieved chunk against the user question. It expects strict JSON output from the model:

```json
{"score": "yes"}
```

or

```json
{"score": "no"}
```

If the model returns malformed JSON, the grader fails open by keeping the chunk. This reduces the risk of discarding useful context because of a formatting error.

### Generator Node

The generator in `src/nodes/generator.py` creates the final answer from retrieved context. Its prompt instructs the model to answer only from the provided context, avoid prior knowledge, avoid mentioning filenames, and keep the answer concise.

When no usable context is available, it returns:

```text
I couldn't find a definitive answer in the knowledge base. The question may be out of scope or not covered in the available documents.
```

### Hallucination Checker Node

The checker in `src/nodes/checker.py` validates whether the generated answer is grounded in the retrieved context. Like the grader, it asks the model to return strict JSON and maps the result to either `grounded` or `not_grounded`.

### Simple Pipeline

The repository also includes `src/graph/simple_pipeline.py`, a simplified non-LangGraph pipeline that runs routing, retrieval, and generation. This is useful for terminal-based testing or debugging without the full grader/checker workflow.

## Evaluation Results

The project includes an evaluation file, `evaluation_results.md`, containing 15 test questions across HR, technical, compliance, cross-document reasoning, broad policy retrieval, and out-of-scope fallback handling.

### Evaluation Summary

| Metric | Result |
| --- | --- |
| Total questions | 15 |
| Passed | 15 |
| Failed | 0 |
| Pass rate | 100% |

### Coverage Areas

The evaluation set covers:

- HR policy questions, including annual leave, remote work, 401(k) matching, and performance improvement plans.
- Technical documentation questions, including OAuth 2.0 authentication, API rate limits, and HTTP error code differences.
- Compliance questions, including employee data retention, GDPR breach notification windows, and vendor approval steps.
- Cross-document questions, such as the relationship between API uptime SLAs and incident response.
- Broad or ambiguous questions, such as general policy inquiries.
- Out-of-scope questions, such as stock price or external IRS contribution limits.

The results demonstrate that the bot can retrieve and answer direct factual questions, handle questions spanning multiple enterprise domains, and decline questions that are not supported by the available knowledge base.

## Challenges Faced

### Maintaining Grounded Answers

One of the main challenges in enterprise Q&A systems is preventing the language model from answering with unsupported general knowledge. This project addresses that risk through three mechanisms:

- The generator prompt requires answers to be based only on retrieved context.
- The generator returns a fixed fallback message when context is unavailable.
- The checker evaluates whether the generated answer is grounded in the retrieved documents.

### Routing Ambiguous Questions

Some enterprise questions are broad or span multiple document domains. For example, a question about remote work and security policies may require both HR and compliance context. The router includes a `general` option for unclear or mixed-domain questions, and the workflow can retry retrieval across all namespaces when initially retrieved chunks are not relevant.

### Namespace and Corpus Design

Separating HR, technical, and compliance documents into Pinecone namespaces improves retrieval focus, but it also introduces a routing dependency. The implementation balances this by supporting both direct namespace retrieval and cross-namespace `general` retrieval.

### Embedding and Index Compatibility

The embedding model produces 384-dimensional vectors, so the Pinecone index must be configured with the same dimension. The client validates this before ingestion or retrieval, reducing runtime errors caused by mismatched vector dimensions.

### LLM Output Reliability

The grader and checker rely on JSON responses from the LLM. Because LLMs can occasionally return malformed output, the implementation includes parsing safeguards. The grader keeps chunks when parsing fails, prioritizing context preservation over overly aggressive filtering.

### Local Configuration

The project depends on external services, including Pinecone and Groq. Managing API keys, index names, and model names can create setup friction, so the repository includes local `.env` loading to make development and demonstration easier.

## Future Enhancements

Several improvements could further strengthen the system:

1. **Automated test suite**
   - Convert the existing manual evaluation questions into automated regression tests.
   - Add unit tests for routing normalization, chunking, namespace resolution, fallback behavior, and JSON parsing.

2. **Citation-aware answers**
   - Include citations or source references in the final answer while still keeping the response concise.
   - Allow users to expand individual source chunks for auditability.

3. **Improved multi-hop retrieval**
   - Add logic to intentionally retrieve from multiple namespaces for cross-domain questions instead of relying only on `general` fallback.

4. **Conversation memory**
   - Support follow-up questions by preserving prior question context and retrieved sources.

5. **Access control**
   - Add role-based filtering so users can only retrieve documents they are authorized to view.

6. **Document upload workflow**
   - Add an admin interface for uploading, validating, and re-ingesting enterprise documents.

7. **Observability**
   - Log routing decisions, retrieval scores, grading outcomes, generation retries, latency, and fallback frequency.

8. **Evaluation dashboard**
   - Build a small dashboard to track pass rate, failed categories, grounding failures, and retrieval quality over time.

9. **Hybrid retrieval**
   - Combine vector search with keyword or metadata filtering to improve precision for exact policy terms, codes, and numeric values.

10. **Production deployment**
    - Package the Streamlit app for deployment with secure secret management, authentication, monitoring, and CI/CD.

## Conclusion

The Enterprise Q&A Bot demonstrates a complete RAG-based enterprise assistant architecture. It ingests controlled internal documents, organizes them into Pinecone namespaces, retrieves relevant context with semantic search, and uses LangGraph to orchestrate routing, retrieval, grading, generation, and hallucination checking.

The implementation emphasizes grounded responses, clear fallback behavior, modular components, and traceable source metadata. The evaluation results show a 100% pass rate across 15 representative questions, including direct factual questions, cross-document questions, ambiguous policy questions, and out-of-scope prompts.

Overall, the project provides a strong foundation for a portfolio or academic submission because it combines practical enterprise search requirements with modern AI application patterns: vector databases, embedding models, LLM orchestration, validation loops, and an interactive user interface.
