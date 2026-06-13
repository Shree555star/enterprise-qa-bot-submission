# Data Folder

Purpose: Stores source enterprise documents before they are prepared for retrieval.

Future responsibility: This folder will hold HR, technical, and compliance documents that the ingestion pipeline will read, chunk, embed, and upload to Pinecone.

Architecture fit: Documents placed here will eventually be routed into Pinecone namespaces such as `hr`, `technical`, and `compliance`.
