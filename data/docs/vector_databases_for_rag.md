# Open-Source Vector Databases for Startup RAG Products

Startups building RAG apps usually pick between Qdrant, Weaviate, Milvus, Chroma, and pgvector. The right pick comes down to corpus size, metadata filtering needs, ops bandwidth, and whether Postgres is already in the stack.

## Qdrant
Written in Rust with HNSW indexing and strong payload filtering. Good fit when you want fast filtered vector search, lower RAM via scalar or binary quantization, and simple single-node Docker hosting or managed Qdrant Cloud. Connector ecosystem is smaller than Weaviate's, and multi-node sharding takes planning at large scale.

## Milvus
Go + C++ distributed engine from Zilliz. Built for very large datasets (hundreds of millions to billions of vectors) with GPU indexing, DiskANN, and hybrid sparse+dense retrieval. Overkill for small teams because distributed mode relies on etcd, MinIO/S3, and Pulsar/Kafka (Milvus Lite/Standalone helps for dev but drops multi-node HA).

## Weaviate
Go-based vector database exposing GraphQL, REST, and gRPC. Ships with built-in hybrid search (BM25 + vector), multi-tenancy, and built-in vectorizer modules. Uses more RAM on unquantized collections, and built-in vectorizer modules can hide embedding latency or API spend.

## pgvector (PostgreSQL extension)
Best when the team already runs Postgres and wants transactional consistency between relational metadata and embeddings with no new database to operate. Falls behind dedicated Rust/C++ engines on high QPS or >10M vectors unless HNSW settings are tuned carefully.
