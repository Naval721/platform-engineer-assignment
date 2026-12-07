# Build Notes

Scratchpad of decisions and bugs ran into while putting this together.

## Model & embedding picks
- `gpt-4o-mini` with `response_format={"type": "json_object"}` and `temperature=0.1` for planning / `0.2` for synthesis. Cheap, fast, and usually sticks to the Pydantic schema on the first try. Configurable via `LLM_MODEL` and `OPENAI_BASE_URL` in `.env` so Groq/Gemini/local Ollama can drop in.
- Started with OpenAI `text-embedding-3-small` for ChromaDB, then hit a `429 - You have no credits remaining` error on the `.env` key during testing. Switched the default to a local 512-dim blake2b feature-hashing `EmbeddingFunction` (`LocalHashEmbeddingFunction`) so RAG stays runnable offline. Kept `OpenAIEmbeddingFunction` behind `EMBEDDING_PROVIDER=openai`.

## Bugs hit and fixed
1. **Chroma 1.5 Windows file locks in unit tests**: `TemporaryDirectory()` failed cleanup on `data_level0.bin` on Windows. Fixed with `ignore_cleanup_errors=True` in the offline RAG test and implemented `name()`, `get_config()`, and `build_from_config()` on both custom `EmbeddingFunction` classes to clear Chroma 1.5 deprecation warnings. Also disabled Chroma telemetry (`anonymized_telemetry=False`) to stop slow startup stalls offline.
2. **Local hash cosine scale vs. 0.35 cutoff**: Raw cosine similarity on sparse hashed vectors came out around `0.20-0.46` for relevant chunks and `< 0.16` for unrelated chunks, so everything was getting dropped by `min_score=0.35`. Scaled local-hash similarity by `2.0` (capped at `0.92`) in `rag_search` so relevant hits survive while off-topic chunks still fall under `0.35`.
3. **Slow retries on dead API keys**: Initially a `429 insufficient_quota` or `401` error retried across planning, execution, and synthesis (~30s wasted). Added `is_fatal_api_error` to break out of retry loops immediately on billing/auth errors.
4. **Markdown chunking splitting mid-word**: Looking at `eval/samples/q1_vector_dbs.json` and `q5_partial_failure_web_timeout.json`, the first version of `_chunk_text` emitted a standalone `# Title` as a 47-char `chunk-0` and sliced long paragraphs mid-word (`"ctors compared to..."`). Rewrote `_chunk_text` to attach short headings to the following paragraph and split/overlap on line and word boundaries. Added a regression test in `tests/test_agent.py`.
