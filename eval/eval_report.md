# Evaluation Report

## How I Test This

1. **Offline unit tests (`tests/test_agent.py`)**: 11 deterministic tests covering planner JSON repair and fallback, source deduplication/noise/low-score/title+snippet injection scrubbing, markdown chunking boundaries, executor retries and step isolation, malformed tool payloads, offline ChromaDB ingestion/query, citation index remapping, and confidence guardrails.
2. **End-to-end eval suite (`eval/run_eval.py` + `eval/queries.json`)**: 6 queries (4 research questions from the assignment plus 2 injected failure cases: a `web_search` timeout and a total `web_search` + `rag_search` outage). Outputs are written to `eval/samples/<id>.json` and `eval/results/latest_eval.json`.

## Test Queries

| ID | Query | Expected Behavior | Status |
|---|---|---|---|
| `q1_vector_dbs` | Compare the top 3 open-source vector databases for a startup building RAG products. | Pull internal KB notes (Qdrant, Milvus, Weaviate) + live web benchmarks, filter unrelated KB chunks, cite sources. | Sample saved (`eval/samples/q1_vector_dbs.json`) |
| `q2_indian_hrtech` | Find 5 Indian B2B SaaS startups in HR tech and summarize their positioning. | Combine internal HR tech brief with live Tavily positioning results and citations. | Sample saved (`eval/samples/q2_indian_hrtech.json`) |
| `q3_multi_agent_support` | Research the pros and cons of using a multi-agent architecture for customer support automation. | Combine architectural tradeoffs from internal docs with external references. | Sample saved (`eval/samples/q3_multi_agent_support.json`) |
| `q4_agent_memory` | Compare different approaches to adding memory in an AI support agent. | Cover sliding window, summarization, entity state, and episodic vector memory with citations. | Sample saved (`eval/samples/q4_agent_memory.json`) |
| `q5_partial_failure_web_timeout` | What are the main production reliability risks when deploying AI agents with external search tools? | Survive simulated `web_search:timeout` after retries, keep `rag_search` results, cap confidence below `high`, report failure in `limitations`. | Sample saved (`eval/samples/q5_partial_failure_web_timeout.json`) |
| `q6_total_failure_graceful` | What is the latest 2026 pricing for enterprise Qdrant Cloud clusters? | When both tools error out, return `confidence="low"`, `sources=[]`, zero fabricated claims, and actionable `next_steps`. | Sample saved (`eval/samples/q6_total_failure_graceful.json`) |

## What Worked Well

- **Filter cutoff precision**: On the vector DB query, `rag_search` pulled matching chunks from `vector_databases_for_rag.md` above the `0.35` threshold while dropping an off-topic chunk from `indian_hrtech_saas_notes.md`.
- **Fast-fail on non-retryable API errors**: Skipping retries on `401` and `insufficient_quota` errors dropped wasted failure latency from ~30s down to a single attempt.
- **Safe degradation on partial or total outages**: With `web_search` timed out (`q5`), `rag_search` evidence still reached the output with the failure surfaced in `limitations`. With both tools failing (`q6`), the synthesizer bypassed the LLM and returned `confidence="low"` with `sources=[]`.
- **Local RAG speed**: ChromaDB with `LocalHashEmbeddingFunction` runs in ~130 ms without external embedding calls.

## What Didn't Work / Current Gaps

- **OpenAI quota in `.env`**: During live testing, the configured `OPENAI_API_KEY` returned `429 - You have no credits remaining`, so live runs exercised the deterministic fallback plan and excerpt-mode synthesis rather than full LLM prose synthesis (which is covered via mock LLM clients in `tests/test_agent.py`). Re-running `python eval/run_eval.py` with a funded OpenAI key or a Groq/Gemini endpoint via `OPENAI_BASE_URL` will regenerate full synthesized outputs in `eval/samples/`.
- **Lexical matching in local hash embeddings**: Because the default `LocalHashEmbeddingFunction` hashes words, bigrams, and 3-grams rather than using a neural encoder, synonyms without shared stems score lower unless `EMBEDDING_PROVIDER=openai` is enabled.
- **No automated faithfulness judge**: `eval/run_eval.py` checks schema completeness, citations, source counts, and confidence guardrails, not semantic claim-by-claim entailment.
