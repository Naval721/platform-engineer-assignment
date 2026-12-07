# Research Agent

CLI research assistant that breaks open-ended questions into a short tool plan, pulls evidence from a local knowledge base (`rag_search`) and the live web (`web_search`), filters out weak or duplicate hits, and returns a structured, cited JSON/terminal report.

## Architecture

The pipeline is a single-agent, four-stage loop written directly in Python without a heavy orchestration framework:

```
User Question
   |
   v
[1. Planner]  (LLM -> Pydantic Plan: 2-5 steps; repairs bad JSON or falls back)
   |
   v
[2. Executor] (Runs steps with wall-clock timeouts, backoff retries, step isolation)
   |--- rag_search --> ChromaDB over data/docs/
   |--- web_search --> Tavily Search API
   v
[3. Filter]   (Deduplicates URLs/snippets, drops score < 0.35 & boilerplate, strips injections)
   |
   v
[4. Synthesizer] (LLM JSON -> index-mapped Source objects + confidence guardrails)
   |
   v
FinalAnswer (Rich CLI + optional JSON file) + logs/trace_<run_id>.jsonl
```

For detailed stage-by-stage visual flowcharts (Planner, Executor, Filter, Synthesizer, Guardrails, and Trace Telemetry), see [FLOWCHART.md](FLOWCHART.md).

### Repo Layout

- `main.py` - CLI entry point (`--query`, `--json-out`, `--simulate-failure`, `--reindex`).
- `agent/runner.py` - Connects planning, execution, filtering, synthesis, and trace logging.
- `agent/planner.py` - Generates a 2-5 step `Plan`, retries with Pydantic validation errors if JSON is malformed, and falls back to a 2-step lookup if the LLM call fails.
- `agent/tools.py` - `web_search` (Tavily) and `rag_search` (ChromaDB persistent index over `data/docs/`).
- `agent/executor.py` - Runs each step with timeouts, exponential backoff retries, fast-fail on 401/quota errors, and step-level failure isolation.
- `agent/filter.py` - URL and snippet-hash deduplication, score thresholding, boilerplate filtering, and prompt-injection scrubbing.
- `agent/synthesizer.py` - Produces `FinalAnswer`, resolves citations by source index, and caps confidence when evidence is thin or a tool failed.
- `agent/llm.py` - Shared OpenAI client builder, JSON fence cleanup, and non-retryable error detection.
- `agent/schemas.py` - Pydantic models (`Plan`, `Source`, `StepResult`, `FilterStats`, `FinalAnswer`).
- `agent/logger.py` - Appends per-run events to `logs/trace_<run_id>.jsonl`.
- `data/docs/` - Local markdown briefs indexed into ChromaDB.
- `eval/` - 6-query evaluation suite (`queries.json`, `run_eval.py`, `eval_report.md`, `samples/`).
- `tests/test_agent.py` - 11 offline unit tests covering planning, filtering, chunking, retries, citation remapping, and guardrails.
- `FLOWCHART.md` & `docs/images/` - Visual architecture and per-stage execution flowcharts.

---

## Setup & Running

### 1. Environment

```powershell
.\venv\Scripts\Activate.ps1
# Or if setting up a fresh venv:
# python -m venv venv
# .\venv\Scripts\Activate.ps1
# pip install -r requirements.txt
```

Create a `.env` file in the project root (see `.env.example`):

```env
OPENAI_API_KEY=your_openai_key
TAVILY_API_KEY=your_tavily_key

# Optional: point to any OpenAI-compatible endpoint (Groq, Gemini, OpenRouter, Ollama)
# OPENAI_BASE_URL=https://api.groq.com/openai/v1
# LLM_MODEL=llama-3.3-70b-versatile

# Optional: switch local RAG embeddings from local hash vectors to OpenAI
# EMBEDDING_PROVIDER=openai
```

### 2. CLI Commands

```powershell
# Normal research run
python main.py -q "Compare the top 3 open-source vector databases for a startup building RAG products."

# Save FinalAnswer JSON to disk
python main.py -q "Compare different approaches to adding memory in an AI support agent." --json-out eval/samples/custom_out.json

# Demo failure handling (simulated Tavily timeout, local RAG still runs)
python main.py -q "What are the main production reliability risks when deploying AI agents with external search tools?" --simulate-failure web_search:timeout

# Rebuild the local ChromaDB index after editing data/docs/
python main.py --reindex
```

### 3. Tests & Evaluation

```powershell
# Offline unit tests (no API keys or credits needed)
python -m unittest discover -s tests -v

# 6-query end-to-end eval suite
python eval/run_eval.py
```

---

## Design Decisions

### Why an agent workflow instead of a single LLM call
A single prompt cannot look up recent external info (like current vector DB benchmarks or Indian HR tech positioning) or pull from local internal notes. A rigid single-search RAG wrapper also struggles with multi-part questions because it cannot split a query or pick between local docs and live web search per sub-question. Using a bounded Plan -> Execute -> Filter -> Synthesize flow gives deliberate tool routing without opening the door to unbounded ReAct loops.

### Tool selection
- `rag_search` (ChromaDB + `data/docs/`): Fast (~130 ms) local retrieval over curated markdown briefs, emitting `local://<file>#chunk-<n>` citations. By default it uses `LocalHashEmbeddingFunction` (512-dim word/bigram/3-gram hashing) so the local knowledge base works offline and without embedding API spend. Setting `EMBEDDING_PROVIDER=openai` switches it to `text-embedding-3-small`.
- `web_search` (Tavily): Returns clean text snippets, titles, URLs, and relevance scores directly, avoiding brittle HTML scraping.

### Handling bad tool results and failures
- **Timeouts and transient errors**: Both tools run under a `ThreadPoolExecutor` wall-clock timeout (`TOOL_TIMEOUT_S=15s`). The executor retries failed steps up to `MAX_RETRIES=2` with exponential backoff (`0.5s`, `1.0s`), but breaks immediately on `401` or `insufficient_quota` errors so dead keys don't burn retry latency.
- **Malformed payloads**: `web_search` validates the response dictionary and drops broken entries. `planner.py` and `synthesizer.py` validate LLM JSON with Pydantic, send validation errors back to the model for repair, and fall back deterministically (a 2-step `rag_search` + `web_search` plan, or raw top excerpts with `confidence="low"`) if retries run out.
- **Step isolation**: One failing tool does not crash the run. If `web_search` times out, `rag_search` results still pass through to synthesis, and the failure is surfaced in `limitations`. If zero sources survive filtering, synthesis short-circuits to `confidence="low"` with `sources=[]`.

### Reducing hallucinations and prompt injection
1. **Strict grounding**: The synthesizer prompt instructs the model to rely only on numbered snippets and cite them as `[1]`, `[2]`, etc.
2. **Index-based source attachment**: The model outputs `cited_source_indices` instead of writing URLs itself. `synthesizer.py` resolves those indices back to the validated `Source` objects so URLs, titles, and scores cannot be modified or invented.
3. **Code-enforced confidence caps**: Even if the model returns `"high"`, `_apply_confidence_guardrails` caps confidence at `"medium"` when only one source survived or a tool step failed, and forces `"low"` when zero sources survived.
4. **Injection scrubbing**: `filter.py` strips common prompt-injection phrases (`ignore previous instructions`, `<|im_start|>`, etc.) from snippets before the synthesizer sees them and records the count in `FilterStats` and `limitations`.

### Tradeoffs
- **Custom Python pipeline vs. LangGraph**: I kept a plain 4-stage pipeline instead of bringing in LangGraph or multi-agent routing. With only two tools, explicit Python control flow is easier to read, trace, and debug, with no framework overhead.
- **Local hash embeddings vs. neural embeddings by default**: Hash embeddings avoid external API calls and ~90 MB ONNX downloads, at the cost of weaker synonym recall (e.g. "retention" vs. "attrition"). Swapping to OpenAI embeddings is a one-line `.env` change.
- **Sequential step execution vs. async fan-out**: Steps run sequentially for cleaner trace logs and deterministic ordering, which adds roughly 1-2 seconds on multi-step plans.

---

## Production Readiness & Monitoring

To take this from a CLI prototype to a production service, I would:
1. Run independent plan steps concurrently via `asyncio` with per-tool circuit breakers.
2. Cache normalized `(tool, query)` responses in Redis or SQLite with short TTLs to cut Tavily latency and cost.
3. Upgrade `rag_search` to hybrid BM25 + dense embeddings with a cross-encoder reranker.
4. Add an automated faithfulness check before serving `high` confidence answers.
5. Wrap `run_research` in a FastAPI service with streaming progress events and per-caller rate limits.

In production, the JSONL trace events already expose the key metrics to alert on:
- **Latency**: p50/p95 `run_finished.total_latency_ms` and per-tool `step_completed.latency_ms`.
- **Reliability**: `step_failed` rate, `step_retry` rate, `plan_validation_error` / `plan_fallback_used` rate.
- **Retrieval health**: Filter drop ratios (`removed_low_score`, `removed_duplicates`, `removed_noisy`), `sanitized_injections` spikes, and confidence distribution (`low` vs `medium` vs `high`).
- **Cost**: Prompt/completion token counts logged on planning and synthesis calls plus Tavily calls per query.

---

## Known Limitations

- If the `.env` OpenAI key lacks credits or hits rate limits, the agent falls back to its deterministic 2-step plan and raw-excerpt synthesis (`confidence="low"`). Full LLM planning and prose synthesis require a funded OpenAI key or a compatible endpoint via `OPENAI_BASE_URL`.
- Default local RAG uses lexical feature-hashing (`512` dims), so semantic synonyms score lower than exact term matches.
- CLI runs are stateless and do not keep memory across follow-up questions.
