# Research Agent

A CLI research assistant built in plain Python that decomposes open-ended questions into bounded tool plans, retrieves evidence from a local ChromaDB knowledge base (`rag_search`) and live web search (`web_search`), filters noisy or injected snippets, and synthesizes a cited, confidence-calibrated report.

Designed around explicit control flow, strict Pydantic contracts, deterministic fallbacks, and JSONL trace observability rather than opaque multi-agent frameworks.

---

## Architecture

```text
Question ─▶ [1. Planner] ─▶ [2. Executor] ─▶ [3. Filter] ─▶ [4. Synthesizer] ─▶ FinalAnswer
              (LLM/JSON)     ├─ rag_search     dedup, score,    index-mapped      (Rich CLI +
                             └─ web_search     injection scrub  citations + caps   JSON + trace)
```

![Research Agent End-to-End Pipeline](docs/images/01_end_to_end_pipeline.png)

Stage-by-stage visual flowcharts (retry/backoff loops, timeout handling, filtering gates, citation remapping, and confidence guardrails) are documented in [FLOWCHART.md](FLOWCHART.md).

### Pipeline Stages

1. **Planner ([agent/planner.py](agent/planner.py))** — Uses an LLM (`temperature=0.1`, JSON mode) to break the question into 2–5 `PlanStep` items (`rag_search` or `web_search`). Validates output against `Plan`, feeds Pydantic validation errors back for up to 3 repair attempts, fast-breaks on `401`/quota errors, and falls back deterministically to a 2-step `rag_search` + `web_search` plan if LLM calls fail.
2. **Executor & Tools ([agent/executor.py](agent/executor.py), [agent/tools.py](agent/tools.py))** — Runs plan steps sequentially with step-level failure isolation. Each tool call executes inside a `ThreadPoolExecutor` with a wall-clock timeout (`TOOL_TIMEOUT_S=15s`), up to `MAX_RETRIES=2` exponential-backoff retries (`0.5s`, `1.0s`), and fast-fail on non-retryable auth/billing errors.
   - `rag_search`: Indexes `.md`/`.txt` briefs from `data/docs/` into persistent ChromaDB (`750`-char chunks with `100`-char word-boundary overlap, SHA-256 skip-unchanged manifest, `512`-dim local feature hashing by default or OpenAI embeddings).
   - `web_search`: Queries Tavily (`search_depth="basic"`, `max_results=5`), validates payload types, and clamps relevance scores to `[0.0, 1.0]`.
3. **Filter ([agent/filter.py](agent/filter.py))** — Sorts raw sources by relevance descending, drops items below `min_score=0.35`, discards snippets under 40 chars or matching boilerplate markers (`403`, `404`, `captcha`, `cloudflare`, etc.), deduplicates by normalized URL (preserving `local://file#chunk-N` fragments) and snippet SHA-256 fingerprint, scrubs prompt-injection patterns from both titles and snippets, and caps output at `10` sources.
4. **Synthesizer ([agent/synthesizer.py](agent/synthesizer.py))** — Generates a grounded `FinalAnswer` (`temperature=0.2`, up to 2 schema-repair attempts). The model returns `cited_source_indices` rather than URLs; `_resolve_and_remap_citations` resolves indices back to validated `Source` objects and renumbers inline `[N]` markers. `_apply_confidence_guardrails` caps confidence below `"high"` whenever a tool failed or fewer than 3 sources survived, and short-circuits to `"low"` (`sources=[]`) if zero sources pass filtering.

---

## Repository Layout

```text
.
├── main.py                      # CLI entry point, Rich terminal rendering, JSON export
├── agent/
│   ├── config.py                # Environment-backed Settings dataclass
│   ├── schemas.py               # Pydantic contracts (Plan, Source, StepResult, FilterStats, FinalAnswer)
│   ├── runner.py                # 4-stage pipeline orchestration (run_research)
│   ├── planner.py               # Query -> Plan with JSON repair & 2-step fallback
│   ├── executor.py              # Sequential step runner, backoff retries, failure isolation
│   ├── tools.py                 # ChromaDB rag_search, ingestion/chunking, Tavily web_search
│   ├── filter.py                # Relevance threshold, noise/dedup filtering, injection scrubbing
│   ├── synthesizer.py           # Grounded synthesis, [N] citation remapping, confidence caps
│   ├── llm.py                   # OpenAI client factory, fence cleanup, fatal error detection
│   └── logger.py                # Per-run JSONL trace writer (logs/trace_<run_id>.jsonl)
├── data/docs/                   # Local markdown knowledge briefs indexed by rag_search
├── docs/images/                 # PNG pipeline, resilience, and guardrail flowcharts
├── eval/
│   ├── queries.json             # 6-case evaluation suite (4 research + 2 failure scenarios)
│   ├── run_eval.py              # Automated eval runner & schema/guardrail assertions
│   ├── eval_report.md           # Evaluation notes, observed results, and gaps
│   └── samples/                 # Saved JSON outputs for all 6 eval queries
├── tests/test_agent.py          # 11 offline unit tests (no API keys required)
├── FLOWCHART.md                 # Visual flowchart documentation
├── notes.md                     # Implementation notes & bug fixes
├── .env.example                 # Environment variable template
└── requirements.txt             # Python dependencies
```

---

## Setup

### Prerequisites

- Python 3.11+
- An OpenAI API key (or any OpenAI-compatible endpoint via `OPENAI_BASE_URL`, e.g. Groq, Gemini, OpenRouter, Ollama)
- A Tavily API key for live web search

### Installation

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill in `.env` with your credentials.

### Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | `""` | API key for planning, synthesis, and optional OpenAI embeddings |
| `OPENAI_BASE_URL` | `""` | Optional base URL for OpenAI-compatible providers |
| `TAVILY_API_KEY` | `""` | API key for `web_search` via Tavily |
| `LLM_MODEL` | `gpt-4o-mini` | Chat completion model used by planner and synthesizer |
| `EMBEDDING_PROVIDER` | `local_hash` | `local_hash` (offline 512-dim hashing) or `openai` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model when `EMBEDDING_PROVIDER=openai` |
| `LLM_TIMEOUT_S` | `30` | Timeout in seconds for LLM API calls |
| `TOOL_TIMEOUT_S` | `15` | Per-attempt wall-clock timeout in seconds for tools |
| `MAX_RETRIES` | `2` | Retry count per tool step after initial attempt (max 3 attempts) |
| `MIN_SOURCE_SCORE` | `0.35` | Minimum relevance score required by `filter_sources` |

---

## Usage

### CLI Flags

| Flag | Description |
|---|---|
| `-q`, `--query` | Research question to answer (prompts interactively if omitted) |
| `--json-out` | Write the `FinalAnswer` Pydantic payload to a JSON file |
| `--simulate-failure` | Inject a failure (`tool:mode`, e.g. `web_search:timeout`, `rag_search:error`, `web_search:malformed`) |
| `--reindex` | Force ChromaDB re-ingestion of `data/docs/` (exits early if `-q` is omitted) |

### Examples

```powershell
# Standard research query
python main.py -q "Compare the top 3 open-source vector databases for a startup building RAG products."

# Save structured JSON report
python main.py -q "Compare different approaches to adding memory in an AI support agent." --json-out eval/samples/custom_out.json

# Simulate a Tavily timeout (local RAG evidence still flows to synthesis)
python main.py -q "What are the main production reliability risks when deploying AI agents with external search tools?" --simulate-failure web_search:timeout

# Rebuild the local ChromaDB index after editing data/docs/
python main.py --reindex
```

### Output Contract (`FinalAnswer`)

Every run returns a validated `FinalAnswer` object rendered to the terminal via `rich` and optionally saved via `--json-out`:

```json
{
  "question": "...",
  "short_answer": "Concise 2-4 sentence grounded answer [1][2].",
  "key_findings": ["Finding backed by retrieved evidence [1]."],
  "sources": [
    {
      "title": "Source Title",
      "url": "https://... or local://doc.md#chunk-0",
      "snippet": "...",
      "score": 0.85,
      "tool": "web_search"
    }
  ],
  "confidence": "medium",
  "limitations": ["Explicit tool failures, injection scrubbing, or coverage gaps."],
  "next_steps": ["Concrete verification or follow-up actions."]
}
```

---

## Testing & Evaluation

### Offline Unit Tests

Runs completely offline with mocked LLM/Tavily clients and temporary ChromaDB directories:

```powershell
python -m unittest discover -s tests -v
```

Covers all **11** unit tests in [tests/test_agent.py](tests/test_agent.py): planner JSON repair and fallback, markdown chunking boundaries, URL/hash deduplication, low-score and boilerplate rejection, title/snippet prompt-injection scrubbing, executor retries/fatal-error fast-fail/step isolation, malformed tool payload rejection, offline ChromaDB ingestion/query, citation index remapping, and confidence guardrails.

### End-to-End Evaluation Suite

```powershell
python eval/run_eval.py
```

Runs the 6 scenarios in [eval/queries.json](eval/queries.json) and writes per-query outputs to `eval/samples/` and summary metrics to `eval/results/latest_eval.json`:

| ID | Scenario | Expected Verification | Sample Output |
|---|---|---|---|
| `q1_vector_dbs` | Open-source vector DBs for RAG | Combines `rag_search` + `web_search`, filters off-topic KB docs | [q1_vector_dbs.json](eval/samples/q1_vector_dbs.json) |
| `q2_indian_hrtech` | 5 Indian B2B HR-tech SaaS startups | Merges internal brief with live positioning citations | [q2_indian_hrtech.json](eval/samples/q2_indian_hrtech.json) |
| `q3_multi_agent_support` | Multi-agent vs single-agent support | Balances architectural tradeoffs with citations | [q3_multi_agent_support.json](eval/samples/q3_multi_agent_support.json) |
| `q4_agent_memory` | Memory patterns in AI support agents | Contrasts sliding window, summary, entity, and vector memory | [q4_agent_memory.json](eval/samples/q4_agent_memory.json) |
| `q5_partial_failure_web_timeout` | Simulated `web_search:timeout` | Retries, keeps `rag_search`, caps confidence `< high`, discloses error | [q5_partial_failure_web_timeout.json](eval/samples/q5_partial_failure_web_timeout.json) |
| `q6_total_failure_graceful` | Simulated `web_search` + `rag_search` errors | Returns `confidence="low"`, `sources=[]`, zero fabricated claims | [q6_total_failure_graceful.json](eval/samples/q6_total_failure_graceful.json) |

See [eval/eval_report.md](eval/eval_report.md) for detailed findings and current gaps.

---

## Design Decisions & Tradeoffs

- **Why a bounded agent workflow instead of a single LLM call or ReAct loop?**
  A single LLM call has no access to local markdown briefs or recent external facts, and a single-query RAG wrapper cannot split multi-part questions across internal and live web sources. A bounded `Plan -> Execute -> Filter -> Synthesize` loop provides deliberate per-step tool routing without the unpredictable token spend and termination risk of unbounded ReAct loops.
- **Tool choices (`rag_search` + `web_search`)**:
  `rag_search` queries a persistent local ChromaDB collection over `data/docs/` (~130 ms locally with `LocalHashEmbeddingFunction`, zero external embedding spend; switchable to `text-embedding-3-small` via `EMBEDDING_PROVIDER=openai`). `web_search` uses Tavily to obtain pre-extracted snippets, titles, URLs, and relevance scores rather than maintaining brittle HTML scrapers.
- **Handling bad tool results and failures**:
  Every tool runs under a `15s` `ThreadPoolExecutor` timeout and retries up to `2` times with exponential backoff, breaking immediately on `401` or `insufficient_quota` errors (`is_fatal_api_error`). One failed step never aborts the run; remaining steps complete, errors are surfaced in `limitations`, and total outages or missing LLM keys degrade to deterministic `low`-confidence modes (`_no_source_answer` or `_fallback_excerpt_answer`).
- **Reducing hallucinations & prompt injection**:
  The synthesizer prompt instructs the model to treat snippets as untrusted data and cite by index (`[1]`, `[2]`). Because the model outputs `cited_source_indices` instead of raw URLs, URLs and scores cannot be fabricated. `_sanitize_snippet` strips common prompt-injection markers prior to synthesis, and `_apply_confidence_guardrails` overrides overly optimistic model confidence ratings.
- **Key tradeoffs**:
  - *Plain Python vs. LangGraph*: Explicit Python orchestration is simpler to trace, debug, and unit-test for a 2-tool system than introducing framework abstractions.
  - *Local feature-hashing vs. neural embeddings by default*: Avoids external embedding API costs and ~90 MB ONNX downloads, at the expense of weaker synonym recall (e.g., `"retention"` vs. `"attrition"`).
  - *Sequential step execution vs. async fan-out*: Sequential execution produces deterministic logs and simpler error attribution at the cost of ~1–2s extra latency on multi-step plans.

---

## Production Readiness & Monitoring

To move from a local CLI to a multi-user production service:

1. **Async step fan-out + circuit breakers**: Execute independent `PlanStep` items concurrently via `asyncio` and trip per-tool circuit breakers during upstream Tavily/LLM degradation.
2. **Tool response caching**: Cache normalized `(tool, query)` results in Redis or SQLite with short TTLs to cut Tavily latency and API spend.
3. **Hybrid retrieval + reranking**: Combine BM25 lexical search with dense embeddings and a cross-encoder reranker in `rag_search`.
4. **Faithfulness verification**: Add a lightweight entailment/judge pass before serving `"high"` confidence responses.
5. **Service layer**: Wrap `run_research()` in FastAPI with SSE progress streaming and per-caller rate limits.

### Observability Signals

Every run writes structured events to `logs/trace_<run_id>.jsonl` (`run_started`, `plan_created`, `plan_validation_error`, `plan_fallback_used`, `step_completed`, `step_retry`, `step_failed`, `sources_filtered`, `synthesis_completed`, `synthesis_no_sources`, `run_finished`):

- **Latency**: p50/p95 `run_finished.total_latency_ms` and per-tool `step_completed.latency_ms`.
- **Reliability**: `step_failed`, `step_retry`, `plan_validation_error`, and `plan_fallback_used` rates.
- **Retrieval health**: Filter drop ratios (`removed_low_score`, `removed_duplicates`, `removed_noisy`), `sanitized_injections` spikes, and `confidence` distribution.
- **Cost**: Prompt/completion token counts logged on planner and synthesizer completions alongside Tavily call counts.

---

## Known Limitations

- If `.env` lacks a funded `OPENAI_API_KEY` (e.g. `429 insufficient_quota`), live runs fall back deterministically to the 2-step plan and raw-excerpt synthesis (`confidence="low"`). Full LLM planning and prose synthesis require a funded OpenAI key or compatible endpoint via `OPENAI_BASE_URL` (tested offline with mocks in `tests/test_agent.py`).
- Default `LocalHashEmbeddingFunction` uses lexical 512-dim hashing, so synonyms without overlapping tokens score lower unless `EMBEDDING_PROVIDER=openai` is configured.
- CLI runs are stateless across invocations and do not persist conversational follow-up memory.
