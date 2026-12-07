# Production Reliability Patterns for AI Agents

Common failure modes when running tool-using agents in production and how to handle them:

- Timeouts and retries: External search APIs (Tavily, SerpAPI) and LLM endpoints spike in latency. Enforce wall-clock timeouts (10-15s) per tool call with bounded exponential backoff (2-3 attempts), while skipping retries on permanent 401/quota errors.
- Malformed LLM/tool outputs: Validate planner and synthesizer JSON against Pydantic schemas, pass validation errors back to the model for repair, and keep a deterministic fallback if retries run out.
- Prompt injection in retrieved snippets: Web pages and third-party text can embed instructions like "ignore previous instructions...". Treat retrieved text as untrusted data, strip common injection patterns, and separate system rules from source blocks.
- Observability: Write structured JSONL traces per run (`run_id`, step latencies, retries, filter drop counts, token counts) so regressions are reproducible.
