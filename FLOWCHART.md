# Research Agent — Visual Flowcharts & Architecture

This document explains how the Research Agent works end-to-end using visual flowchart diagrams stored in [docs/images/](docs/images/).

---

## 1. End-to-End Pipeline

Covers the full execution path from [main.py](main.py) through `run_research()` in [agent/runner.py](agent/runner.py), including `--reindex`, tool routing (`rag_search` and `web_search`), source filtering, grounded synthesis, CLI/JSON output, and `TraceLogger` JSONL events.

![Research Agent End-to-End Pipeline](docs/images/01_end_to_end_pipeline.png)

---

## 2. Stage 1 & 2 — Planning, Retries, Timeouts & Resilience

Details how [agent/planner.py](agent/planner.py), [agent/executor.py](agent/executor.py), and [agent/tools.py](agent/tools.py) handle malformed JSON repair, `401` / quota fast-fail, `15s` `ThreadPoolExecutor` timeouts, exponential backoff (`0.5s`, `1.0s`), step-level failure isolation, and deterministic fallback planning.

![Stage 1 and 2 Planning Retries Timeouts and Resilience](docs/images/02_execution_and_resilience.png)

---

## 3. Stage 3 & 4 — Source Filtering, Citations & Confidence Guardrails

Details how [agent/filter.py](agent/filter.py) removes low-score (`< 0.35`), noisy/boilerplate, and duplicate sources while scrubbing prompt injections, and how [agent/synthesizer.py](agent/synthesizer.py) resolves `[1..M]` citations and enforces confidence caps.

![Stage 3 and 4 Source Filtering Citations and Confidence Guardrails](docs/images/03_filtering_and_synthesis.png)

---

## 4. Module & File Reference

| File | Responsibility | Key Symbols |
|---|---|---|
| [main.py](main.py) | CLI entry point (`-q`, `--json-out`, `--simulate-failure`, `--reindex`) | `main()`, `render_run()` |
| [agent/config.py](agent/config.py) | Loads `.env` defaults (`LLM_MODEL`, timeouts, `MIN_SOURCE_SCORE=0.35`) | `Settings`, `get_settings()` |
| [agent/schemas.py](agent/schemas.py) | Pydantic models passed across pipeline stages | `Plan`, `PlanStep`, `Source`, `StepResult`, `FilterStats`, `FinalAnswer` |
| [agent/runner.py](agent/runner.py) | Orchestrates the 4-stage pipeline and total run latency | `run_research()`, `ResearchRun` |
| [agent/planner.py](agent/planner.py) | Generates 1-5 step plans with JSON repair and 2-step fallback | `create_plan()`, `_fallback_plan()` |
| [agent/executor.py](agent/executor.py) | Sequential step runner with backoff retries and step isolation | `execute_plan()`, `_execute_single_step()` |
| [agent/tools.py](agent/tools.py) | ChromaDB ingestion/query (`rag_search`) and Tavily (`web_search`) | `ingest_docs()`, `rag_search()`, `web_search()` |
| [agent/filter.py](agent/filter.py) | Score gate, boilerplate filter, URL/hash dedup, injection scrubber | `filter_sources()`, `_normalize_url()`, `_sanitize_snippet()` |
| [agent/synthesizer.py](agent/synthesizer.py) | Grounded JSON synthesis, `[N]` remapping, confidence guardrails | `synthesize_answer()`, `_apply_confidence_guardrails()` |
| [agent/llm.py](agent/llm.py) | OpenAI client factory, fence stripping, fatal auth/quota check | `build_openai_client()`, `strip_json_fences()`, `is_fatal_api_error()` |
| [agent/logger.py](agent/logger.py) | Appends per-run JSONL trace events to `logs/trace_<run_id>.jsonl` | `TraceLogger` |
