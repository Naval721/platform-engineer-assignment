# Evaluation Checklist for a Research Agent

Evaluating a research agent means checking both retrieval behavior and output grounding:

1. Tool routing: Did the planner use `rag_search` for internal docs and `web_search` for current external facts?
2. Filter precision: How many retrieved chunks/URLs pass the relevance cutoff vs get dropped as noise or duplicates?
3. Citation grounding: Are key findings backed by kept sources with no made-up URLs or stats?
4. Failure degradation: On tool timeout, malformed JSON, or zero surviving sources, does the agent drop confidence and list the gap instead of guessing?
5. Cost and latency: Log per-step latency and prompt/completion token counts on every run.
