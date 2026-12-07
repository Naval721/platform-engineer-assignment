# Memory Patterns in AI Support Agents

Support agents usually mix four memory layers instead of stuffing raw chat transcripts into the prompt:

1. Sliding window (short-term working memory): Keeps the last N turns verbatim. Simple and lossless for recent messages, but token cost grows with window size and early constraints fall off.
2. Rolling summarization: Compresses older turns into a running summary block. Bounds context length on long tickets, though lossy summaries can drop exact order IDs, error codes, or dates.
3. Structured session state (entity memory): Tracks explicit key-value slots like `customer_tier`, `order_id`, `verification_status`, and `open_issue`. Deterministic and audit-friendly so key identifiers don't get summarized away.
4. Long-term episodic / semantic memory (vector store): Stores past resolved tickets and preferences retrieved by similarity when a new session starts. Helps personalize repeat tickets, but needs strict tenant isolation and recency decay so stale or wrong-customer context doesn't leak.
