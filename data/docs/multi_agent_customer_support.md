# Multi-Agent vs Single-Agent for Customer Support Automation

Most support bots start as one LLM agent with FAQ search and a few ticket tools. Teams usually explore splitting into multiple agents once workflows branch across billing disputes, refunds, technical debugging, and compliance escalations.

## Where multi-agent helps
- Narrower prompts and toolsets: Splitting Triage, Billing, Technical Support, and Escalation keeps each system prompt short and reduces tool-selection mistakes.
- Least-privilege isolation: Risky actions like `issue_refund` can live only on the Billing agent with stricter checks.
- Isolated evals: Each sub-agent can be benchmarked separately without breaking unrelated flows.

## Where multi-agent hurts
- Extra latency and token spend: Every handoff between router and specialist adds another LLM round-trip and re-sends context.
- State sync bugs: Dropped ticket context or ping-pong routing loops frustrate customers.
- Harder debugging: Following a failed run across async hops requires trace correlation IDs end to end.

## Rule of thumb
Stick with a single clean agent backed by deterministic routing/state until you pass roughly 8-10 tools or hit strict compliance boundaries.
