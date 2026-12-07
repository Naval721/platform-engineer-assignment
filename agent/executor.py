"""Executes plan steps with retries, exponential backoff, and per-step isolation."""

from __future__ import annotations

import time
from typing import Callable

from agent.config import Settings, get_settings
from agent.llm import is_fatal_api_error
from agent.logger import TraceLogger
from agent.schemas import Plan, PlanStep, Source, StepResult
from agent.tools import ToolExecutionError, rag_search, web_search

ToolFn = Callable[..., list[Source]]


def _execute_single_step(
    step: PlanStep,
    *,
    settings: Settings,
    logger: TraceLogger | None,
    tool_registry: dict[str, ToolFn],
    simulate_failures: dict[str, str] | None = None,
) -> StepResult:
    tool_fn = tool_registry.get(step.tool)
    if tool_fn is None:
        return StepResult(
            step_id=step.id,
            goal=step.goal,
            tool=step.tool,
            query=step.query,
            status="failed",
            error=f"Unknown tool: {step.tool}",
            attempts=1,
            latency_ms=0.0,
        )

    sim_mode = (simulate_failures or {}).get(step.tool)
    max_attempts = settings.max_retries + 1
    attempts_used = 0
    last_error: str | None = None
    start = time.perf_counter()

    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        try:
            kwargs: dict[str, object] = {"settings": settings}
            if sim_mode:
                kwargs["simulate_failure"] = sim_mode
            sources = tool_fn(step.query, **kwargs)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
            status = "success" if sources else "empty"
            if logger:
                logger.log(
                    "step_completed",
                    {
                        "step_id": step.id,
                        "tool": step.tool,
                        "query": step.query,
                        "status": status,
                        "attempts": attempt,
                        "result_count": len(sources),
                        "latency_ms": elapsed_ms,
                    },
                )
            return StepResult(
                step_id=step.id,
                goal=step.goal,
                tool=step.tool,
                query=step.query,
                status=status,
                sources=sources,
                attempts=attempt,
                latency_ms=elapsed_ms,
            )
        except ToolExecutionError as exc:
            last_error = str(exc)
        except Exception as exc:
            last_error = f"Unexpected tool error: {exc}"

        if logger:
            logger.log(
                "step_retry",
                {
                    "step_id": step.id,
                    "tool": step.tool,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "error": last_error,
                },
            )
        if attempt < max_attempts:
            if last_error and is_fatal_api_error(last_error):
                break
            time.sleep(0.5 * (2 ** (attempt - 1)))

    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    if logger:
        logger.log(
            "step_failed",
            {
                "step_id": step.id,
                "tool": step.tool,
                "query": step.query,
                "attempts": attempts_used,
                "error": last_error,
                "latency_ms": elapsed_ms,
            },
        )
    return StepResult(
        step_id=step.id,
        goal=step.goal,
        tool=step.tool,
        query=step.query,
        status="failed",
        error=last_error,
        attempts=attempts_used,
        latency_ms=elapsed_ms,
    )


def execute_plan(
    plan: Plan,
    *,
    settings: Settings | None = None,
    logger: TraceLogger | None = None,
    tool_registry: dict[str, ToolFn] | None = None,
    simulate_failures: dict[str, str] | None = None,
) -> tuple[list[StepResult], list[Source]]:
    """Run each step in order and collect results without letting one failure abort the run."""
    cfg = settings or get_settings()
    registry = tool_registry or {
        "web_search": web_search,
        "rag_search": rag_search,
    }

    results: list[StepResult] = []
    all_sources: list[Source] = []

    for step in plan.steps:
        step_result = _execute_single_step(
            step,
            settings=cfg,
            logger=logger,
            tool_registry=registry,
            simulate_failures=simulate_failures,
        )
        results.append(step_result)
        all_sources.extend(step_result.sources)

    return results, all_sources
