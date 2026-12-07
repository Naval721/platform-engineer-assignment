"""Runs the full research pipeline: plan -> execute -> filter -> synthesize."""

from __future__ import annotations

import time
from dataclasses import dataclass

from agent.config import Settings, get_settings
from agent.executor import execute_plan
from agent.filter import filter_sources
from agent.logger import TraceLogger
from agent.planner import create_plan
from agent.schemas import FilterStats, FinalAnswer, Plan, Source, StepResult
from agent.synthesizer import synthesize_answer


@dataclass
class ResearchRun:
    plan: Plan
    step_results: list[StepResult]
    raw_sources: list[Source]
    filtered_sources: list[Source]
    filter_stats: FilterStats
    final_answer: FinalAnswer
    trace_path: str
    total_latency_ms: float


def run_research(
    question: str,
    *,
    settings: Settings | None = None,
    simulate_failures: dict[str, str] | None = None,
) -> ResearchRun:
    if not question or not question.strip():
        raise ValueError("Research question cannot be empty.")
    cfg = settings or get_settings()
    logger = TraceLogger(logs_dir=cfg.logs_dir)
    t0 = time.perf_counter()

    logger.log("run_started", {"question": question, "model": cfg.llm_model})

    plan = create_plan(question, settings=cfg, logger=logger)
    step_results, raw_sources = execute_plan(
        plan,
        settings=cfg,
        logger=logger,
        simulate_failures=simulate_failures,
    )
    filtered_sources, filter_stats = filter_sources(
        raw_sources,
        min_score=cfg.min_source_score,
    )
    logger.log("sources_filtered", filter_stats.model_dump())

    final_answer = synthesize_answer(
        question,
        step_results,
        filtered_sources,
        filter_stats,
        settings=cfg,
        logger=logger,
    )

    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    logger.log(
        "run_finished",
        {
            "total_latency_ms": total_ms,
            "confidence": final_answer.confidence,
            "source_count": len(final_answer.sources),
        },
    )

    return ResearchRun(
        plan=plan,
        step_results=step_results,
        raw_sources=raw_sources,
        filtered_sources=filtered_sources,
        filter_stats=filter_stats,
        final_answer=final_answer,
        trace_path=str(logger.log_path),
        total_latency_ms=total_ms,
    )
