"""Pydantic models for plans, tool results, filter stats, and final output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    id: int = Field(..., ge=1, description="1-based step number")
    goal: str = Field(..., min_length=3, description="What this step is trying to find")
    tool: Literal["web_search", "rag_search"]
    query: str = Field(..., min_length=2, description="Search query passed to the tool")


class Plan(BaseModel):
    steps: list[PlanStep] = Field(..., min_length=1, max_length=5)


class Source(BaseModel):
    title: str
    url: str
    snippet: str
    score: float = 0.0
    tool: Literal["web_search", "rag_search"] = "web_search"


class StepResult(BaseModel):
    step_id: int
    goal: str
    tool: Literal["web_search", "rag_search"]
    query: str
    status: Literal["success", "empty", "failed"]
    sources: list[Source] = Field(default_factory=list)
    error: str | None = None
    attempts: int = 1
    latency_ms: float = 0.0


class FilterStats(BaseModel):
    raw_count: int
    kept_count: int
    removed_duplicates: int
    removed_low_score: int
    removed_noisy: int
    sanitized_injections: int


class FinalAnswer(BaseModel):
    question: str
    short_answer: str
    key_findings: list[str]
    sources: list[Source]
    confidence: Literal["high", "medium", "low"]
    limitations: list[str]
    next_steps: list[str]
