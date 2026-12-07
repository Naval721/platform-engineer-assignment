"""Shared LLM client setup, JSON fence stripping, and fatal API error checks."""

from __future__ import annotations

import re

from openai import OpenAI

from agent.config import Settings

_FATAL_ERROR_MARKERS = (
    "insufficient_quota",
    "no credits remaining",
    "invalid_api_key",
    "401",
)


def build_openai_client(cfg: Settings) -> OpenAI:
    # Local OpenAI-compatible servers (e.g. Ollama) often ignore the API key,
    # while the SDK still requires a non-empty string.
    api_key = cfg.openai_api_key or ("local" if cfg.openai_base_url else "")
    return OpenAI(
        api_key=api_key,
        base_url=cfg.openai_base_url or None,
        timeout=cfg.llm_timeout_s,
    )


def strip_json_fences(raw: str) -> str:
    """Pull raw JSON out of ```json ... ``` blocks when a model wraps its response."""
    text = raw.strip()
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def is_fatal_api_error(err: Exception | str) -> bool:
    """Return True for auth or billing failures that will not succeed on retry."""
    msg = str(err).lower()
    return any(marker in msg for marker in _FATAL_ERROR_MARKERS)
