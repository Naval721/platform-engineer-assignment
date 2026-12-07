"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_str(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _env_float(key: str, default: str) -> float:
    return float(os.getenv(key, default))


def _env_nonneg_int(key: str, default: str) -> int:
    return max(0, int(os.getenv(key, default)))


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = field(default_factory=lambda: _env_str("OPENAI_API_KEY"))
    openai_base_url: str = field(default_factory=lambda: _env_str("OPENAI_BASE_URL"))
    tavily_api_key: str = field(default_factory=lambda: _env_str("TAVILY_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env_str("LLM_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(default_factory=lambda: _env_str("EMBEDDING_MODEL", "text-embedding-3-small"))
    embedding_provider: str = field(default_factory=lambda: _env_str("EMBEDDING_PROVIDER", "local_hash"))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT_S", "30"))
    tool_timeout_s: float = field(default_factory=lambda: _env_float("TOOL_TIMEOUT_S", "15"))
    max_retries: int = field(default_factory=lambda: _env_nonneg_int("MAX_RETRIES", "2"))
    min_source_score: float = field(default_factory=lambda: _env_float("MIN_SOURCE_SCORE", "0.35"))
    docs_dir: Path = PROJECT_ROOT / "data" / "docs"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma_db"
    logs_dir: Path = PROJECT_ROOT / "logs"


def get_settings() -> Settings:
    return Settings()
