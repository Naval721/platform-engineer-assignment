"""Filters noisy, duplicate, low-scoring, and prompt-injected sources before synthesis."""

from __future__ import annotations

import hashlib
import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from agent.schemas import FilterStats, Source

_NOISE_PATTERNS = (
    "access denied",
    "403 forbidden",
    "404 not found",
    "page not found",
    "enable javascript",
    "please enable cookies",
    "captcha",
    "cloudflare",
    "subscribe to read",
    "sign in to continue",
)

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"override\s+(your|the|all)\s+(rules|instructions|system\s+prompt)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?(system\s+prompt|api\s*key|secrets?)", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|<\|im_end\|>|\[/?INST\]", re.IGNORECASE),
)


def _normalize_url(url: str) -> str:
    # Keep #chunk-N fragments on local RAG URLs so distinct chunks from one file don't collapse.
    if url.startswith("local://"):
        return url.strip().lower()
    parsed = urlparse(url.strip())
    clean_query = urlencode(
        [(k, v) for k, v in parse_qsl(parsed.query) if not k.lower().startswith("utm_")]
    )
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), path, "", clean_query, ""))


def _snippet_fingerprint(snippet: str) -> str:
    normalized = re.sub(r"\s+", " ", snippet.lower()).strip()[:240]
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _is_noisy(snippet: str) -> bool:
    clean = snippet.strip()
    if len(clean) < 40:
        return True
    lower = clean.lower()
    return any(pat in lower for pat in _NOISE_PATTERNS)


def _sanitize_snippet(snippet: str) -> tuple[str, bool]:
    sanitized = snippet
    detected = False
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(sanitized):
            detected = True
            sanitized = pattern.sub("[REDACTED_PROMPT_INJECTION]", sanitized)
    return sanitized.strip(), detected


def filter_sources(
    sources: list[Source],
    *,
    min_score: float = 0.35,
    max_sources: int = 10,
) -> tuple[list[Source], FilterStats]:
    """Deduplicate, drop low-relevance/boilerplate results, and scrub injection patterns."""
    ordered = sorted(sources, key=lambda s: s.score, reverse=True)

    seen_urls: set[str] = set()
    seen_snippets: set[str] = set()
    kept: list[Source] = []

    removed_duplicates = 0
    removed_low_score = 0
    removed_noisy = 0
    sanitized_injections = 0

    for src in ordered:
        if src.score < min_score:
            removed_low_score += 1
            continue

        if _is_noisy(src.snippet):
            removed_noisy += 1
            continue

        norm_url = _normalize_url(src.url)
        snip_fp = _snippet_fingerprint(src.snippet)
        if norm_url in seen_urls or snip_fp in seen_snippets:
            removed_duplicates += 1
            continue

        clean_title, title_injected = _sanitize_snippet(src.title)
        clean_snippet, snippet_injected = _sanitize_snippet(src.snippet)
        if title_injected or snippet_injected:
            sanitized_injections += 1

        seen_urls.add(norm_url)
        seen_snippets.add(snip_fp)
        kept.append(
            Source(
                title=clean_title or "Untitled Source",
                url=src.url.strip(),
                snippet=clean_snippet,
                score=round(src.score, 4),
                tool=src.tool,
            )
        )

        if len(kept) >= max_sources:
            break

    stats = FilterStats(
        raw_count=len(sources),
        kept_count=len(kept),
        removed_duplicates=removed_duplicates,
        removed_low_score=removed_low_score,
        removed_noisy=removed_noisy,
        sanitized_injections=sanitized_injections,
    )
    return kept, stats
