"""Writes per-run JSONL trace events for debugging and latency inspection."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.config import get_settings


class TraceLogger:
    def __init__(self, logs_dir: Path | None = None, run_id: str | None = None) -> None:
        cfg = get_settings()
        self.logs_dir = logs_dir or cfg.logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        short_id = run_id or uuid.uuid4().hex[:8]
        self.run_id = f"{ts}_{short_id}"
        self.log_path = self.logs_dir / f"trace_{self.run_id}.jsonl"
        self.events: list[dict[str, Any]] = []

    def log(self, event: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        record = {
            "run_id": self.run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "data": data or {},
        }
        self.events.append(record)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return record
