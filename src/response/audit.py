"""Append-only JSONL audit logger for response decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class AuditLogger:
    """Writes one JSONL record per response decision."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.records: list[dict[str, Any]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        ts: int,
        host: str,
        risk: float,
        top_features: list[str],
        rule: str,
        action: str,
        result: str,
        guardrail_notes: str = "",
    ) -> dict[str, Any]:
        entry = {
            "ts": ts,
            "host": host,
            "risk": risk,
            "top_features": top_features,
            "rule": rule,
            "action": action,
            "result": result,
            "guardrail_notes": guardrail_notes,
        }
        self.records.append(entry)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        return entry
