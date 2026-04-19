"""Progress journal — Ledger-style optimization history."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class Journal:
    """Append-only optimization journal for tracking progress over time."""

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self._journal_file = workspace / "journal.jsonl"

    def log(self, event: str, data: dict[str, Any] | None = None):
        """Append a journal entry."""
        self.workspace.mkdir(parents=True, exist_ok=True)

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "data": data or {},
        }

        with open(self._journal_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def read(self, last_n: int | None = None) -> list[dict[str, Any]]:
        """Read journal entries."""
        if not self._journal_file.exists():
            return []

        entries = []
        for line in self._journal_file.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

        if last_n:
            return entries[-last_n:]
        return entries
