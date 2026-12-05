"""Remember which conversations have been processed, so reruns only handle new ones."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .models import Conversation


class State:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, dict] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    @staticmethod
    def _key(conversation: Conversation) -> str:
        return f"{conversation.source}:{conversation.id}"

    def status(self, conversation: Conversation) -> str:
        """'new', 'updated' (changed since last run) or 'done'."""
        record: Optional[dict] = self.data.get(self._key(conversation))
        if record is None:
            return "new"
        if record.get("updated_at") != conversation.updated_at:
            return "updated"
        return "done"

    def mark_done(self, conversation: Conversation, notes: list[Path]) -> None:
        self.data[self._key(conversation)] = {
            "title": conversation.title,
            "updated_at": conversation.updated_at,
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "notes": [str(p) for p in notes],
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
