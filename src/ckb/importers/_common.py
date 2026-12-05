"""Helpers shared by importers."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ..models import Turn


def read_conversations_json(path: Path) -> Any:
    """Read `conversations.json` from a file, a folder, or the export .zip itself."""
    path = Path(path)
    if path.is_dir():
        path = path / "conversations.json"
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.endswith("conversations.json")]
            if not names:
                raise FileNotFoundError(f"No conversations.json inside {path}")
            with zf.open(names[0]) as fh:
                return json.load(fh)
    if not path.exists():
        raise FileNotFoundError(f"Export file not found: {path}")
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def epoch_to_iso(value: Any) -> Optional[str]:
    """Convert a Unix timestamp (as used by ChatGPT exports) to an ISO string."""
    if value in (None, ""):
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return str(value)


def build_turns(messages: list[tuple[str, str]]) -> list[Turn]:
    """Group a flat list of (role, text) messages into turns.

    A new turn starts at each user message. Consecutive messages from the same
    side are joined, and any assistant text before the first user message is
    attached to an empty first turn so nothing is lost.
    """
    turns: list[Turn] = []
    current_user: list[str] = []
    current_ai: list[str] = []

    def flush() -> None:
        if current_user or current_ai:
            turns.append(
                Turn(
                    index=len(turns) + 1,
                    user="\n\n".join(current_user).strip(),
                    assistant="\n\n".join(current_ai).strip(),
                )
            )

    for role, text in messages:
        text = (text or "").strip()
        if not text:
            continue
        if role == "user":
            if current_ai:  # an AI reply has been collected: close the turn
                flush()
                current_user, current_ai = [], []
            current_user.append(text)
        else:
            current_ai.append(text)
    flush()
    return turns
