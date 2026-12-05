"""Importers convert each platform's export into a list of `Conversation` objects."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..models import Conversation
from . import chatgpt, claude, gemini

IMPORTERS: dict[str, Callable[[Path], list[Conversation]]] = {
    "claude": claude.load,
    "chatgpt": chatgpt.load,
    "gemini": gemini.load,
}


def load_conversations(source: str, path: Path) -> list[Conversation]:
    try:
        importer = IMPORTERS[source]
    except KeyError:
        raise ValueError(
            f"Unknown source '{source}'. Choose one of: {', '.join(IMPORTERS)}"
        ) from None
    conversations = importer(path)
    return [c for c in conversations if not c.is_empty()]
