"""Importer for Gemini (Google Takeout) exports: not implemented yet.

Takeout delivers Gemini activity as HTML rather than JSON, and the structure
is not documented. Implement this once a real export has been inspected.
"""

from __future__ import annotations

from pathlib import Path

from ..models import Conversation


def load(path: Path) -> list[Conversation]:
    raise NotImplementedError(
        "The Gemini importer is not implemented yet. Export your data with "
        "Google Takeout (Gemini Apps only) and inspect the HTML structure first."
    )
