"""Importer for Claude data exports (Settings > Privacy > Export data).

Expected shape of `conversations.json` (a list of conversations):

    {
      "uuid": "...",
      "name": "Conversation title",
      "created_at": "2026-11-27T11:57:00Z",
      "updated_at": "...",
      "chat_messages": [
        {"sender": "human" | "assistant",
         "text": "...",                        # older exports
         "content": [{"type": "text", "text": "..."}, ...],   # newer exports
         "created_at": "..."}
      ]
    }

Export formats change without notice, so this importer is deliberately
tolerant: unknown fields are ignored and missing ones fall back sensibly.
Tool calls, search results and attachments are skipped in v0.1; only the
visible text of each message is kept.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..models import Conversation
from ._common import build_turns, read_conversations_json


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        text = "\n\n".join(p for p in parts if p)
        if text.strip():
            return text
    return message.get("text") or ""


def _role(message: dict[str, Any]) -> str:
    sender = (message.get("sender") or message.get("role") or "").lower()
    return "user" if sender in ("human", "user") else "assistant"


def load(path: Path) -> list[Conversation]:
    data = read_conversations_json(path)
    if isinstance(data, dict):  # some exports wrap the list
        data = data.get("conversations", [])

    conversations: list[Conversation] = []
    for raw in data:
        messages = raw.get("chat_messages") or raw.get("messages") or []
        pairs = [(_role(m), _message_text(m)) for m in messages if isinstance(m, dict)]
        conversations.append(
            Conversation(
                id=str(raw.get("uuid") or raw.get("id") or ""),
                source="claude",
                title=raw.get("name") or raw.get("title") or "Untitled",
                created_at=raw.get("created_at"),
                updated_at=raw.get("updated_at"),
                turns=build_turns(pairs),
            )
        )
    return conversations
