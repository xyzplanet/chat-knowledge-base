"""Importer for ChatGPT data exports (Settings > Data controls > Export data).

ChatGPT stores each conversation as a tree of message nodes, because you can
edit a message and branch the conversation:

    {
      "id": "...", "title": "...",
      "create_time": 1764244620.0, "update_time": ...,
      "current_node": "<id of the last message on the branch you were viewing>",
      "mapping": {
        "<node id>": {
          "message": {"author": {"role": "user" | "assistant" | "system" | "tool"},
                      "content": {"content_type": "text", "parts": ["..."]}},
          "parent": "<node id>", "children": ["<node id>", ...]
        }
      }
    }

We keep only the branch you last saw: start at `current_node` and walk up
through the parents. System and tool messages are skipped in v0.1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ..models import Conversation
from ._common import build_turns, epoch_to_iso, read_conversations_json


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content") or {}
    parts = content.get("parts")
    if isinstance(parts, list):
        texts = [p for p in parts if isinstance(p, str)]
        # Some parts are dicts (images, files); keep text inside them if present
        texts += [p.get("text", "") for p in parts if isinstance(p, dict)]
        return "\n\n".join(t for t in texts if t)
    if isinstance(content.get("text"), str):
        return content["text"]
    return ""


def _main_branch(mapping: dict[str, Any], current: Optional[str]) -> list[dict[str, Any]]:
    """Return the messages on the current branch, oldest first."""
    if not current or current not in mapping:
        # Fall back to the most recent leaf node
        leaves = [k for k, v in mapping.items() if not v.get("children")]
        current = leaves[-1] if leaves else None

    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    node_id = current
    while node_id and node_id in mapping and node_id not in seen:
        seen.add(node_id)
        node = mapping[node_id]
        if node.get("message"):
            chain.append(node["message"])
        node_id = node.get("parent")
    chain.reverse()
    return chain


def load(path: Path) -> list[Conversation]:
    data = read_conversations_json(path)
    if isinstance(data, dict):
        data = data.get("conversations", [])

    conversations: list[Conversation] = []
    for raw in data:
        mapping = raw.get("mapping") or {}
        pairs: list[tuple[str, str]] = []
        for message in _main_branch(mapping, raw.get("current_node")):
            role = ((message.get("author") or {}).get("role") or "").lower()
            if role not in ("user", "assistant"):
                continue
            pairs.append((role, _message_text(message)))

        conversations.append(
            Conversation(
                id=str(raw.get("id") or raw.get("conversation_id") or ""),
                source="chatgpt",
                title=raw.get("title") or "Untitled",
                created_at=epoch_to_iso(raw.get("create_time")),
                updated_at=epoch_to_iso(raw.get("update_time")),
                turns=build_turns(pairs),
            )
        )
    return conversations
