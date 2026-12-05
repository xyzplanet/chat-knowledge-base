"""Data models shared across the pipeline.

Every importer converts its platform's export into `Conversation` objects, so
the classifier and writer only ever deal with one format.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Conversations (output of the importers)
# ---------------------------------------------------------------------------


@dataclass
class Turn:
    """One turn = one user message plus the AI reply (or replies) that follow it."""

    index: int  # 1-based
    user: str
    assistant: str


@dataclass
class Conversation:
    id: str
    source: str  # "claude" | "chatgpt" | "gemini"
    title: str
    created_at: Optional[str]  # ISO 8601 string, if the export provides one
    updated_at: Optional[str]
    turns: list[Turn] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not any(t.user.strip() or t.assistant.strip() for t in self.turns)


# ---------------------------------------------------------------------------
# Classification result (output of the LLM, validated with pydantic)
# ---------------------------------------------------------------------------

VALID_TOPIC_CODES = {10, 20, 30, 40, 50, 60}
VALID_NATURE_CODES = {1, 2, 3, 4}


class Segment(BaseModel):
    """One topic segment, as described in the classification prompt."""

    model_config = ConfigDict(extra="allow")

    segment_id: int
    turn_start: int
    turn_end: int
    language: str = ""  # optional, if your prompt asks for it
    title: str
    title_alt: str = ""  # optional alternative title, added to aliases
    aliases: list[str] = Field(default_factory=list)
    summary: str = ""
    key_points: list[str] = Field(default_factory=list)
    topic_code: int
    topic_name: str = ""
    secondary_topics: list[int] = Field(default_factory=list)
    decision_path: str = ""
    nature_code: int
    nature_name: str = ""
    folder: str = ""
    project: Optional[str] = None
    is_new_project: bool = False
    tags: list[str] = Field(default_factory=list)
    new_tags: list[str] = Field(default_factory=list)
    new_tag_synonyms: dict[str, Any] = Field(default_factory=dict)
    extract_suggestion: Optional[dict[str, Any]] = None
    contains_personal_info: bool = False
    confidence: float = 0.0
    needs_review: bool = False
    review_reason: str = ""


class ClassificationResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    conversation_title: str = ""
    segments: list[Segment] = Field(default_factory=list)
    discarded_turns: list[int] = Field(default_factory=list)
