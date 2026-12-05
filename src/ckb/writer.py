"""Write classified segments as Obsidian Markdown notes.

Folder layout:

    00 Inbox/
    30 Career/
        33 Projects/
            Job Search 2026/
                Cover letter for NHS Frimley.md

Folder names can be changed in the config (writer.topic_names,
writer.nature_names, writer.inbox_name); the codes stay the same.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import yaml

from .config import WriterConfig
from .models import Conversation, Segment

TOPIC_NAMES = {
    10: "AI & Tools",
    20: "Data & Analytics",
    30: "Career",
    40: "Business & Startups",
    50: "Society & World",
    60: "Personal Life",
}
NATURE_NAMES = {1: "Knowledge", 2: "Thinking", 3: "Projects", 4: "Assets"}
INBOX_NAME = "00 Inbox"

_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f#^\[\]]')
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def safe_filename(name: str, max_length: int = 80) -> str:
    """Make a title safe as a file or folder name on Windows, macOS and Linux."""
    name = _INVALID_CHARS.sub(" ", name)
    name = re.sub(r"\s+", " ", name).strip().rstrip(".")
    if not name:
        name = "Untitled"
    if name.upper() in _WINDOWS_RESERVED:
        name = f"{name}_"
    return name[:max_length].rstrip()


def obsidian_tag(tag: str) -> str:
    """Obsidian tags cannot contain spaces: 'nuclear power' -> 'nuclear-power'."""
    tag = re.sub(r"\s+", "-", tag.strip())
    tag = re.sub(r"[^\w\-/]", "", tag)  # keeps letters, digits, _ - /
    if tag.isdigit():
        tag = f"_{tag}"
    return tag


def target_folder(segment: Segment, vault_dir: Path, names: Optional[WriterConfig] = None) -> Path:
    names = names or WriterConfig()
    if segment.needs_review:
        return vault_dir / (names.inbox_name or INBOX_NAME)
    topic = names.topic_names.get(segment.topic_code) or TOPIC_NAMES[segment.topic_code]
    nature = names.nature_names.get(segment.nature_code) or NATURE_NAMES[segment.nature_code]
    folder = vault_dir / f"{segment.topic_code} {topic}" / f"{segment.folder} {nature}"
    if segment.nature_code == 3 and segment.project:
        folder = folder / safe_filename(segment.project)
    return folder


def _unique_path(folder: Path, stem: str) -> Path:
    path = folder / f"{stem}.md"
    counter = 2
    while path.exists():
        path = folder / f"{stem} ({counter}).md"
        counter += 1
    return path


def render_note(
    segment: Segment, conversation: Conversation, conversation_title: str, include_source: bool
) -> str:
    aliases = [a for a in [segment.title_alt, *segment.aliases] if a and a != segment.title]
    front_matter = {
        "title": segment.title,
        "aliases": list(dict.fromkeys(aliases)),
        "tags": [obsidian_tag(t) for t in segment.tags if obsidian_tag(t)],
        "source": conversation.source,
        "conversation_id": conversation.id,
        "conversation_title": conversation_title or conversation.title,
        "turns": f"{segment.turn_start}-{segment.turn_end}",
        "created": conversation.created_at,
        "topic": segment.topic_code,
        "nature": segment.nature_code,
        "folder": segment.folder,
        "project": segment.project,
        "secondary_topics": segment.secondary_topics,
        "decision_path": segment.decision_path,
        "confidence": round(segment.confidence, 2),
        "needs_review": segment.needs_review,
        "review_reason": segment.review_reason or None,
        "contains_personal_info": segment.contains_personal_info,
        "extract_suggestion": segment.extract_suggestion,
    }
    if segment.language:  # only when a custom prompt asks for it
        front_matter["language"] = segment.language
    yaml_text = yaml.safe_dump(front_matter, allow_unicode=True, sort_keys=False).strip()

    lines = [f"---\n{yaml_text}\n---", "", f"# {segment.title}", ""]
    if segment.summary:
        lines += [f"> {segment.summary}", ""]
    if segment.key_points:
        lines += ["## Key points", ""] + [f"- {p}" for p in segment.key_points] + [""]
    if include_source:
        lines += [f"## Source conversation (turns {segment.turn_start}–{segment.turn_end})", ""]
        for turn in conversation.turns:
            if segment.turn_start <= turn.index <= segment.turn_end:
                lines += [f"**User:** {turn.user}", "", f"**AI:** {turn.assistant}", ""]
    return "\n".join(lines).rstrip() + "\n"


def write_segments(
    segments: list[Segment],
    conversation: Conversation,
    conversation_title: str,
    vault_dir: Path,
    writer_config: Optional[WriterConfig] = None,
) -> list[Path]:
    writer_config = writer_config or WriterConfig()
    written: list[Path] = []
    for segment in segments:
        folder = target_folder(segment, vault_dir, writer_config)
        folder.mkdir(parents=True, exist_ok=True)
        path = _unique_path(folder, safe_filename(segment.title))
        path.write_text(
            render_note(segment, conversation, conversation_title, writer_config.include_source),
            encoding="utf-8",
        )
        written.append(path)
    return written
