"""Build the classification prompt from the Markdown prompt file.

The prompt file contains documentation as well as the prompt itself. Only the
section under the "## Prompt" heading is sent to the model; the appendix with
script notes is not.
"""

from __future__ import annotations

from pathlib import Path

from .models import Conversation, Turn

PROMPT_HEADINGS = ("prompt",)


def extract_prompt_section(markdown: str) -> str:
    """Return the text between the prompt heading and the next level-2 heading."""
    lines = markdown.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith("## ") and line[3:].strip().lower() in PROMPT_HEADINGS:
            start = i + 1
            break
    if start is None:
        raise ValueError("Could not find a '## Prompt' heading in the prompt file.")
    end = len(lines)
    for j in range(start, len(lines)):
        if lines[j].startswith("## "):
            end = j
            break
    return "\n".join(lines[start:end]).strip()


def load_prompt_template(path: Path) -> str:
    return extract_prompt_section(Path(path).read_text(encoding="utf-8"))


def format_turns(turns: list[Turn]) -> str:
    blocks = [f"[Turn {t.index}] User: {t.user}\nAI: {t.assistant}" for t in turns]
    return "\n\n".join(blocks)


def build_prompt(
    template: str,
    turns: list[Turn],
    active_projects: list[str],
    tag_dictionary_text: str,
    context_note: str = "",
    extra_variables: dict[str, str] | None = None,
) -> str:
    conversation_text = format_turns(turns)
    if context_note:
        conversation_text = f"{context_note}\n\n{conversation_text}"
    values = {
        "{{active_projects}}": "\n".join(active_projects) if active_projects else "None",
        "{{tag_dictionary}}": tag_dictionary_text.strip() or "(empty)",
        "{{conversation}}": conversation_text,
    }
    for name, value in (extra_variables or {}).items():
        values.setdefault("{{" + name + "}}", value)
    prompt = template
    for key, value in values.items():
        prompt = prompt.replace(key, value)
    return prompt


def batch_turns(conversation: Conversation, max_chars: int) -> list[list[Turn]]:
    """Split a long conversation into batches of whole turns under `max_chars`."""
    batches: list[list[Turn]] = []
    current: list[Turn] = []
    size = 0
    for turn in conversation.turns:
        turn_size = len(turn.user) + len(turn.assistant) + 40
        if current and size + turn_size > max_chars:
            batches.append(current)
            current, size = [], 0
        current.append(turn)
        size += turn_size
    if current:
        batches.append(current)
    return batches
