"""Classify a conversation into topic segments with an LLM, then check the result.

The model's answer is never trusted blindly. After parsing and schema
validation, each segment goes through rule checks; anything doubtful is
flagged `needs_review` so the writer sends it to the inbox.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from pydantic import ValidationError

from .config import ClassificationConfig
from .llm_providers import LLMProvider
from .models import (
    VALID_NATURE_CODES,
    VALID_TOPIC_CODES,
    ClassificationResult,
    Conversation,
    Segment,
)
from .prompt import batch_turns, build_prompt
from .tags import TagDictionary


class ClassificationError(Exception):
    pass


def parse_json_response(text: str) -> dict:
    """Parse the model's reply, tolerating code fences or stray text around the JSON."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _flag(segment: Segment, reason: str) -> None:
    segment.needs_review = True
    segment.review_reason = (
        f"{segment.review_reason}; {reason}" if segment.review_reason else reason
    )


def check_segment(
    segment: Segment,
    tag_dictionary: TagDictionary,
    confidence_threshold: float,
    turn_range: tuple[int, int],
) -> Segment:
    """Apply the rule checks described in the prompt's appendix."""
    # 1. Codes must be valid, and folder must equal topic_code + nature_code
    if segment.topic_code not in VALID_TOPIC_CODES:
        _flag(segment, f"invalid topic_code {segment.topic_code}")
    if segment.nature_code not in VALID_NATURE_CODES:
        _flag(segment, f"invalid nature_code {segment.nature_code}")
    expected_folder = str(segment.topic_code + segment.nature_code)
    if segment.folder != expected_folder:
        _flag(segment, f"folder {segment.folder!r} != topic+nature ({expected_folder})")
        segment.folder = expected_folder

    # 2. Turn numbers must fall inside the batch that was sent
    low, high = turn_range
    if not (low <= segment.turn_start <= segment.turn_end <= high):
        _flag(segment, f"turn range {segment.turn_start}-{segment.turn_end} outside {low}-{high}")
        segment.turn_start = min(max(segment.turn_start, low), high)
        segment.turn_end = min(max(segment.turn_end, segment.turn_start), high)

    # 3. Confidence threshold
    if segment.confidence < confidence_threshold:
        _flag(segment, f"confidence {segment.confidence:.2f} below {confidence_threshold}")

    # 4. Projects: new ones need review; Project nature needs a project name
    if segment.is_new_project:
        _flag(segment, f"new project proposed: {segment.project}")
    if segment.nature_code == 3 and not segment.project:
        _flag(segment, "nature is Project but no project name given")

    # 5. Tags: map synonyms to canonical forms; unknown tags count as new
    tags, unknown = tag_dictionary.normalise(segment.tags)
    segment.tags = tags
    new_tags = list(dict.fromkeys([*segment.new_tags, *unknown]))
    segment.new_tags = [t for t in new_tags if tag_dictionary.canonical(t) is None]
    if segment.new_tags:
        _flag(segment, f"new tags: {', '.join(segment.new_tags)}")

    return segment


@dataclass
class Classifier:
    provider: LLMProvider
    config: ClassificationConfig
    template: str
    tag_dictionary: TagDictionary
    json_retries: int = 0  # how often the model's first reply was unusable

    def _call(self, prompt: str) -> ClassificationResult:
        reply = self.provider.complete_with_retries(prompt)
        try:
            return ClassificationResult.model_validate(parse_json_response(reply))
        except (json.JSONDecodeError, ValidationError) as first_error:
            # One retry, telling the model what went wrong
            self.json_retries += 1
            retry_prompt = (
                f"{prompt}\n\nYour previous reply could not be used ({type(first_error).__name__}: "
                f"{str(first_error)[:300]}). Reply again with valid JSON only, in the exact format."
            )
            reply = self.provider.complete_with_retries(retry_prompt)
            try:
                return ClassificationResult.model_validate(parse_json_response(reply))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ClassificationError(f"Invalid JSON from model: {exc}") from exc

    def classify(self, conversation: Conversation) -> ClassificationResult:
        batches = batch_turns(conversation, self.config.max_chars_per_batch)
        all_segments: list[Segment] = []
        discarded: list[int] = []
        title: Optional[str] = None
        context_note = ""

        for part, turns in enumerate(batches, start=1):
            if len(batches) > 1 and part > 1:
                last_title = all_segments[-1].title if all_segments else ""
                context_note = (
                    f"(Context: this is part {part} of {len(batches)} of a long conversation. "
                    f"The previous part ended with the segment titled '{last_title}'. "
                    f"Turn numbers continue from the previous part.)"
                )
            prompt = build_prompt(
                self.template,
                turns,
                self.config.active_projects,
                self.tag_dictionary.prompt_text(),
                context_note=context_note,
                extra_variables=self.config.prompt_variables,
            )
            result = self._call(prompt)
            title = title or result.conversation_title
            turn_range = (turns[0].index, turns[-1].index)
            for segment in result.segments:
                all_segments.append(
                    check_segment(
                        segment,
                        self.tag_dictionary,
                        self.config.confidence_threshold,
                        turn_range,
                    )
                )
            discarded.extend(result.discarded_turns)

        for i, segment in enumerate(all_segments, start=1):
            segment.segment_id = i

        return ClassificationResult(
            conversation_title=title or conversation.title,
            segments=all_segments,
            discarded_turns=discarded,
        )
