import json

from conftest import ROOT

from ckb.classifier import Classifier, check_segment, parse_json_response
from ckb.config import ClassificationConfig, LLMConfig
from ckb.llm_providers import LLMProvider
from ckb.models import Conversation, Segment, Turn
from ckb.prompt import extract_prompt_section, load_prompt_template
from ckb.tags import TagDictionary

DICTIONARY = TagDictionary(TagDictionary.parse(
    "nuclear power | nuclear, atomic energy\ncover letter | CL, covering letter\nPower BI | PBI"
))


def make_segment(**overrides):
    data = dict(segment_id=1, turn_start=1, turn_end=1, title="t", topic_code=50,
                nature_code=1, folder="51", confidence=0.9, tags=["nuclear"])
    data.update(overrides)
    return Segment(**data)


def test_tags_are_mapped_to_canonical_form():
    seg = check_segment(make_segment(tags=["atomic energy", "Nuclear", "PBI"]), DICTIONARY, 0.6, (1, 5))
    assert seg.tags == ["nuclear power", "Power BI"]
    assert not seg.needs_review


def test_unknown_tag_is_flagged_as_new():
    seg = check_segment(make_segment(tags=["electricity prices"]), DICTIONARY, 0.6, (1, 5))
    assert seg.new_tags == ["electricity prices"] and seg.needs_review


def test_wrong_folder_is_corrected_and_flagged():
    seg = check_segment(make_segment(folder="33"), DICTIONARY, 0.6, (1, 5))
    assert seg.folder == "51" and seg.needs_review


def test_low_confidence_and_project_without_name_are_flagged():
    seg = check_segment(make_segment(confidence=0.3, nature_code=3, folder="53"), DICTIONARY, 0.6, (1, 5))
    assert seg.needs_review
    assert "confidence" in seg.review_reason and "no project name" in seg.review_reason


def test_parse_json_with_code_fence():
    assert parse_json_response('Here you go:\n```json\n{"a": 1}\n```') == {"a": 1}


def test_prompt_section_extraction():
    template = load_prompt_template(ROOT / "prompts" / "classification_prompt.md")
    assert "{{conversation}}" in template and "Appendix" not in template
    doc = "# Title\n\n## Prompt\n\nYou are a curator {{conversation}}\n\n## Appendix\nnot sent"
    assert extract_prompt_section(doc) == "You are a curator {{conversation}}"


def test_extra_prompt_variables_are_filled():
    from ckb.prompt import build_prompt

    turns = [Turn(1, "q", "a")]
    out = build_prompt("Tone: {{tone}}\n{{conversation}}", turns, [], "", extra_variables={"tone": "brief"})
    assert out.startswith("Tone: brief") and "[Turn 1] User: q" in out


class FakeProvider(LLMProvider):
    """Returns a bad reply first, then a valid one, to exercise the retry path."""

    def __init__(self):
        super().__init__(LLMConfig(provider="mock"))
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        if self.calls == 1:
            return "not json"
        return "```json\n" + json.dumps({
            "conversation_title": "UK energy",
            "segments": [make_segment(turn_start=1, turn_end=2).model_dump()],
            "discarded_turns": [],
        }) + "\n```"


def test_classifier_retries_after_invalid_json():
    provider = FakeProvider()
    classifier = Classifier(provider, ClassificationConfig(), "{{conversation}}", DICTIONARY)
    conv = Conversation("x", "claude", "t", None, None,
                        [Turn(1, "q1", "a1"), Turn(2, "q2", "a2")])
    result = classifier.classify(conv)
    assert provider.calls == 2
    assert result.segments[0].tags == ["nuclear power"]


def test_deepseek_provider_uses_openai_compatible_endpoint():
    import pytest
    from ckb.llm_providers import DeepSeekProvider, get_provider

    provider = get_provider(LLMConfig(provider="deepseek", model="some-model"))
    assert isinstance(provider, DeepSeekProvider)
    assert provider.base_url == "https://api.deepseek.com"
    assert provider.api_key_env == "DEEPSEEK_API_KEY"
    with pytest.raises(ValueError):
        get_provider(LLMConfig(provider="deepseek", model=""))  # model is required
