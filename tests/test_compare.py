import csv
import io
import json

import pytest
from conftest import FIXTURES, ROOT

from ckb.compare import boundary_f1, cohen_kappa, main, turn_labels
from ckb.config import LLMConfig
from ckb.llm_providers import ConfigurationError, OllamaProvider


def test_turn_labels_cover_segments_and_discarded_turns():
    record = {"result": {
        "segments": [
            {"turn_start": 1, "turn_end": 2, "topic_code": 50, "nature_code": 1, "folder": "51",
             "title": "Prices", "needs_review": False},
            {"turn_start": 4, "turn_end": 4, "topic_code": 30, "nature_code": 2, "folder": "32",
             "title": "Plan", "needs_review": True},
        ],
        "discarded_turns": [3],
    }}
    labels = turn_labels(record, 5)
    assert [labels[i].folder for i in range(1, 6)] == ["51", "51", "discarded", "32", "-"]
    assert labels[4].needs_review and labels[1].segment_start == 1
    assert all(lab.folder == "-" for lab in turn_labels(None, 3).values())


def test_agreement_metrics():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    assert boundary_f1({3, 6}, {3, 6}) == 1.0
    assert boundary_f1({3}, {5}) == 0.0
    assert boundary_f1(set(), set()) == 1.0


def write_config(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(f"""
classification:
  prompt_path: {ROOT / 'prompts' / 'classification_prompt.md'}
  tag_dictionary_path: {ROOT / 'config' / 'tag_dictionary.example.txt'}
paths:
  reports_dir: reports
compare:
  - name: model-a
    provider: mock
    price_input_per_m: 1.0
    price_output_per_m: 5.0
  - name: model-b
    provider: mock
""", encoding="utf-8")
    return config


def test_compare_end_to_end_resume_and_report(tmp_path, capsys):
    config = write_config(tmp_path)
    args = ["--source", "chatgpt", "--input", str(FIXTURES / "chatgpt_sample.json"),
            "--config", str(config)]
    assert main(args) == 0
    out_dir = tmp_path / "reports" / "compare"
    saved = json.loads((out_dir / "model-a" / "g-001.json").read_text(encoding="utf-8"))
    assert saved["error"] is None and saved["input_tokens"] > 0

    report = sorted(out_dir.glob("comparison_*.md"))[-1].read_text(encoding="utf-8")
    assert "| model-b |" in report and "100%" in report  # identical mock models agree
    assert "$" in report  # cost estimate for model-a

    rows = list(csv.DictReader(io.StringIO(
        sorted(out_dir.glob("turns_*.csv"))[-1].read_text(encoding="utf-8-sig"))))
    assert len(rows) == 2 and rows[0]["all_agree_folder"] == "True"

    # Second run resumes: nothing is recomputed
    main(args)
    assert "already done, skipping" in capsys.readouterr().out

    # Simulate a disagreement by editing model-b's saved result, then rebuild the report only
    path = out_dir / "model-b" / "g-001.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["result"]["segments"][0].update(topic_code=30, folder="31")
    path.write_text(json.dumps(record), encoding="utf-8")
    main(args + ["--report-only"])
    report = sorted(out_dir.glob("comparison_*.md"))[-1].read_text(encoding="utf-8")
    assert "disagree on the folder (2)" in report


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_ollama_provider_sends_num_ctx_and_json_format(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent.update(json.loads(request.data.decode("utf-8")))
        return FakeResponse({"message": {"content": '{"segments": []}'},
                             "prompt_eval_count": 5000, "eval_count": 300})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OllamaProvider(LLMConfig(provider="ollama", model="qwen3:14b", num_ctx=32768))
    assert provider.complete("classify this") == '{"segments": []}'
    assert sent["format"] == "json" and sent["options"]["num_ctx"] == 32768
    assert provider.usage["input_tokens"] == 5000


def test_ollama_provider_detects_truncated_prompt(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout: FakeResponse({"message": {"content": "{}"},
                                               "prompt_eval_count": 4096, "eval_count": 10}),
    )
    provider = OllamaProvider(LLMConfig(provider="ollama", model="m", num_ctx=4096))
    with pytest.raises(RuntimeError, match="truncated"):
        provider.complete("long prompt")


def test_missing_api_key_stops_without_retrying(monkeypatch):
    from ckb.llm_providers import AnthropicProvider

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    provider = AnthropicProvider(LLMConfig(provider="anthropic", model="m"))
    with pytest.raises(ConfigurationError):
        provider.complete_with_retries("x")
