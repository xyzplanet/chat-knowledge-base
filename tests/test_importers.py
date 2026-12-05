import json
import zipfile

from conftest import FIXTURES

from ckb.importers import load_conversations


def test_claude_importer_groups_turns_and_skips_tool_blocks():
    conversations = load_conversations("claude", FIXTURES / "claude_sample.json")
    assert len(conversations) == 1  # the empty chat is dropped
    conv = conversations[0]
    assert conv.id == "c-001" and conv.source == "claude"
    assert len(conv.turns) == 2
    assert conv.turns[0].user == "Why are UK electricity prices so high?"
    assert "gas sets the wholesale price" in conv.turns[0].assistant
    assert "Network costs" in conv.turns[0].assistant
    assert "web_search" not in conv.turns[0].assistant
    assert conv.turns[1].index == 2


def test_chatgpt_importer_follows_current_branch_only():
    conv = load_conversations("chatgpt", FIXTURES / "chatgpt_sample.json")[0]
    assert conv.id == "g-001" and conv.source == "chatgpt"
    assert [t.user for t in conv.turns] == [
        "Give me data analyst portfolio ideas",
        "Which tools should it use?",
    ]
    assert "abandoned" not in " ".join(t.user for t in conv.turns)
    assert conv.created_at.startswith("2025") or conv.created_at.startswith("2026")


def test_importer_reads_zip_export(tmp_path):
    zip_path = tmp_path / "export.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("conversations.json", (FIXTURES / "claude_sample.json").read_text(encoding="utf-8"))
    conversations = load_conversations("claude", zip_path)
    assert conversations[0].title == "UK electricity prices"


def test_wrapped_export_is_supported(tmp_path):
    data = json.loads((FIXTURES / "claude_sample.json").read_text(encoding="utf-8"))
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps({"conversations": data}), encoding="utf-8")
    assert len(load_conversations("claude", path)) == 1
