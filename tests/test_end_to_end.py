"""Run the whole pipeline on the sample exports with the offline mock provider."""

from conftest import FIXTURES, ROOT

from ckb.cli import main
from ckb.writer import obsidian_tag, safe_filename


def write_config(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"""
llm:
  provider: mock
classification:
  prompt_path: {ROOT / 'prompts' / 'classification_prompt.md'}
  tag_dictionary_path: {ROOT / 'config' / 'tag_dictionary.example.txt'}
paths:
  vault_dir: vault
  state_file: state.json
  reports_dir: reports
""",
        encoding="utf-8",
    )
    return config


def test_pipeline_writes_notes_and_skips_on_rerun(tmp_path):
    config = write_config(tmp_path)
    args = ["--source", "claude", "--input", str(FIXTURES / "claude_sample.json"),
            "--config", str(config), "--mock"]

    assert main(args) == 0
    notes = list((tmp_path / "vault").rglob("*.md"))
    assert len(notes) == 1
    assert notes[0].parent.name == "00 Inbox"  # mock results are always flagged for review
    text = notes[0].read_text(encoding="utf-8")
    assert text.startswith("---\n") and "conversation_id: c-001" in text
    assert "Why are UK electricity prices so high?" in text  # source turns copied into the note
    assert list((tmp_path / "reports").glob("run_*.md"))

    assert main(args) == 0  # second run: already processed, nothing new
    assert len(list((tmp_path / "vault").rglob("*.md"))) == 1


def test_no_write_mode_writes_nothing(tmp_path):
    config = write_config(tmp_path)
    main(["--source", "chatgpt", "--input", str(FIXTURES / "chatgpt_sample.json"),
          "--config", str(config), "--mock", "--no-write"])
    assert not (tmp_path / "vault").exists()
    assert not (tmp_path / "state.json").exists()


def test_filenames_and_tags_are_safe():
    assert safe_filename('Why: UK "prices"?') == "Why UK prices"
    assert safe_filename("CON") == "CON_"
    assert obsidian_tag("nuclear power") == "nuclear-power"
    assert obsidian_tag("job search") == "job-search"


def test_custom_folder_names(tmp_path):
    from ckb.config import WriterConfig
    from ckb.models import Segment
    from ckb.writer import target_folder

    seg = Segment(segment_id=1, turn_start=1, turn_end=1, title="t", topic_code=30,
                  nature_code=3, folder="33", project="Job Search", confidence=0.9)
    default = target_folder(seg, tmp_path)
    assert default == tmp_path / "30 Career" / "33 Projects" / "Job Search"
    custom = target_folder(seg, tmp_path, WriterConfig(topic_names={30: "Work"},
                                                       nature_names={3: "Active"}))
    assert custom == tmp_path / "30 Work" / "33 Active" / "Job Search"
