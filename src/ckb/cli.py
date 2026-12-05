"""Command-line entry point.

Examples:
    python main.py --source claude --input exports/claude/conversations.json --mock --limit 3
    python main.py --source chatgpt --input exports/chatgpt/export.zip --config ../private/config.yaml
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from .classifier import ClassificationError, Classifier
from .config import load_config
from .importers import load_conversations
from .llm_providers import ConfigurationError, get_provider
from .prompt import load_prompt_template
from .state import State
from .tags import TagDictionary
from .writer import write_segments


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Turn AI conversation exports into an organised Obsidian knowledge base."
    )
    parser.add_argument("--source", required=True, choices=["claude", "chatgpt", "gemini"])
    parser.add_argument("--input", required=True, type=Path,
                        help="conversations.json, the export folder, or the export .zip")
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML config file (default: config.yaml if it exists)")
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most N conversations (useful for testing)")
    parser.add_argument("--mock", action="store_true",
                        help="use the offline mock provider instead of a real LLM")
    parser.add_argument("--no-write", action="store_true",
                        help="classify and print results without writing notes or state")
    parser.add_argument("--include-updated", action="store_true",
                        help="also reprocess conversations that changed since the last run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # non-ASCII titles on Windows consoles

    args = parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    config_path = args.config or (Path("config.yaml") if Path("config.yaml").exists() else None)
    config = load_config(config_path)
    if args.mock:
        config.llm.provider = "mock"

    print(f"Config: {config_path or '(defaults)'} | provider: {config.llm.provider} "
          f"| prompt: {config.classification.prompt_path.name}")

    conversations = load_conversations(args.source, args.input)
    state = State(config.paths.state_file)
    wanted = {"new", "updated"} if args.include_updated else {"new"}
    todo = [c for c in conversations if state.status(c) in wanted]
    skipped = len(conversations) - len(todo)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"Found {len(conversations)} conversations; {len(todo)} to process, {skipped} already done.")

    classifier = Classifier(
        provider=get_provider(config.llm),
        config=config.classification,
        template=load_prompt_template(config.classification.prompt_path),
        tag_dictionary=TagDictionary.load(config.classification.tag_dictionary_path),
    )

    totals = {"segments": 0, "inbox": 0, "notes": 0}
    new_tag_proposals: dict[str, dict] = {}
    errors: list[str] = []

    for n, conversation in enumerate(todo, start=1):
        print(f"[{n}/{len(todo)}] {conversation.title} ({len(conversation.turns)} turns)")
        try:
            result = classifier.classify(conversation)
        except ConfigurationError as exc:
            print(f"\nStopped: {exc}")
            errors.append(str(exc))
            break
        except (ClassificationError, RuntimeError) as exc:
            errors.append(f"{conversation.title}: {exc}")
            print(f"    ! skipped: {exc}")
            continue

        for seg in result.segments:
            mark = "→ inbox" if seg.needs_review else f"→ {seg.folder}"
            print(f"    {seg.segment_id}. {seg.title}  [{seg.topic_code}+{seg.nature_code}] {mark}")
            for tag in seg.new_tags:
                new_tag_proposals.setdefault(tag, seg.new_tag_synonyms.get(tag) or {})
        totals["segments"] += len(result.segments)
        totals["inbox"] += sum(s.needs_review for s in result.segments)

        if not args.no_write:
            notes = write_segments(
                result.segments,
                conversation,
                result.conversation_title,
                config.paths.vault_dir,
                writer_config=config.writer,
            )
            totals["notes"] += len(notes)
            state.mark_done(conversation, notes)
            state.save()  # save after every conversation, so a crash loses nothing

    if not args.no_write:
        report = write_report(config.paths.reports_dir, totals, new_tag_proposals, errors)
        print(f"\nReport: {report}")
    print(f"Done: {totals['segments']} segments, {totals['inbox']} sent to the inbox, "
          f"{totals['notes']} notes written, {len(errors)} errors.")
    return 1 if errors else 0


def write_report(reports_dir: Path, totals: dict, proposals: dict, errors: list[str]) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.md"
    lines = [
        "# Run report", "",
        f"- Segments: {totals['segments']}",
        f"- Sent to inbox for review: {totals['inbox']}",
        f"- Notes written: {totals['notes']}", "",
        "## Proposed new tags", "",
        "Review these, then add the ones you accept to your tag dictionary.", "",
    ]
    if proposals:
        for tag, synonyms in proposals.items():
            syn = ", ".join(synonyms) if isinstance(synonyms, list) else str(synonyms or "")
            lines.append(f"    {tag} | {syn}".rstrip(" |"))
    else:
        lines.append("(none)")
    lines += ["", "## Errors", ""] + ([f"- {e}" for e in errors] or ["(none)"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
