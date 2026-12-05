"""Compare several LLMs on the same conversations.

Every model gets the same conversations, prompt, tag dictionary and settings.
Raw results are saved per model and per conversation, so an interrupted run
can resume (useful for slow local models) and the report can be rebuilt
without calling any model again.

Agreement is measured per *turn*: each turn takes the label of the segment
that covers it. This makes models comparable even when they split a
conversation into different segments.

Usage:
    python compare.py --source chatgpt --input export.zip --config config.yaml --limit 10
    python compare.py ... --report-only        # rebuild the report from saved results
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from .classifier import ClassificationError, Classifier
from .config import Config, LLMConfig, load_config
from .importers import load_conversations
from .llm_providers import ConfigurationError, get_provider
from .models import ClassificationResult, Conversation
from .prompt import load_prompt_template
from .tags import TagDictionary
from .writer import safe_filename

MISSING = "-"  # the model gave no label for this turn (error or not covered)
DISCARDED = "discarded"


# ---------------------------------------------------------------------------
# Running the models
# ---------------------------------------------------------------------------


def result_path(out_dir: Path, model_name: str, conversation: Conversation) -> Path:
    return out_dir / safe_filename(model_name) / f"{safe_filename(conversation.id, 120)}.json"


def run_model(
    model: LLMConfig,
    conversations: list[Conversation],
    config: Config,
    out_dir: Path,
    force: bool = False,
) -> None:
    provider = get_provider(model)
    classifier = Classifier(
        provider=provider,
        config=config.classification,
        template=load_prompt_template(config.classification.prompt_path),
        tag_dictionary=TagDictionary.load(config.classification.tag_dictionary_path),
    )
    print(f"\n=== {model.name} ({model.provider}: {model.model or 'mock'}) ===")
    for n, conversation in enumerate(conversations, start=1):
        path = result_path(out_dir, model.name, conversation)
        if path.exists() and not force:
            print(f"[{n}/{len(conversations)}] {conversation.title}: already done, skipping")
            continue
        before = dict(provider.usage)
        retries_before = classifier.json_retries
        start = time.perf_counter()
        error: Optional[str] = None
        result: Optional[ClassificationResult] = None
        try:
            result = classifier.classify(conversation)
        except ConfigurationError as exc:
            print(f"!! {model.name} stopped: {exc}")
            return
        except (ClassificationError, RuntimeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            if exc.__cause__ is not None:
                error += f" (cause: {exc.__cause__})"
        elapsed = time.perf_counter() - start

        record = {
            "model": model.name,
            "provider": model.provider,
            "model_id": model.model,
            "conversation_id": conversation.id,
            "conversation_title": conversation.title,
            "turn_count": len(conversation.turns),
            "elapsed_s": round(elapsed, 2),
            "input_tokens": provider.usage["input_tokens"] - before["input_tokens"],
            "output_tokens": provider.usage["output_tokens"] - before["output_tokens"],
            "json_retries": classifier.json_retries - retries_before,
            "error": error,
            "result": result.model_dump() if result else None,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        status = f"error: {error[:80]}" if error else f"{len(result.segments)} segments"
        print(f"[{n}/{len(conversations)}] {conversation.title}: {status} ({elapsed:.1f}s)")


# ---------------------------------------------------------------------------
# Building the comparison
# ---------------------------------------------------------------------------


@dataclass
class TurnLabel:
    topic: str = MISSING
    nature: str = MISSING
    folder: str = MISSING
    segment_title: str = ""
    segment_start: Optional[int] = None
    needs_review: bool = False


def turn_labels(record: Optional[dict], turn_count: int) -> dict[int, TurnLabel]:
    """Label every turn of one conversation from one model's saved result."""
    labels = {i: TurnLabel() for i in range(1, turn_count + 1)}
    if not record or not record.get("result"):
        return labels
    result = record["result"]
    for turn in result.get("discarded_turns") or []:
        if turn in labels:
            labels[turn] = TurnLabel(DISCARDED, DISCARDED, DISCARDED)
    for seg in result.get("segments") or []:
        for turn in range(seg["turn_start"], seg["turn_end"] + 1):
            if turn in labels:
                labels[turn] = TurnLabel(
                    topic=str(seg["topic_code"]),
                    nature=str(seg["nature_code"]),
                    folder=str(seg["folder"]),
                    segment_title=seg.get("title", ""),
                    segment_start=seg["turn_start"],
                    needs_review=bool(seg.get("needs_review")),
                )
    return labels


def cohen_kappa(a: list[str], b: list[str]) -> Optional[float]:
    """Agreement corrected for chance: 1 = perfect, 0 = no better than chance."""
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if expected >= 1:
        return 1.0 if observed == 1 else None
    return (observed - expected) / (1 - expected)


def boundary_f1(ref: set[int], other: set[int]) -> Optional[float]:
    """How well two models agree on where segments start (turn 1 excluded)."""
    if not ref and not other:
        return 1.0
    tp = len(ref & other)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(other), tp / len(ref)
    return 2 * precision * recall / (precision + recall)


def load_records(out_dir: Path, model_names: list[str], conversations: list[Conversation]):
    records: dict[str, dict[str, Optional[dict]]] = {}
    for name in model_names:
        records[name] = {}
        for conv in conversations:
            path = result_path(out_dir, name, conv)
            records[name][conv.id] = (
                json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            )
    return records


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _num(x: Optional[float], digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def build_report(
    models: list[LLMConfig],
    conversations: list[Conversation],
    out_dir: Path,
    reference: Optional[str] = None,
) -> tuple[Path, Path]:
    names = [m.name for m in models]
    reference = reference or names[0]
    records = load_records(out_dir, names, conversations)

    # Per-turn labels: labels[model][conv_id][turn]
    labels = {
        name: {c.id: turn_labels(records[name][c.id], len(c.turns)) for c in conversations}
        for name in names
    }

    # ---- per-model summary
    summary_rows = []
    for model in models:
        recs = [r for r in records[model.name].values() if r]
        ok = [r for r in recs if not r["error"]]
        segments = [s for r in ok for s in r["result"]["segments"]]
        inp = sum(r["input_tokens"] for r in recs)
        out = sum(r["output_tokens"] for r in recs)
        cost = None
        if model.price_input_per_m is not None and model.price_output_per_m is not None:
            cost = inp / 1e6 * model.price_input_per_m + out / 1e6 * model.price_output_per_m
        summary_rows.append({
            "model": model.name,
            "provider": f"{model.provider} / {model.model or 'mock'}",
            "done": f"{len(recs)}/{len(conversations)}",
            "failed": sum(1 for r in recs if r["error"]),
            "json_retries": sum(r["json_retries"] for r in recs),
            "segments_per_conv": _num(len(segments) / len(ok) if ok else None, 1),
            "needs_review": _pct(sum(s["needs_review"] for s in segments) / len(segments)
                                 if segments else None),
            "new_tags": sum(len(s.get("new_tags") or []) for s in segments),
            "sec_per_conv": _num(sum(r["elapsed_s"] for r in recs) / len(recs) if recs else None, 1),
            "tokens_in_out": f"{inp:,} / {out:,}",
            "cost_usd": "n/a" if cost is None else f"${cost:.4f}",
        })

    # ---- agreement with the reference model
    def paired(name: str, attr: str) -> tuple[list[str], list[str]]:
        a, b = [], []
        for conv in conversations:
            for turn in range(1, len(conv.turns) + 1):
                x = getattr(labels[reference][conv.id][turn], attr)
                y = getattr(labels[name][conv.id][turn], attr)
                if MISSING not in (x, y):
                    a.append(x)
                    b.append(y)
        return a, b

    def boundaries(name: str, conv: Conversation) -> set[int]:
        rec = records[name][conv.id]
        if not rec or not rec.get("result"):
            return set()
        return {s["turn_start"] for s in rec["result"]["segments"] if s["turn_start"] > 1}

    agreement_rows = []
    for name in names:
        if name == reference:
            continue
        row = {"model": name}
        for attr in ("topic", "nature", "folder"):
            a, b = paired(name, attr)
            row[attr] = _pct(sum(x == y for x, y in zip(a, b)) / len(a) if a else None)
            if attr == "folder":
                row["folder_kappa"] = _num(cohen_kappa(a, b))
                row["turns_compared"] = len(a)
        f1s = [
            boundary_f1(boundaries(reference, c), boundaries(name, c))
            for c in conversations
            if records[reference][c.id] and records[name][c.id]
            and not records[reference][c.id]["error"] and not records[name][c.id]["error"]
        ]
        f1s = [f for f in f1s if f is not None]
        row["boundary_f1"] = _num(sum(f1s) / len(f1s) if f1s else None)
        agreement_rows.append(row)

    # ---- turns where the models disagree on the folder
    disagreements = []
    for conv in conversations:
        for turn in conv.turns:
            folders = {name: labels[name][conv.id][turn.index].folder for name in names}
            known = {f for f in folders.values() if f != MISSING}
            if len(known) > 1:
                disagreements.append((conv, turn, folders))

    # ---- write CSV (utf-8-sig so Excel shows non-ASCII characters correctly)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"turns_{stamp}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        header = ["conversation_id", "conversation_title", "turn", "user_message"]
        for name in names:
            header += [f"{name}_topic", f"{name}_nature", f"{name}_folder",
                       f"{name}_segment", f"{name}_needs_review"]
        header.append("all_agree_folder")
        writer.writerow(header)
        for conv in conversations:
            for turn in conv.turns:
                row = [conv.id, conv.title, turn.index, turn.user[:200].replace("\n", " ")]
                folders = []
                for name in names:
                    lab = labels[name][conv.id][turn.index]
                    row += [lab.topic, lab.nature, lab.folder, lab.segment_title, lab.needs_review]
                    folders.append(lab.folder)
                row.append(len(set(folders)) == 1 and MISSING not in folders)
                writer.writerow(row)

    # ---- write Markdown report
    md = [
        "# Model comparison report", "",
        f"- Conversations: {len(conversations)} "
        f"({sum(len(c.turns) for c in conversations)} turns)",
        f"- Reference model for agreement: **{reference}**",
        f"- Generated: {datetime.now():%Y-%m-%d %H:%M}", "",
        "## Per-model summary", "",
        "| Model | Provider / model | Done | Failed | JSON retries | Segments/conv "
        "| Needs review | New tags | Sec/conv | Tokens in / out | Est. cost |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['model']} | {r['provider']} | {r['done']} | {r['failed']} | {r['json_retries']} "
            f"| {r['segments_per_conv']} | {r['needs_review']} | {r['new_tags']} "
            f"| {r['sec_per_conv']} | {r['tokens_in_out']} | {r['cost_usd']} |"
        )
    md += [
        "", f"## Agreement with {reference} (per turn)", "",
        "Topic, nature and folder: share of turns with the same label. "
        "Kappa corrects folder agreement for chance (above 0.6 is substantial). "
        "Boundary F1: how closely the models agree on where segments start.", "",
        "| Model | Turns compared | Topic | Nature | Folder | Folder kappa | Boundary F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in agreement_rows:
        md.append(
            f"| {r['model']} | {r['turns_compared']} | {r['topic']} | {r['nature']} "
            f"| {r['folder']} | {r['folder_kappa']} | {r['boundary_f1']} |"
        )
    md += ["", f"## Turns where the models disagree on the folder ({len(disagreements)})", ""]
    if disagreements:
        md += ["| Conversation | Turn | User message | " + " | ".join(names) + " |",
               "|---|---|---|" + "---|" * len(names)]
        for conv, turn, folders in disagreements[:50]:
            preview = turn.user[:60].replace("\n", " ").replace("|", "/")
            title = conv.title[:40].replace("|", "/")
            md.append(f"| {title} | {turn.index} | {preview} | "
                      + " | ".join(folders[n] for n in names) + " |")
        if len(disagreements) > 50:
            md.append(f"\n…and {len(disagreements) - 50} more; see the CSV.")
    else:
        md.append("(none)")
    errors = [(name, r) for name in names for r in records[name].values() if r and r["error"]]
    md += ["", "## Errors", ""]
    md += [f"- **{name}**, {r['conversation_title']}: {r['error'][:300]}" for name, r in errors] \
        or ["(none)"]
    md += ["", f"Per-turn labels for every model: `{csv_path.name}`"]

    report_path = out_dir / f"comparison_{stamp}.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return report_path, csv_path


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare LLMs on the same conversations.")
    p.add_argument("--source", required=True, choices=["claude", "chatgpt", "gemini"])
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--limit", type=int, default=10, help="number of conversations (default 10)")
    p.add_argument("--random", action="store_true",
                   help="pick conversations at random instead of the first N")
    p.add_argument("--seed", type=int, default=42, help="random seed, so the sample is repeatable")
    p.add_argument("--models", nargs="*", help="only run these model names from the config")
    p.add_argument("--reference", help="model to measure agreement against (default: first)")
    p.add_argument("--out", type=Path, default=None,
                   help="output folder (default: <reports_dir>/compare)")
    p.add_argument("--force", action="store_true", help="rerun even if results already exist")
    p.add_argument("--report-only", action="store_true",
                   help="rebuild the report from saved results without calling any model")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    config_path = args.config or (Path("config.yaml") if Path("config.yaml").exists() else None)
    config = load_config(config_path)
    models = config.compare
    if not models:
        print("No models listed under `compare:` in the config file.")
        return 2
    if args.models:
        unknown = set(args.models) - {m.name for m in models}
        if unknown:
            print(f"Unknown model names: {', '.join(sorted(unknown))}")
            return 2
        models = [m for m in models if m.name in args.models]

    conversations = load_conversations(args.source, args.input)
    if args.random:
        rng = random.Random(args.seed)
        conversations = rng.sample(conversations, min(args.limit, len(conversations)))
    else:
        conversations = conversations[: args.limit]
    out_dir = args.out or (config.paths.reports_dir / "compare")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(conversations)} conversations, models: {', '.join(m.name for m in models)}")
    print(f"Results: {out_dir}")

    if not args.report_only:
        for model in models:
            try:
                run_model(model, conversations, config, out_dir, force=args.force)
            except (ValueError, RuntimeError) as exc:  # e.g. missing model name or API key
                print(f"!! {model.name} could not run: {exc}")

    reference = args.reference or models[0].name
    report, csv_path = build_report(models, conversations, out_dir, reference)
    print(f"\nReport: {report}\nCSV:    {csv_path}")
    return 0
