# Chat Knowledge Base

**Turn scattered AI conversations (Claude, ChatGPT, Gemini) into an organised, searchable personal knowledge base, using an LLM-driven classification workflow.**

> **Status: v0.1, early development.** The taxonomy, classification prompt and a first version of the Python pipeline are complete. The pipeline is tested on synthetic exports with an offline mock model; testing on real exports and real LLM calls is the next step. See the [Roadmap](#roadmap).

---

## The problem

Heavy AI users build up hundreds of conversations containing research, decisions, drafts and solutions. But every platform stores them as a flat, chronological list:

- Useful answers are buried and hard to find again.
- Knowledge is split across several platforms.
- One conversation often covers several unrelated topics, so it cannot be filed in one place.
- The same idea is phrased differently in different chats, so keyword search misses it.

Existing tools mostly **export** conversations to Markdown. Very few **organise** them in a way that stays consistent as the collection grows.

## The approach

```
① Export        ② Parse           ③ Classify (LLM)           ④ Write                 ⑤ Search
Claude          Convert each      Split into topic           Markdown notes          Obsidian search,
ChatGPT    →    platform's   →    segments; assign topic, →  with YAML metadata, →   aliases and
Gemini          format into a     nature, tags, summary      filed into a fixed      canonical tags
                common model      as structured JSON         folder structure
```

The key design choices:

1. **Classify segments, not conversations.** One conversation is split into topic segments first, because a single chat often moves between unrelated subjects.
2. **A two-dimensional taxonomy with deterministic rules**, so the same content always lands in the same place.
3. **A human in the loop.** Low-confidence results, new projects and new tags go to an inbox for review instead of being filed automatically.
4. **One concept, one tag.** A synonym dictionary maps variants such as `nuclear`, `atomic energy` and `nuclear energy` to a single canonical tag, so tags stay consistent as the collection grows.

---

## The taxonomy: Topic × Nature

Every segment is described by two independent questions.

**Level 1: what is it about? (Topic)**

| Code | Topic |
|---|---|
| 10 | AI & Tools |
| 20 | Data & Analytics |
| 30 | Career |
| 40 | Business & Startups |
| 50 | Society & World |
| 60 | Personal Life |

**Level 2: what kind of content is it? (Nature)**, decided by asking four questions **in order**, where the first "yes" wins:

| Order | Question | Nature | Code |
|---|---|---|---|
| ① | Does it serve something ongoing, with a clear goal and an end point? | Project | 3 |
| ② | Can it be used directly as it is (a draft, template, snippet, source document)? | Asset | 4 |
| ③ | Is it my own judgement or plan, or advice tailored to my situation? | Thinking | 2 |
| ④ | None of the above: would the answer be the same for anyone who asked? | Knowledge | 1 |

**Folder number = topic code + nature code.** For example, Career (30) + Project (3) = folder `33`.

```
00 Inbox
10 AI & Tools          11 Knowledge · 12 Thinking · 13 Projects · 14 Assets
20 Data & Analytics    21 Knowledge · 22 Thinking · 23 Projects · 24 Assets
30 Career              31 Knowledge · 32 Thinking · 33 Projects · 34 Assets
40 Business & Startups 41 Knowledge · 42 Thinking · 43 Projects · 44 Assets
50 Society & World     51 Knowledge · 52 Thinking · 53 Projects · 54 Assets
60 Personal Life       61 Knowledge · 62 Thinking · 63 Projects · 64 Assets
99 Archive
```

**Why this design?** Frameworks such as PARA mix two criteria (actionability and topic), which leaves fuzzy boundaries, for example between "Areas" and "Resources". Here each level uses exactly one criterion, every topic has the same internal structure, and the ordered questions resolve any overlap. That makes the rules easy for a person to remember and easy for an LLM to apply consistently.

### Examples

| Segment | Folder |
|---|---|
| Why UK electricity prices are high | `51` Society & World / Knowledge |
| Which UK data roles are in demand | `31` Career / Knowledge |
| "Given your background, focus on NHS roles" | `32` Career / Thinking (advice tailored to me) |
| A cover letter for a specific application | `33` Career / Projects, with a suggestion to save a generic copy to `34` |
| How to write a DAX year-over-year measure | `21` Data & Analytics / Knowledge |

---

## Consistent tags and search

- **One concept, one canonical tag:** the tag dictionary maps synonyms (`covering letter`, `CL` → `cover letter`) to a single tag; tags the model invents are flagged for review and can be added to the dictionary.
- **Findable under other names:** each note gets 2–4 `aliases`, written into Obsidian's `aliases` field, so it can be found and linked under common alternative phrasings.
- **Proper nouns stay as they are:** Power BI, NHS, CfD, STAR.

---

## Example output

The classifier returns one JSON object per conversation (abbreviated):

```json
{
  "segment_id": 2,
  "turn_start": 3,
  "turn_end": 4,
  "title": "Why UK electricity prices are high",
  "aliases": ["UK energy bills", "UK power prices"],
  "topic_code": 50,
  "nature_code": 1,
  "folder": "51",
  "decision_path": "① no ② no ③ no ④ Knowledge",
  "tags": ["electricity prices", "energy policy"],
  "confidence": 0.92,
  "needs_review": false
}
```

The `decision_path` field records how the model reached its answer, which makes misclassifications easy to spot and the rules easy to refine.

---

## Repository structure

```
chat-knowledge-base/
├── main.py                           # entry point: python main.py --help
├── compare.py                        # compare several models on the same conversations
├── config.example.yaml               # copy to config.yaml and edit
├── .env.example                      # copy to .env and add your API key
├── requirements.txt
├── prompts/
│   └── classification_prompt.md      # the full classification prompt
├── config/
│   └── tag_dictionary.example.txt    # example canonical tags with their synonyms
├── src/ckb/
│   ├── models.py                     # common conversation model + validated output schema
│   ├── importers/                    # claude.py, chatgpt.py, gemini.py (stub)
│   ├── prompt.py                     # extracts the prompt section, fills variables, batches long chats
│   ├── llm_providers.py              # swappable Anthropic / OpenAI / DeepSeek / Gemini / Ollama / mock
│   ├── classifier.py                 # LLM call, JSON parsing, schema validation, rule checks
│   ├── tags.py                       # canonical tag dictionary and synonym mapping
│   ├── writer.py                     # Obsidian notes: YAML front matter, aliases, folder routing
│   ├── state.py                      # remembers processed conversations (incremental runs)
│   ├── cli.py                        # command-line interface and run report
│   └── compare.py                    # model comparison: agreement, kappa, boundary F1, cost
└── tests/                            # pytest suite with synthetic Claude and ChatGPT exports
```

## Quick start

```bash
# 1. Set up a virtual environment (Python 3.10+)
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

#    or, with conda/mamba:  mamba env create -f environment.yml && mamba activate ckb

# 2. Try it offline first: the mock provider needs no API key
python main.py --source claude --input tests/fixtures/claude_sample.json --mock

# 3. Use your own export with a real model
copy config.example.yaml config.yaml   # macOS/Linux: cp
copy .env.example .env                 # then add your API key to .env
#    edit config.yaml: set llm.provider and llm.model, and point paths.vault_dir at your Obsidian vault
python main.py --source claude --input path/to/conversations.json --limit 5
```

Useful options: `--limit N` (process only N conversations), `--no-write` (classify and print without writing anything), `--include-updated` (reprocess conversations that changed since the last run). `--input` accepts `conversations.json`, the export folder, or the export `.zip`.

Each run writes notes into the vault, records processed conversations in `state.json` so the next run only handles new ones, and saves a report listing segments sent to the inbox and proposed new tags.

**Keeping personal settings out of the repository:** the config file can live anywhere, and its relative paths are resolved from its own folder. For example, a private config in a sibling folder can point at your own prompt, a personal tag dictionary and your exports. A custom prompt can use extra `{{placeholders}}`, filled from `classification.prompt_variables`, and vault folder names can be renamed with `writer.topic_names` / `writer.nature_names`:

```bash
python main.py --source claude --input ../private/exports/claude/conversations.json --config ../private/config.yaml
```

## Comparing models

`compare.py` runs the same conversations through several models (listed under `compare:` in the config) with the same prompt and settings, then measures how far they agree.

```bash
python compare.py --source chatgpt --input path/to/export.zip --limit 10 --random
python compare.py ... --report-only     # rebuild the report from saved results, no model calls
```

- **Fair:** every model gets the same conversations, prompt, tag dictionary and settings; `--random --seed 42` gives a repeatable sample.
- **Resumable:** each model's result is saved per conversation, so an interrupted run (common with slow local models) continues where it stopped.
- **Comparable despite different segmentation:** agreement is measured per *turn*, each turn taking the label of the segment that covers it.

The report includes, per model: failures, JSON retries, segments per conversation, share sent to review, seconds per conversation, tokens and estimated cost. Against the reference model it reports topic / nature / folder agreement, **Cohen's kappa** for folders, and **boundary F1** for where segments start, plus a list of the turns where models disagree. A per-turn CSV (UTF-8 with BOM, so Excel opens it correctly) is written for analysis in Excel or Power BI.

**Local models with Ollama:** the provider uses Ollama's native API so that `num_ctx` can be set per request. If a prompt exceeds the context window, Ollama silently drops the excess, so the provider raises an error when the window is nearly full. From WSL, set `OLLAMA_HOST` to reach an Ollama server running on Windows.

## Running the tests

```bash
python -m pytest
```

The tests cover both importers (including ChatGPT's branching message tree and zipped exports), tag normalisation, the rule checks, the retry on invalid JSON, the Ollama request and truncation check, the comparison metrics, and full end-to-end runs of both scripts with the mock provider.

---

## Roadmap

- [x] Taxonomy design (Topic × Nature, ordered decision rules)
- [x] Classification prompt v1
- [x] Canonical tag dictionary with synonym mapping
- [x] Importers: Claude and ChatGPT (v0.1, tested on synthetic exports)
- [x] Classifier with JSON validation, rule checks and inbox routing
- [x] Obsidian writer (YAML front matter, aliases, folder routing)
- [x] Incremental runs (process only new conversations)
- [x] Model comparison tool (cloud APIs and local Ollama models)
- [ ] Test on real exports and real LLM calls; tune the prompt
- [ ] Publish a comparison of Claude, DeepSeek and a local model
- [ ] Reprocessing updated conversations without duplicating notes
- [ ] Gemini importer (Google Takeout HTML)
- [ ] Taxonomy discovery: embeddings + BERTopic clustering
- [ ] Evaluation: a hand-labelled set of segments to measure classification accuracy
- [ ] Optional: an MCP server so AI assistants can query the knowledge base

## Privacy

The pipeline is designed to be **local-first**: exports, notes and state stay on your own machine. Only the text being classified is sent to the LLM API you choose. Segments containing personal information are flagged (`contains_personal_info`). Do not commit your exports or your notes to a public repository.

## Tech stack

Python · LLM APIs (Claude / OpenAI / DeepSeek / Gemini, swappable) · Ollama (local models) · model evaluation (Cohen's kappa, boundary F1) · JSON Schema validation · Obsidian (Markdown + YAML) · embeddings + BERTopic (UMAP + HDBSCAN, planned)

## License

MIT
