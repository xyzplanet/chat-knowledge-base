"""Load settings from a YAML config file.

Relative paths in the config are resolved against the folder that contains the
config file, so a personal config kept outside the repository (for example in
a sibling `private/` folder) can point at its own prompt, dictionary and data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class LLMConfig:
    provider: str = "mock"  # anthropic | openai | deepseek | gemini | ollama | mock
    model: str = ""
    max_tokens: int = 16000
    temperature: Optional[float] = 0.0
    max_retries: int = 3
    num_ctx: int = 32768  # ollama only: context window in tokens
    timeout: int = 600  # seconds per request (local models can be slow)
    name: str = ""  # label used in model comparisons
    price_input_per_m: Optional[float] = None  # USD per 1M input tokens, for cost estimates
    price_output_per_m: Optional[float] = None  # USD per 1M output tokens


@dataclass
class ClassificationConfig:
    prompt_path: Path = Path("prompts/classification_prompt.md")
    tag_dictionary_path: Path = Path("config/tag_dictionary.example.txt")
    # Extra {{name}} placeholders in your own prompt file, filled from the config
    prompt_variables: dict[str, str] = field(default_factory=dict)
    active_projects: list[str] = field(default_factory=list)
    confidence_threshold: float = 0.6
    max_chars_per_batch: int = 120_000


@dataclass
class PathsConfig:
    vault_dir: Path = Path("output/vault")
    state_file: Path = Path("output/state.json")
    reports_dir: Path = Path("output/reports")


@dataclass
class WriterConfig:
    include_source: bool = True
    # Optional custom folder names, e.g. {30: "Work"}; unset codes keep the defaults
    topic_names: dict[int, str] = field(default_factory=dict)
    nature_names: dict[int, str] = field(default_factory=dict)
    inbox_name: str = ""


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    writer: WriterConfig = field(default_factory=WriterConfig)
    compare: list[LLMConfig] = field(default_factory=list)
    base_dir: Path = Path(".")


def _resolve(base: Path, value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_config(path: Optional[Path]) -> Config:
    """Load a config file. With no file, defaults are used (relative to the cwd)."""
    if path is None:
        base = Path.cwd()
        raw: dict[str, Any] = {}
    else:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Config file not found: {path}. Copy config.example.yaml to get started."
            )
        base = path.resolve().parent
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    llm = LLMConfig(**(raw.get("llm") or {}))
    cls_raw = dict(raw.get("classification") or {})
    paths_raw = dict(raw.get("paths") or {})
    writer = WriterConfig(**(raw.get("writer") or {}))

    cls = ClassificationConfig(**cls_raw)
    cls.prompt_path = _resolve(base, cls.prompt_path)
    cls.tag_dictionary_path = _resolve(base, cls.tag_dictionary_path)

    paths = PathsConfig(**paths_raw)
    paths.vault_dir = _resolve(base, paths.vault_dir)
    paths.state_file = _resolve(base, paths.state_file)
    paths.reports_dir = _resolve(base, paths.reports_dir)

    cls.prompt_variables = {str(k): str(v) for k, v in (cls.prompt_variables or {}).items()}
    writer.topic_names = {int(k): str(v) for k, v in (writer.topic_names or {}).items()}
    writer.nature_names = {int(k): str(v) for k, v in (writer.nature_names or {}).items()}

    compare = []
    for i, entry in enumerate(raw.get("compare") or [], start=1):
        model_cfg = LLMConfig(**entry)
        model_cfg.name = model_cfg.name or f"{model_cfg.provider}-{i}"
        compare.append(model_cfg)
    names = [m.name for m in compare]
    if len(names) != len(set(names)):
        raise ValueError("Each entry under compare: needs a unique name")

    return Config(
        llm=llm, classification=cls, paths=paths, writer=writer, compare=compare, base_dir=base
    )
