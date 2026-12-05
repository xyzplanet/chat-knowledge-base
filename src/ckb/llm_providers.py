"""Thin, swappable wrappers around LLM APIs.

Each provider exposes one method, `complete(prompt) -> str`. SDKs are imported
lazily, so you only need to install the one you use. API keys are read from
environment variables (put them in a `.env` file, which is git-ignored):

    anthropic → ANTHROPIC_API_KEY
    openai    → OPENAI_API_KEY
    deepseek  → DEEPSEEK_API_KEY   (OpenAI-compatible API, uses the openai SDK)
    gemini    → GEMINI_API_KEY
    ollama    → no key; OLLAMA_HOST (default http://localhost:11434)

Each provider also counts tokens in `usage`, so model comparisons can report cost.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Optional

from .config import LLMConfig

SYSTEM_PROMPT = (
    "You classify conversations for a personal knowledge base. "
    "Follow the user's instructions exactly and reply with JSON only."
)


class ConfigurationError(RuntimeError):
    """A problem that retrying will not fix: missing key, package or server."""


class LLMProvider:
    def __init__(self, config: LLMConfig):
        self.config = config
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def _add_usage(self, input_tokens: Optional[int], output_tokens: Optional[int]) -> None:
        self.usage["calls"] += 1
        self.usage["input_tokens"] += int(input_tokens or 0)
        self.usage["output_tokens"] += int(output_tokens or 0)

    def complete(self, prompt: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def complete_with_retries(self, prompt: str) -> str:
        delay = 2.0
        last_error: Optional[Exception] = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                return self.complete(prompt)
            except ConfigurationError:
                raise
            except ImportError as exc:
                raise ConfigurationError(
                    f"Python package '{exc.name}' is not installed: pip install {exc.name}"
                ) from exc
            except Exception as exc:  # network errors, rate limits, etc.
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(delay)
                    delay *= 2
        raise RuntimeError(f"LLM call failed after {self.config.max_retries} attempts") from last_error


def _require_key(name: str) -> str:
    key = os.environ.get(name)
    if not key:
        raise ConfigurationError(
            f"Environment variable {name} is not set (add it to your .env file)."
        )
    return key


class AnthropicProvider(LLMProvider):
    def complete(self, prompt: str) -> str:
        import anthropic  # pip install anthropic

        client = anthropic.Anthropic(
            api_key=_require_key("ANTHROPIC_API_KEY"), timeout=self.config.timeout
        )
        kwargs = dict(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        response = client.messages.create(**kwargs)
        usage = getattr(response, "usage", None)
        self._add_usage(getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0))
        return "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )


class OpenAIProvider(LLMProvider):
    api_key_env = "OPENAI_API_KEY"
    base_url: Optional[str] = None  # None = OpenAI itself

    def complete(self, prompt: str) -> str:
        from openai import OpenAI  # pip install openai

        client = OpenAI(
            api_key=_require_key(self.api_key_env),
            base_url=self.base_url,
            timeout=self.config.timeout,
        )
        kwargs = dict(
            model=self.config.model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        kwargs.update(self.extra_kwargs())
        response = client.chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)
        self._add_usage(getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0))
        return response.choices[0].message.content or ""

    def extra_kwargs(self) -> dict:
        return {}


class DeepSeekProvider(OpenAIProvider):
    """DeepSeek exposes an OpenAI-compatible API, so only the key and URL differ.

    JSON output mode requires the word "json" in the prompt; the system prompt
    and the classification prompt both contain it.
    """

    api_key_env = "DEEPSEEK_API_KEY"
    base_url = "https://api.deepseek.com"

    def extra_kwargs(self) -> dict:
        # DeepSeek's default output limit can be too short for long JSON replies
        return {"max_tokens": self.config.max_tokens}


class GeminiProvider(LLMProvider):
    def complete(self, prompt: str) -> str:
        from google import genai  # pip install google-genai

        client = genai.Client(api_key=_require_key("GEMINI_API_KEY"))
        gen_config = {
            "system_instruction": SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            "max_output_tokens": self.config.max_tokens,
        }
        if self.config.temperature is not None:
            gen_config["temperature"] = self.config.temperature
        response = client.models.generate_content(
            model=self.config.model, contents=prompt, config=gen_config
        )
        meta = getattr(response, "usage_metadata", None)
        self._add_usage(
            getattr(meta, "prompt_token_count", 0), getattr(meta, "candidates_token_count", 0)
        )
        return response.text or ""


class OllamaProvider(LLMProvider):
    """Local models through Ollama's native API (not the OpenAI-compatible one).

    The native API lets us set `num_ctx` per request. This matters: if the
    prompt is longer than the context window, Ollama drops the excess silently
    and the classification quietly gets worse. The prompt alone is several
    thousand tokens, so keep num_ctx at 16k or more.

    From WSL, a server running on Windows is usually not reachable at
    localhost; set OLLAMA_HOST (for example http://<windows-ip>:11434) or
    enable mirrored networking in .wslconfig.
    """

    def complete(self, prompt: str) -> str:
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        if not host.startswith("http"):
            host = f"http://{host}"
        options = {"num_ctx": self.config.num_ctx, "num_predict": self.config.max_tokens}
        if self.config.temperature is not None:
            options["temperature"] = self.config.temperature
        body = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "format": "json",
            "stream": False,
            "options": options,
        }
        request = urllib.request.Request(
            f"{host}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code == 404:
                raise ConfigurationError(
                    f"Ollama has no model '{self.config.model}'. Run: ollama pull {self.config.model}"
                ) from exc
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ConfigurationError(
                f"Could not reach Ollama at {host} ({exc}). Is `ollama serve` running? "
                "From WSL, set OLLAMA_HOST to the Windows host address."
            ) from exc
        prompt_tokens = data.get("prompt_eval_count", 0)
        if prompt_tokens and prompt_tokens >= 0.95 * self.config.num_ctx:
            raise RuntimeError(
                f"Prompt used {prompt_tokens} tokens, filling the {self.config.num_ctx}-token "
                "context window; it was probably truncated. Increase llm.num_ctx."
            )
        self._add_usage(prompt_tokens, data.get("eval_count", 0))
        return (data.get("message") or {}).get("content", "")


class MockProvider(LLMProvider):
    """Offline provider for testing the pipeline without an API key.

    Returns one segment covering every turn in the prompt, flagged for review.
    """

    def complete(self, prompt: str) -> str:
        turns = [int(n) for n in re.findall(r"^\[Turn (\d+)\]", prompt, flags=re.MULTILINE)]
        start, end = (min(turns), max(turns)) if turns else (1, 1)
        title_match = re.search(r"^\[Turn \d+\] User: (.+)$", prompt, flags=re.MULTILINE)
        title = (title_match.group(1)[:60] if title_match else "Untitled").strip()
        result = {
            "conversation_title": title,
            "segments": [
                {
                    "segment_id": 1,
                    "turn_start": start,
                    "turn_end": end,
                    "title": title,
                    "aliases": [],
                    "summary": "Mock summary (no LLM was called).",
                    "key_points": ["Generated by the mock provider."],
                    "topic_code": 10,
                    "topic_name": "AI & Tools",
                    "secondary_topics": [],
                    "decision_path": "mock",
                    "nature_code": 1,
                    "nature_name": "Knowledge",
                    "folder": "11",
                    "project": None,
                    "is_new_project": False,
                    "tags": ["LLM"],
                    "new_tags": [],
                    "new_tag_synonyms": {},
                    "extract_suggestion": None,
                    "contains_personal_info": False,
                    "confidence": 0.5,
                    "needs_review": True,
                    "review_reason": "Mock provider: replace with a real LLM.",
                }
            ],
            "discarded_turns": [],
        }
        self._add_usage(len(prompt) // 4, 400)  # rough estimate, for testing the reports
        return json.dumps(result, ensure_ascii=False)


PROVIDERS = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "deepseek": DeepSeekProvider,
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
    "mock": MockProvider,
}


def get_provider(config: LLMConfig) -> LLMProvider:
    try:
        cls = PROVIDERS[config.provider]
    except KeyError:
        raise ValueError(
            f"Unknown LLM provider '{config.provider}'. Choose one of: {', '.join(PROVIDERS)}"
        ) from None
    if config.provider != "mock" and not config.model:
        raise ValueError("Set llm.model in your config file.")
    return cls(config)
