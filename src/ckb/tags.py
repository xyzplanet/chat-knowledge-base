"""Tag dictionary: one canonical tag per concept, with its synonyms.

File format, one tag per line:

    canonical tag | synonym 1, synonym 2, ...

Lines starting with '#' and blank lines are ignored.
"""

from __future__ import annotations

from pathlib import Path


class TagDictionary:
    def __init__(self, entries: dict[str, list[str]] | None = None, raw_text: str = ""):
        self.entries: dict[str, list[str]] = entries or {}
        self.raw_text = raw_text
        self._lookup: dict[str, str] = {}
        for canonical, synonyms in self.entries.items():
            self._lookup[canonical.casefold()] = canonical
            for syn in synonyms:
                self._lookup.setdefault(syn.casefold(), canonical)

    @classmethod
    def load(cls, path: Path) -> "TagDictionary":
        path = Path(path)
        if not path.exists():
            return cls()
        text = path.read_text(encoding="utf-8")
        return cls(cls.parse(text), raw_text=text)

    @staticmethod
    def parse(text: str) -> dict[str, list[str]]:
        entries: dict[str, list[str]] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            canonical, _, rest = line.partition("|")
            canonical = canonical.strip()
            if not canonical:
                continue
            synonyms = [s.strip() for s in rest.split(",") if s.strip()]
            entries[canonical] = synonyms
        return entries

    def prompt_text(self) -> str:
        """The dictionary as sent to the model (comments removed)."""
        return "\n".join(
            f"{c} | {', '.join(s)}" if s else c for c, s in self.entries.items()
        )

    def canonical(self, tag: str) -> str | None:
        return self._lookup.get(tag.strip().casefold())

    def normalise(self, tags: list[str]) -> tuple[list[str], list[str]]:
        """Map tags to canonical forms.

        Returns (normalised tags, tags that are not in the dictionary), with
        duplicates removed and the original order kept.
        """
        result: list[str] = []
        unknown: list[str] = []
        for tag in tags:
            tag = tag.strip()
            if not tag:
                continue
            canonical = self.canonical(tag)
            value = canonical or tag
            if canonical is None and tag not in unknown:
                unknown.append(tag)
            if value not in result:
                result.append(value)
        return result, unknown
