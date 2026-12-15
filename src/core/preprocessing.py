"""Deterministic social-media text normalization helper."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


def _emoji_module():
    try:
        import emoji
    except ImportError as exc:
        raise RuntimeError("The 'emoji' package is required for symbol preprocessing") from exc
    return emoji


def extract_emoji_sequence(text: str) -> list[str]:
    """Extract Unicode emoji sequences in order from raw text."""
    emoji = _emoji_module()
    return [item["emoji"] for item in emoji.emoji_list(str(text))]


def _remove_duplicate_emoji_runs(text: str) -> str:
    emoji = _emoji_module()
    matches = emoji.emoji_list(text)
    if not matches:
        return text
    output: list[str] = []
    cursor = 0
    previous_token: str | None = None
    previous_end = -1
    for item in matches:
        start, end, token = item["match_start"], item["match_end"], item["emoji"]
        between = text[cursor:start]
        if between:
            previous_token = None
        output.append(between)
        if not (start == previous_end and token == previous_token):
            output.append(token)
        previous_token = token
        previous_end = end
        cursor = end
    output.append(text[cursor:])
    return "".join(output)


def _remove_duplicate_alpha_chars(text: str) -> str:
    previous: str | None = None
    output: list[str] = []
    for character in text:
        if character.isalpha() and character == previous:
            continue
        output.append(character)
        previous = character
    return "".join(output)


def _read_teencode(path: Path) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
    return tuple(pairs)


@dataclass(frozen=True)
class ImmutablePreprocessor:
    """Deterministic text normalizer used when normalized text policy is selected."""

    patterns: tuple[tuple[str, str], ...]
    teencode: tuple[tuple[str, str], ...]
    version: str = "caliemo_preproc_v1"

    @classmethod
    def from_docs(cls, docs_dir: str | Path) -> "ImmutablePreprocessor":
        docs_dir = Path(docs_dir)
        patterns_path = docs_dir / "patterns.json"
        teencode_path = docs_dir / "teencode4.txt"
        if not patterns_path.is_file() or not teencode_path.is_file():
            raise FileNotFoundError(
                f"Expected patterns.json and teencode4.txt under {docs_dir.resolve()}"
            )
        with patterns_path.open("r", encoding="utf-8") as handle:
            patterns: Mapping[str, str] = json.load(handle)
        return cls(tuple(patterns.items()), _read_teencode(teencode_path))

    def __call__(self, original_text: str) -> str:
        text = str(original_text).lower()
        for pattern, replacement in self.patterns:
            text = re.sub(pattern, replacement, text)
        text = _remove_duplicate_alpha_chars(text)
        text = _remove_duplicate_emoji_runs(text)
        for old, new in self.teencode:
            text = re.sub(rf"\b{re.escape(old)}\b", new, text)
        text = re.sub(r"(?<![.,!?;:])\n", ". ", text)
        text = re.sub(r"\n([.,!?;:])?", r" \1", text)
        text = re.sub(r"([.,!?;:])", r" \1 ", text)
        return re.sub(r"\s+", " ", text).strip()


__all__ = ["ImmutablePreprocessor", "extract_emoji_sequence"]
