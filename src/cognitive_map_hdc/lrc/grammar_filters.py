"""Lightweight grammar and token utilities for LRC outputs."""

from __future__ import annotations

import re

WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-']*")


def tokenize_words(text: str) -> list[str]:
    return [m.group(0) for m in WORD_RE.finditer(text)]


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def preserve_terminal_punctuation(source_text: str, reduced_text: str) -> str:
    reduced_text = reduced_text.strip()
    if not source_text:
        return reduced_text
    tail = source_text.rstrip()[-1]
    if tail in ".!?" and (not reduced_text or reduced_text[-1] not in ".!?"):
        return f"{reduced_text}{tail}"
    return reduced_text

