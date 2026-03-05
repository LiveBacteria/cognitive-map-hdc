"""Semantic span superposition for LRC reduction."""

from __future__ import annotations

from cognitive_map_hdc.types import ExpansionResult, SemanticSpan


def superpose_span(expansion: ExpansionResult, start: int, end: int) -> SemanticSpan:
    tokens = expansion.tokens[start:end]
    if not tokens:
        raise ValueError("Empty span.")
    definitions = tuple(token.definition for token in tokens)
    synonyms = tuple(sorted({term for token in tokens for term in token.synonyms}))
    broader = tuple(sorted({term for token in tokens for term in token.broader}))
    related = tuple(sorted({term for token in tokens for term in token.related}))
    source_text = " ".join(token.token for token in tokens)
    return SemanticSpan(
        start=start,
        end=end,
        source_tokens=tokens,
        source_text=source_text,
        definitions=definitions,
        synonyms=synonyms,
        broader=broader,
        related=related,
    )

