"""Deterministic lexical expansion over WordNet."""

from __future__ import annotations

from nltk.corpus import wordnet as wn

from cognitive_map_hdc.lrc.grammar_filters import normalize_space, tokenize_words
from cognitive_map_hdc.types import ExpansionResult, ExpansionToken

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


def _pick_synset(token: str):
    synsets = wn.synsets(token.lower())
    return synsets[0] if synsets else None


def _clip(definition: str, max_words: int = 12) -> str:
    words = definition.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def expand_text(text: str, style: str = "literal_first", graph=None) -> ExpansionResult:
    del graph
    tokens = tokenize_words(text)
    expanded: list[ExpansionToken] = []
    rendered_parts: list[str] = []
    for token in tokens:
        lowered = token.lower()
        if lowered in STOPWORDS:
            info = ExpansionToken(
                token=token,
                lowered=lowered,
                definition=lowered,
                synonyms=(lowered,),
                broader=(),
                related=(),
                synset_id=None,
            )
            expanded.append(info)
            rendered_parts.append(lowered)
            continue

        synset = _pick_synset(lowered)
        if synset is None:
            info = ExpansionToken(
                token=token,
                lowered=lowered,
                definition=lowered,
                synonyms=(lowered,),
                broader=(),
                related=(),
                synset_id=None,
            )
            expanded.append(info)
            rendered_parts.append(lowered)
            continue

        definition = synset.definition().strip() or lowered
        short_def = _clip(definition)
        synonyms = tuple(sorted({lemma.name().replace("_", " ").lower() for lemma in synset.lemmas()}))
        broader = tuple(
            sorted(
                {
                    name.replace("_", " ").lower()
                    for hypernym in synset.hypernyms()[:5]
                    for name in hypernym.lemma_names()
                }
            )
        )
        related = tuple(
            sorted(
                {
                    name.replace("_", " ").lower()
                    for hyponym in synset.hyponyms()[:12]
                    for name in hyponym.lemma_names()
                }
            )
        )
        info = ExpansionToken(
            token=token,
            lowered=lowered,
            definition=definition,
            synonyms=synonyms,
            broader=broader,
            related=related,
            synset_id=synset.name(),
        )
        expanded.append(info)

        if style == "literal_raw":
            rendered_parts.append(definition)
        elif style == "cloud_compact":
            compact = [short_def]
            if synonyms:
                compact.append(" ".join(synonyms[:2]))
            if broader:
                compact.append(" ".join(broader[:1]))
            rendered_parts.append(normalize_space(" ".join(compact)))
        else:
            rendered_parts.append(short_def)

    return ExpansionResult(
        source_text=text,
        tokens=tuple(expanded),
        expanded_text=normalize_space(" ".join(rendered_parts)),
    )

