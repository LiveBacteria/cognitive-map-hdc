"""Reduction operators with emit/abstain/preserve/emit_relation states."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from nltk.corpus import wordnet as wn

from cognitive_map_hdc.core.algebra import compose_query
from cognitive_map_hdc.core.hdc_primitives import bind, normalize_l2
from cognitive_map_hdc.core.similarity import topk_cosine_chunked
from cognitive_map_hdc.lrc.compose import superpose_span
from cognitive_map_hdc.lrc.grammar_filters import normalize_space, preserve_terminal_punctuation
from cognitive_map_hdc.types import (
    ExpansionResult,
    QueryWeights,
    ReductionDecision,
    ReducerConfig,
    ReducePassResult,
    SemanticSpan,
    VectorStore,
)
from cognitive_map_hdc.wordnet_graph.relation_vocab import EVAL_RELATIONS

FUNCTION_WORDS = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "in",
    "on",
    "at",
    "for",
    "with",
    "by",
    "from",
    "as",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "that",
    "which",
    "who",
    "whom",
    "whose",
    "this",
    "these",
    "those",
    "over",
    "under",
    "above",
    "below",
    "near",
    "into",
    "onto",
    "through",
    "across",
    "between",
    "around",
    "after",
    "before",
}

LEXICAL_BLACKLIST = {
    "deoxyadenosine monophosphate",
    "associate in nursing",
    "inch",
}


@dataclass(frozen=True)
class ReductionSpaces:
    seed_space: VectorStore | None = None
    local_space: VectorStore | None = None
    recursive_space: VectorStore | None = None
    relation_store: object | None = None


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return float(len(left & right) / len(union))


def _is_function_token(token: str) -> bool:
    lowered = token.strip().lower()
    return lowered in FUNCTION_WORDS


def _is_bad_lexical_candidate(word: str) -> bool:
    lowered = word.strip().lower()
    if not lowered:
        return True
    if lowered in FUNCTION_WORDS or lowered in LEXICAL_BLACKLIST:
        return True
    if " " in lowered:
        return True
    if len(lowered) < 3:
        return True
    if not all(ch.isalpha() or ch in {"-", "'"} for ch in lowered):
        return True
    return False


def _lexical_baseline(span: SemanticSpan, cfg: ReducerConfig) -> ReductionDecision:
    source_content_tokens = [token.lowered for token in span.source_tokens if not _is_function_token(token.lowered)]
    if not source_content_tokens:
        return ReductionDecision("preserve", None, None, 0.0, 0.0, "function_word_span")

    source_pos = {
        token.synset_id.split(".")[1]
        for token in span.source_tokens
        if token.synset_id and "." in token.synset_id and len(token.synset_id.split(".")) >= 3
    }
    bag = {term for term in (set(span.synonyms) | set(span.broader) | set(span.related)) if not _is_function_token(term)}
    if not bag:
        return ReductionDecision("preserve", None, None, 0.0, 0.0, "empty_semantic_bag")

    candidates: list[tuple[float, str]] = []
    for token in list(bag)[:64]:
        for synset in wn.synsets(token)[:3]:
            if source_pos and synset.pos() not in source_pos:
                continue
            lemmas = {name.replace("_", " ").lower() for name in synset.lemma_names()}
            score = _jaccard(bag, lemmas)
            if score > 0:
                winner = synset.lemma_names()[0].replace("_", " ").lower()
                if _is_bad_lexical_candidate(winner):
                    continue
                candidates.append((score, winner))
    if not candidates:
        return ReductionDecision("abstain", None, None, 0.0, 0.0, "no_lexical_candidates")

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_word = candidates[0]
    second_score = candidates[1][0] if len(candidates) > 1 else 0.0
    margin = max(0.0, best_score - second_score)
    strict_score_threshold = max(cfg.score_threshold, 0.45)
    strict_margin_threshold = max(cfg.margin_threshold, 0.08)
    if best_score < strict_score_threshold:
        return ReductionDecision("abstain", None, None, best_score, margin, "score_below_threshold")
    if margin < strict_margin_threshold:
        return ReductionDecision("abstain", None, None, best_score, margin, "margin_below_threshold")
    return ReductionDecision("emit", best_word, None, best_score, margin, "lexical_match")


def _vector_mode(
    span: SemanticSpan,
    cfg: ReducerConfig,
    mode: Literal["local_cleanup", "recursive_cleanup", "relation_first"],
    spaces: ReductionSpaces,
) -> ReductionDecision:
    if spaces.seed_space is None or spaces.local_space is None or spaces.recursive_space is None:
        return ReductionDecision("abstain", None, None, 0.0, 0.0, "missing_vector_spaces")
    ids = [token.synset_id for token in span.source_tokens if token.synset_id]
    if not ids:
        return ReductionDecision("preserve", None, None, 0.0, 0.0, "no_synset_ids")

    seed_vecs = [spaces.seed_space.vector_of(node_id) for node_id in ids if node_id in spaces.seed_space.node_ids]
    local_vecs = [spaces.local_space.vector_of(node_id) for node_id in ids if node_id in spaces.local_space.node_ids]
    rec_vecs = [spaces.recursive_space.vector_of(node_id) for node_id in ids if node_id in spaces.recursive_space.node_ids]
    if not seed_vecs or not local_vecs or not rec_vecs:
        return ReductionDecision("abstain", None, None, 0.0, 0.0, "span_missing_vectors")

    seed_mean = normalize_l2(np.mean(np.stack(seed_vecs).astype(np.float32), axis=0))
    local_mean = normalize_l2(np.mean(np.stack(local_vecs).astype(np.float32), axis=0))
    rec_mean = normalize_l2(np.mean(np.stack(rec_vecs).astype(np.float32), axis=0))

    if mode == "local_cleanup":
        query = local_mean
        search_space = spaces.local_space
    elif mode == "recursive_cleanup":
        query = rec_mean
        search_space = spaces.recursive_space
    else:
        query = compose_query(seed_mean, local_mean, rec_mean, QueryWeights())
        search_space = spaces.recursive_space

    if mode == "relation_first" and spaces.relation_store is not None:
        rel_scores: list[tuple[float, str]] = []
        for rel_name in EVAL_RELATIONS:
            rel_vec = spaces.relation_store.vectors.get(rel_name)
            if rel_vec is None:
                continue
            rel_score = float(np.dot(query, normalize_l2(rel_vec.astype(np.float32))))
            rel_scores.append((rel_score, rel_name))
        if rel_scores:
            rel_scores.sort(reverse=True)
            rel_score, rel_name = rel_scores[0]
            rel_margin = rel_score - (rel_scores[1][0] if len(rel_scores) > 1 else 0.0)
            if rel_score >= cfg.score_threshold and rel_margin >= cfg.margin_threshold:
                return ReductionDecision(
                    action="emit_relation",
                    winner=None,
                    relation=rel_name,
                    score=rel_score,
                    margin=rel_margin,
                    reason="relation_first_emission",
                )
            query = bind(query, spaces.relation_store.vectors.get(rel_name, query))

    hits = topk_cosine_chunked(query, search_space, top_k=2, channel=search_space.kind)
    if not hits:
        return ReductionDecision("abstain", None, None, 0.0, 0.0, "empty_search_hits")
    best = hits[0]
    second = hits[1].score if len(hits) > 1 else 0.0
    margin = max(0.0, best.score - second)
    if best.score < cfg.score_threshold:
        return ReductionDecision("abstain", None, None, best.score, margin, "score_below_threshold")
    if margin < cfg.margin_threshold:
        return ReductionDecision("abstain", None, None, best.score, margin, "margin_below_threshold")
    winner = best.node_id.split(".", 1)[0].replace("_", " ")
    return ReductionDecision("emit", winner, None, best.score, margin, f"{mode}_match")


def reduce_span(
    span: SemanticSpan,
    mode: Literal["lexical", "local_cleanup", "recursive_cleanup", "relation_first"],
    reducer_config: ReducerConfig,
    spaces: ReductionSpaces,
) -> ReductionDecision:
    if mode == "lexical":
        return _lexical_baseline(span, reducer_config)
    return _vector_mode(span, reducer_config, mode=mode, spaces=spaces)


def run_reduce_pass(
    expansion: ExpansionResult,
    mode: Literal["lexical", "local_cleanup", "recursive_cleanup", "relation_first"],
    reducer_config: ReducerConfig,
    spaces: ReductionSpaces,
) -> ReducePassResult:
    decisions: list[ReductionDecision] = []
    out_tokens: list[str] = []
    changed = False
    idx = 0
    max_window = max(1, reducer_config.max_window_tokens)

    while idx < len(expansion.tokens):
        accepted: tuple[ReductionDecision, int, str] | None = None
        window_end = min(len(expansion.tokens), idx + max_window)

        # Longest-window-first reduction enables overlap-driven cleanup while
        # keeping abstain/preserve fallback deterministic.
        for end in range(window_end, idx + 1, -1):
            if end - idx < 2:
                continue
            span = superpose_span(expansion, idx, end)
            content_count = sum(1 for token in span.source_tokens if not _is_function_token(token.lowered))
            if content_count < 2:
                continue
            decision = reduce_span(span=span, mode=mode, reducer_config=reducer_config, spaces=spaces)
            if decision.action in {"emit", "emit_relation"}:
                accepted = (decision, end, span.source_text)
                break

        if accepted is None:
            span = superpose_span(expansion, idx, idx + 1)
            source_token = span.source_tokens[0].token
            if _is_function_token(source_token):
                decision = ReductionDecision("preserve", None, None, 0.0, 0.0, "function_word_hard_preserve")
            else:
                decision = reduce_span(span=span, mode=mode, reducer_config=reducer_config, spaces=spaces)
            accepted = (decision, idx + 1, source_token)

        decision, next_idx, source_text = accepted
        decisions.append(decision)
        if decision.action == "emit" and decision.winner:
            out_tokens.append(decision.winner)
            changed = changed or (decision.winner.lower() != source_text.lower())
        elif decision.action == "emit_relation" and decision.relation:
            out_tokens.append(f"<rel:{decision.relation}>")
            changed = True
        else:
            out_tokens.append(source_text)
        idx = next_idx

    reduced = normalize_space(" ".join(out_tokens))
    reduced = preserve_terminal_punctuation(expansion.source_text, reduced)
    return ReducePassResult(output_text=reduced, decisions=tuple(decisions), changed=changed)
