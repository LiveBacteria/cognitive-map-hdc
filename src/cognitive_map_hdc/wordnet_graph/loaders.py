"""WordNet graph construction."""

from __future__ import annotations

from collections import defaultdict

import nltk
import numpy as np
from nltk.corpus import wordnet as wn

from cognitive_map_hdc.types import WordNetGraph
from cognitive_map_hdc.wordnet_graph.relation_vocab import EVAL_RELATIONS, RELATION_GETTERS


def ensure_wordnet_available(download: bool = False) -> None:
    try:
        _ = wn.synsets("dog")
    except LookupError as error:
        if not download:
            raise RuntimeError(
                "WordNet unavailable. Run: python -m nltk.downloader wordnet omw-1.4"
            ) from error
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        _ = wn.synsets("dog")


def load_wordnet_graph(
    relations: tuple[str, ...] = EVAL_RELATIONS,
    include_pos: tuple[str, ...] | None = None,
    max_nodes: int | None = None,
) -> WordNetGraph:
    ensure_wordnet_available(download=False)
    include = set(include_pos) if include_pos else None

    synsets = []
    for synset in wn.all_synsets():
        if include is not None and synset.pos() not in include:
            continue
        synsets.append(synset)
        if max_nodes is not None and len(synsets) >= max_nodes:
            break

    node_ids = [syn.name() for syn in synsets]
    node_pos = [syn.pos() for syn in synsets]
    id_to_index = {syn.name(): idx for idx, syn in enumerate(synsets)}
    n = len(synsets)

    edges_by_relation: dict[str, list[tuple[int, int]]] = {name: [] for name in relations}
    out_adj: dict[str, list[list[int]]] = {name: [[] for _ in range(n)] for name in relations}
    in_adj: dict[str, list[list[int]]] = {name: [[] for _ in range(n)] for name in relations}

    for src_idx, synset in enumerate(synsets):
        for relation in relations:
            getter = RELATION_GETTERS.get(relation)
            if getter is None:
                raise ValueError(f"Unsupported relation: {relation}")
            targets = getter(synset)
            for target in targets:
                dst_idx = id_to_index.get(target.name())
                if dst_idx is None:
                    continue
                edges_by_relation[relation].append((src_idx, dst_idx))
                out_adj[relation][src_idx].append(dst_idx)
                in_adj[relation][dst_idx].append(src_idx)

    edge_counts = {relation: len(edges) for relation, edges in edges_by_relation.items()}
    return WordNetGraph(
        node_ids=node_ids,
        node_pos=node_pos,
        edges_by_relation=edges_by_relation,
        out_adj=out_adj,
        in_adj=in_adj,
        metadata={"relations": list(relations), "edge_counts": edge_counts},
    )


def sample_nodes_stratified_by_pos(graph: WordNetGraph, sample_size: int, seed: int = 11) -> list[int]:
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, pos in enumerate(graph.node_pos):
        buckets[pos].append(idx)
    if sample_size >= graph.node_count:
        return list(range(graph.node_count))
    pos_keys = sorted(buckets.keys())
    per_bucket = max(1, sample_size // max(1, len(pos_keys)))
    picked: list[int] = []
    for pos in pos_keys:
        indices = np.array(buckets[pos], dtype=np.int64)
        if len(indices) <= per_bucket:
            picked.extend(indices.tolist())
            continue
        selected = rng.choice(indices, size=per_bucket, replace=False)
        picked.extend(selected.tolist())
    if len(picked) < sample_size:
        remaining = np.setdiff1d(np.arange(graph.node_count), np.array(picked, dtype=np.int64), assume_unique=False)
        extra = rng.choice(remaining, size=(sample_size - len(picked)), replace=False)
        picked.extend(extra.tolist())
    return picked[:sample_size]
