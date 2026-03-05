"""Hub-collapse and separability diagnostics."""

from __future__ import annotations

from collections import Counter

import numpy as np

from cognitive_map_hdc.core.similarity import random_pair_cosines, topk_cosine_chunked
from cognitive_map_hdc.types import VectorStore, WordNetGraph
from cognitive_map_hdc.wordnet_graph.graph_views import hub_nodes


def winner_distribution(space: VectorStore, query_indices: list[int]) -> dict[str, float]:
    counter: Counter[str] = Counter()
    for idx in query_indices:
        query = space.vectors[idx]
        hit = topk_cosine_chunked(query, space, top_k=1)[0]
        counter[hit.node_id] += 1
    total = float(sum(counter.values()) or 1.0)
    return {node_id: count / total for node_id, count in counter.items()}


def _normalized_entropy(probabilities: list[float]) -> float:
    if not probabilities:
        return 0.0
    p = np.array(probabilities, dtype=np.float64)
    p = p[p > 0.0]
    if len(p) == 0:
        return 0.0
    entropy = -np.sum(p * np.log(p))
    max_entropy = np.log(len(p))
    return float(entropy / max_entropy) if max_entropy > 0 else 0.0


def evaluate_hub_collapse(space: VectorStore, query_indices: list[int]) -> dict[str, object]:
    dist = winner_distribution(space, query_indices=query_indices)
    probs = sorted(dist.values(), reverse=True)
    max_top1 = float(probs[0]) if probs else 1.0
    top10 = float(sum(probs[:10])) if probs else 1.0
    entropy = _normalized_entropy(probs)
    checks = {
        "max_top1": max_top1 <= 0.015,
        "top10": top10 <= 0.12,
        "entropy": entropy >= 0.80,
    }
    return {"max_top1": max_top1, "top10_cumulative": top10, "entropy": entropy, "checks": checks, "pass": all(checks.values())}


def evaluate_separability(
    local: VectorStore,
    recursive: VectorStore,
    *,
    sample_size: int = 100_000,
    seed: int = 37,
) -> dict[str, object]:
    local_cos = random_pair_cosines(local.vectors, sample_size=sample_size, seed=seed)
    rec_cos = random_pair_cosines(recursive.vectors, sample_size=sample_size, seed=seed + 1)
    if len(local_cos) == 0 or len(rec_cos) == 0:
        return {"pass": False, "reason": "insufficient_samples"}
    mean_inflation = float(np.mean(rec_cos) - np.mean(local_cos))
    p95_inflation = float(np.quantile(rec_cos, 0.95) - np.quantile(local_cos, 0.95))
    checks = {"mean_inflation": mean_inflation <= 0.015, "p95_inflation": p95_inflation <= 0.03}
    return {
        "mean_inflation": mean_inflation,
        "p95_inflation": p95_inflation,
        "checks": checks,
        "pass": all(checks.values()),
    }


def evaluate_neighbor_hub_sanity(
    graph: WordNetGraph,
    recursive: VectorStore,
    query_indices: list[int],
    relations: tuple[str, ...],
) -> dict[str, object]:
    hubs = hub_nodes(graph=graph, relations=relations, quantile=0.995)
    if not hubs:
        return {"pass": False, "reason": "no_hubs"}
    fractions = []
    for idx in query_indices:
        query = recursive.vectors[idx]
        hits = topk_cosine_chunked(query, recursive, top_k=10)
        neighbor_idx = [recursive.index_of(hit.node_id) for hit in hits]
        hub_fraction = float(sum(1 for nid in neighbor_idx if nid in hubs) / max(1, len(neighbor_idx)))
        fractions.append(hub_fraction)
    med = float(np.median(fractions))
    p90 = float(np.quantile(fractions, 0.90))
    checks = {"median": med <= 0.20, "p90": p90 <= 0.40}
    return {"median_hub_fraction": med, "p90_hub_fraction": p90, "checks": checks, "pass": all(checks.values())}

