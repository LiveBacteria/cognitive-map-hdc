"""Graph-proximity correlation metrics with stratified sampling and bootstrap CIs."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
from scipy.stats import spearmanr

from cognitive_map_hdc.wordnet_graph.graph_views import to_undirected_projection
from cognitive_map_hdc.types import VectorStore, WordNetGraph

BUCKETS = ("1", "2", "3", "4", "5", ">5")


def _distance_bucket(distance: int | None) -> str:
    if distance is None or distance > 5:
        return ">5"
    return str(distance)


def stratified_pair_sample(
    graph: WordNetGraph,
    relations: tuple[str, ...],
    n_pairs: int = 2_000_000,
    seed: int = 31,
) -> dict[str, np.ndarray]:
    g = to_undirected_projection(graph=graph, relations=relations)
    rng = np.random.default_rng(seed)
    target_per_bucket = n_pairs // len(BUCKETS)
    sampled: dict[str, list[tuple[int, int, int]]] = {bucket: [] for bucket in BUCKETS}

    cache: dict[int, dict[int, int]] = {}
    max_tries = n_pairs * 40
    tries = 0
    n = graph.node_count

    while tries < max_tries and any(len(sampled[b]) < target_per_bucket for b in BUCKETS):
        tries += 1
        src = int(rng.integers(0, n))
        dst = int(rng.integers(0, n))
        if src == dst:
            continue
        if src not in cache:
            cache[src] = nx.single_source_shortest_path_length(g, source=src, cutoff=6)
        distance = cache[src].get(dst)
        bucket = _distance_bucket(distance)
        if len(sampled[bucket]) >= target_per_bucket:
            continue
        sampled[bucket].append((src, dst, int(distance) if distance is not None else 6))

    packed: dict[str, np.ndarray] = {}
    for bucket in BUCKETS:
        arr = np.array(sampled[bucket], dtype=np.int32)
        packed[bucket] = arr
    return packed


def _pair_cosines(vectors: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    if len(pairs) == 0:
        return np.array([], dtype=np.float32)
    left = vectors[pairs[:, 0]].astype(np.float32)
    right = vectors[pairs[:, 1]].astype(np.float32)
    return np.einsum("ij,ij->i", left, right).astype(np.float32)


def proximity_correlation_with_ci(
    local: VectorStore,
    recursive: VectorStore,
    pair_buckets: dict[str, np.ndarray],
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> dict[str, object]:
    all_pairs = []
    for bucket, arr in pair_buckets.items():
        if len(arr) == 0:
            continue
        all_pairs.append(arr)
    if not all_pairs:
        return {"pass": False, "reason": "no_pairs"}

    pairs = np.concatenate(all_pairs, axis=0)
    distances = pairs[:, 2].astype(np.float32)
    local_sim = _pair_cosines(local.vectors, pairs)
    recursive_sim = _pair_cosines(recursive.vectors, pairs)
    rank_distance = -distances

    local_rho = float(spearmanr(rank_distance, local_sim).statistic)
    recursive_rho = float(spearmanr(rank_distance, recursive_sim).statistic)
    delta = recursive_rho - local_rho

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstrap, dtype=np.float32)
    n = len(pairs)
    for idx in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        d = rank_distance[sample_idx]
        l = local_sim[sample_idx]
        r = recursive_sim[sample_idx]
        dl = float(spearmanr(d, r).statistic - spearmanr(d, l).statistic)
        deltas[idx] = dl
    ci_low, ci_high = np.quantile(deltas, [0.025, 0.975]).tolist()

    checks = {"delta_floor": delta >= 0.03, "ci_above_zero": ci_low > 0.0}
    return {
        "local_rho": local_rho,
        "recursive_rho": recursive_rho,
        "delta_rho": delta,
        "delta_ci_low": float(ci_low),
        "delta_ci_high": float(ci_high),
        "checks": checks,
        "pass": all(checks.values()),
        "pair_count": int(n),
    }

