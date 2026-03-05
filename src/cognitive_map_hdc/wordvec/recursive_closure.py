"""Bounded recursive relational closure."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cognitive_map_hdc.core.hdc_primitives import bind, normalize_l2
from cognitive_map_hdc.types import RelationStore, VectorStore, WordNetGraph


@dataclass(frozen=True)
class RecursiveClosureConfig:
    lambda_s: float = 0.78
    lambda_e: float = 0.14
    residual_gate: float = 0.08
    lambda_m: float = 0.18
    iterations: int = 3
    relation_weights: dict[str, float] = field(default_factory=dict)


def run_recursive_closure(
    graph: WordNetGraph,
    local_vectors: VectorStore,
    relation_vectors: RelationStore,
    config: RecursiveClosureConfig,
    seed_vectors: VectorStore | None = None,
) -> VectorStore:
    if graph.node_ids != local_vectors.node_ids:
        raise ValueError("graph and local_vectors must share node ordering.")
    if seed_vectors is not None and graph.node_ids != seed_vectors.node_ids:
        raise ValueError("graph and seed_vectors must share node ordering.")

    local = normalize_l2(local_vectors.vectors.astype(np.float32))
    seed = normalize_l2(seed_vectors.vectors.astype(np.float32)) if seed_vectors is not None else local.copy()
    current = local.copy()

    n, d = current.shape
    for _ in range(config.iterations):
        nxt = np.zeros((n, d), dtype=np.float32)
        for idx in range(n):
            message = np.zeros(d, dtype=np.float32)
            msg_count = 0.0
            for relation, out_lists in graph.out_adj.items():
                w = float(config.relation_weights.get(relation, 1.0))
                rel_vec = relation_vectors.vectors[relation].astype(np.float32)
                for dst in out_lists[idx]:
                    message += w * bind(rel_vec, current[dst])
                    msg_count += abs(w)
                inv_vec = relation_vectors.inverse_vectors[relation].astype(np.float32)
                for src in graph.in_adj[relation][idx]:
                    message += w * bind(inv_vec, current[src])
                    msg_count += abs(w)
            if msg_count > 0:
                message /= msg_count
            nxt[idx] = (
                config.lambda_s * seed[idx]
                + config.lambda_e * local[idx]
                + config.residual_gate * current[idx]
                + config.lambda_m * message
            )
        current = normalize_l2(nxt)

    return VectorStore(
        node_ids=list(graph.node_ids),
        vectors=current.astype(np.float16),
        kind="recursive",
        normalized=True,
        metadata={
            "lambda_s": config.lambda_s,
            "lambda_e": config.lambda_e,
            "residual_gate": config.residual_gate,
            "lambda_m": config.lambda_m,
            "iterations": config.iterations,
        },
    )
