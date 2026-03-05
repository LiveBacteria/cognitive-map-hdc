"""Local one-hop relation compilation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cognitive_map_hdc.core.hdc_primitives import bind, normalize_l2
from cognitive_map_hdc.types import RelationStore, VectorStore, WordNetGraph


@dataclass(frozen=True)
class LocalCompileConfig:
    include_incoming: bool = True
    incoming_weight: float = 1.0
    outgoing_weight: float = 1.0
    residual_weight: float = 1.0


def compile_local_vectors(
    graph: WordNetGraph,
    seeds: VectorStore,
    relation_vectors: RelationStore,
    config: LocalCompileConfig,
) -> VectorStore:
    if graph.node_ids != seeds.node_ids:
        raise ValueError("graph and seeds must share node ordering.")

    seed = normalize_l2(seeds.vectors.astype(np.float32))
    n, d = seed.shape
    local = np.zeros((n, d), dtype=np.float32)

    for idx in range(n):
        message = np.zeros(d, dtype=np.float32)
        msg_count = 0.0
        for relation, out_lists in graph.out_adj.items():
            rel_vec = relation_vectors.vectors[relation].astype(np.float32)
            for dst in out_lists[idx]:
                message += config.outgoing_weight * bind(rel_vec, seed[dst])
                msg_count += config.outgoing_weight
            if config.include_incoming:
                inv_vec = relation_vectors.inverse_vectors[relation].astype(np.float32)
                for src in graph.in_adj[relation][idx]:
                    message += config.incoming_weight * bind(inv_vec, seed[src])
                    msg_count += config.incoming_weight
        if msg_count > 0:
            message /= msg_count
        local[idx] = config.residual_weight * seed[idx] + message

    local = normalize_l2(local).astype(np.float16)
    return VectorStore(
        node_ids=list(graph.node_ids),
        vectors=local,
        kind="local",
        normalized=True,
        metadata={
            "include_incoming": config.include_incoming,
            "incoming_weight": config.incoming_weight,
            "outgoing_weight": config.outgoing_weight,
            "residual_weight": config.residual_weight,
        },
    )

