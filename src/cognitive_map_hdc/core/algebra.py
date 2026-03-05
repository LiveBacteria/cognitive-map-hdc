"""Higher-level algebra helpers."""

from __future__ import annotations

import numpy as np

from cognitive_map_hdc.core.hdc_primitives import normalize_l2
from cognitive_map_hdc.types import HDVector, QueryWeights, VectorStore


def compose_query(
    seed_vec: HDVector,
    local_vec: HDVector,
    recursive_vec: HDVector,
    w: QueryWeights,
) -> HDVector:
    weights = w.as_array()
    query = (
        weights[0] * seed_vec.astype(np.float32)
        + weights[1] * local_vec.astype(np.float32)
        + weights[2] * recursive_vec.astype(np.float32)
    )
    return normalize_l2(query)


def compose_space(
    seed_space: VectorStore,
    local_space: VectorStore,
    recursive_space: VectorStore,
    w: QueryWeights,
) -> VectorStore:
    if seed_space.node_ids != local_space.node_ids or seed_space.node_ids != recursive_space.node_ids:
        raise ValueError("All spaces must share identical node ordering.")
    weights = w.as_array()
    combined = (
        weights[0] * seed_space.vectors.astype(np.float32)
        + weights[1] * local_space.vectors.astype(np.float32)
        + weights[2] * recursive_space.vectors.astype(np.float32)
    )
    combined = normalize_l2(combined).astype(np.float16)
    return VectorStore(
        node_ids=list(seed_space.node_ids),
        vectors=combined,
        kind="composed",
        normalized=True,
        metadata={"weights": {"alpha": float(weights[0]), "beta": float(weights[1]), "gamma": float(weights[2])}},
    )

