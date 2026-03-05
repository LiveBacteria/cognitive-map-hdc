"""Similarity and nearest-neighbor search utilities."""

from __future__ import annotations

import numpy as np

from cognitive_map_hdc.core.hdc_primitives import normalize_l2
from cognitive_map_hdc.types import SearchHit, VectorStore


def topk_cosine_chunked(
    query: np.ndarray,
    space: VectorStore,
    top_k: int = 10,
    chunk_size: int = 8192,
    channel: str = "default",
) -> list[SearchHit]:
    q = normalize_l2(query).astype(np.float32)
    matrix = space.vectors.astype(np.float32, copy=False)
    n_rows = matrix.shape[0]
    scores = np.empty(n_rows, dtype=np.float32)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunk = matrix[start:end]
        scores[start:end] = np.dot(chunk, q)
    top_idx = np.argsort(scores)[-top_k:][::-1]
    return [
        SearchHit(node_id=space.node_ids[idx], score=float(scores[idx]), channel=channel)
        for idx in top_idx
    ]


def random_pair_cosines(vectors: np.ndarray, sample_size: int, seed: int = 13) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = vectors.shape[0]
    if n < 2:
        return np.array([], dtype=np.float32)
    a_idx = rng.integers(0, n, size=sample_size)
    b_idx = rng.integers(0, n, size=sample_size)
    same_mask = a_idx == b_idx
    if np.any(same_mask):
        b_idx[same_mask] = (b_idx[same_mask] + 1) % n
    a = vectors[a_idx].astype(np.float32)
    b = vectors[b_idx].astype(np.float32)
    a = normalize_l2(a)
    b = normalize_l2(b)
    return np.einsum("ij,ij->i", a, b).astype(np.float32)

