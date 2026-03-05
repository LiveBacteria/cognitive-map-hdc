"""Cleanup memory helpers."""

from __future__ import annotations

import numpy as np

from cognitive_map_hdc.core.similarity import topk_cosine_chunked
from cognitive_map_hdc.types import SearchHit, VectorStore


def cleanup_decode(query_vec: np.ndarray, codebook: VectorStore, top_k: int = 10) -> list[SearchHit]:
    return topk_cosine_chunked(query=query_vec, space=codebook, top_k=top_k, channel=codebook.kind)

