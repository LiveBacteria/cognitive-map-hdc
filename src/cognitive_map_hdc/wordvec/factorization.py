"""Experimental factorization (non-blocking v1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cognitive_map_hdc.core.cleanup import cleanup_decode as _cleanup_decode
from cognitive_map_hdc.core.hdc_primitives import bind
from cognitive_map_hdc.types import SearchHit, VectorStore


@dataclass(frozen=True)
class ResonatorResult:
    factors: tuple[str, ...]
    confidence: float
    iterations: int
    converged: bool


def cleanup_decode(query_vec: np.ndarray, codebook: VectorStore, top_k: int = 10) -> list[SearchHit]:
    return _cleanup_decode(query_vec, codebook, top_k=top_k)


def resonator_decode(
    query_vec: np.ndarray,
    factor_spaces: list[VectorStore],
    max_iters: int = 10,
    tol: float = 1e-4,
) -> ResonatorResult:
    if not factor_spaces:
        raise ValueError("factor_spaces must not be empty.")

    estimates = [space.vectors[0].astype(np.float32).copy() for space in factor_spaces]
    names = [space.node_ids[0] for space in factor_spaces]

    previous_score = -1.0
    converged = False
    for iteration in range(1, max_iters + 1):
        for idx, space in enumerate(factor_spaces):
            residual = query_vec.astype(np.float32).copy()
            for jdx, estimate in enumerate(estimates):
                if jdx == idx:
                    continue
                residual = bind(residual, estimate)
            hit = _cleanup_decode(residual, space, top_k=1)[0]
            estimates[idx] = space.vector_of(hit.node_id).astype(np.float32)
            names[idx] = hit.node_id

        composed = estimates[0].copy()
        for estimate in estimates[1:]:
            composed = bind(composed, estimate)
        score = float(np.dot(composed, query_vec.astype(np.float32)) / (np.linalg.norm(composed) * np.linalg.norm(query_vec) + 1e-8))
        if abs(score - previous_score) < tol:
            converged = True
            return ResonatorResult(
                factors=tuple(names),
                confidence=score,
                iterations=iteration,
                converged=True,
            )
        previous_score = score

    return ResonatorResult(
        factors=tuple(names),
        confidence=max(previous_score, 0.0),
        iterations=max_iters,
        converged=converged,
    )

