"""Identity-retention metrics and gates."""

from __future__ import annotations

import numpy as np

from cognitive_map_hdc.core.hdc_primitives import normalize_l2
from cognitive_map_hdc.types import VectorStore


def identity_cosines(seed: VectorStore, target: VectorStore, indices: list[int]) -> np.ndarray:
    a = normalize_l2(seed.vectors[indices].astype(np.float32))
    b = normalize_l2(target.vectors[indices].astype(np.float32))
    return np.einsum("ij,ij->i", a, b).astype(np.float32)


def evaluate_identity_gates(seed: VectorStore, local: VectorStore, recursive: VectorStore, indices: list[int]) -> dict[str, object]:
    local_cos = identity_cosines(seed=seed, target=local, indices=indices)
    recursive_cos = identity_cosines(seed=seed, target=recursive, indices=indices)

    local_median = float(np.median(local_cos))
    rec_median = float(np.median(recursive_cos))
    local_p10 = float(np.quantile(local_cos, 0.10))
    rec_p10 = float(np.quantile(recursive_cos, 0.10))

    checks = {
        "median_relative": rec_median >= (local_median - 0.02),
        "p10_relative": rec_p10 >= (local_p10 - 0.03),
        "median_absolute": rec_median >= 0.16,
    }
    return {
        "local_median": local_median,
        "recursive_median": rec_median,
        "local_p10": local_p10,
        "recursive_p10": rec_p10,
        "checks": checks,
        "pass": all(checks.values()),
    }

