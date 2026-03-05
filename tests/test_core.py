from __future__ import annotations

import numpy as np

from cognitive_map_hdc.core.algebra import compose_query
from cognitive_map_hdc.core.hdc_primitives import bind, cosine_similarity, generate_bipolar, normalize_l2
from cognitive_map_hdc.core.similarity import topk_cosine_chunked
from cognitive_map_hdc.types import QueryWeights, VectorStore


def test_bind_self_inverse_property() -> None:
    v1 = generate_bipolar(2048, seed=1).astype(np.float32)
    v2 = generate_bipolar(2048, seed=2).astype(np.float32)
    bound = bind(v1, v2)
    recovered = bind(v1, bound)
    assert cosine_similarity(v2, recovered) > 0.99


def test_compose_query_unit_norm() -> None:
    a = normalize_l2(generate_bipolar(1024, seed=4).astype(np.float32))
    b = normalize_l2(generate_bipolar(1024, seed=5).astype(np.float32))
    c = normalize_l2(generate_bipolar(1024, seed=6).astype(np.float32))
    q = compose_query(a, b, c, QueryWeights())
    norm = float(np.linalg.norm(q))
    assert abs(norm - 1.0) < 1e-4


def test_topk_chunked_returns_expected_self() -> None:
    matrix = np.stack(
        [
            normalize_l2(generate_bipolar(512, seed=10).astype(np.float32)),
            normalize_l2(generate_bipolar(512, seed=11).astype(np.float32)),
            normalize_l2(generate_bipolar(512, seed=12).astype(np.float32)),
        ]
    )
    space = VectorStore(node_ids=["a", "b", "c"], vectors=matrix, kind="test", normalized=True)
    hits = topk_cosine_chunked(space.vectors[1], space, top_k=2)
    assert hits[0].node_id == "b"

