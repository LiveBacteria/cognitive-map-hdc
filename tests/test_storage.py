from __future__ import annotations

import json

import numpy as np
import pytest

from cognitive_map_hdc.types import VectorStore
from cognitive_map_hdc.wordvec.seeds import load_vector_store, save_vector_store


def test_norm_audit_fails_on_bad_metadata(tmp_path) -> None:
    vectors = np.random.default_rng(42).normal(size=(8, 64)).astype(np.float32)
    store = VectorStore(
        node_ids=[f"id_{i}" for i in range(8)],
        vectors=vectors,
        kind="bad",
        normalized=False,
    )
    meta_path = save_vector_store(store, tmp_path, dtype="float16", normalize=False)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["normalized"] = True
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        _ = load_vector_store(meta_path)

