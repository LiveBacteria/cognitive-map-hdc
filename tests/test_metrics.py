from __future__ import annotations

import numpy as np

from cognitive_map_hdc.metrics.abstain import abstain_gate
from cognitive_map_hdc.metrics.lrc_roundtrip import evaluate_roundtrip
from cognitive_map_hdc.types import ReductionDecision, VectorStore
from cognitive_map_hdc.metrics.collapse import evaluate_separability


def test_abstain_gate() -> None:
    decisions = [
        ReductionDecision("abstain", None, None, 0.1, 0.0, "neg"),
        ReductionDecision("emit", "dog", None, 0.9, 0.2, "pos"),
        ReductionDecision("abstain", None, None, 0.2, 0.0, "neg"),
    ]
    labels = [True, False, True]
    out = abstain_gate(decisions, labels)
    assert "checks" in out


def test_roundtrip_metric() -> None:
    pairs = [("dog", "dog"), ("vehicle", "car"), ("happy", "joyful")]
    out = evaluate_roundtrip(pairs)
    assert out["near_rate"] >= out["exact_rate"]


def test_separability_metric() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(200, 128)).astype(np.float32)
    base = base / (np.linalg.norm(base, axis=1, keepdims=True) + 1e-8)
    local = VectorStore(node_ids=[str(i) for i in range(200)], vectors=base, kind="local", normalized=True)
    recursive = VectorStore(node_ids=[str(i) for i in range(200)], vectors=(base + 0.01 * rng.normal(size=base.shape)).astype(np.float32), kind="recursive", normalized=False)
    out = evaluate_separability(local=local, recursive=recursive, sample_size=5000)
    assert "checks" in out

