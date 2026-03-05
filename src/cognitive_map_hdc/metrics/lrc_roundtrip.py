"""LRC round-trip evaluation metrics."""

from __future__ import annotations

from difflib import SequenceMatcher


def roundtrip_similarity(source: str, reduced: str) -> float:
    return float(SequenceMatcher(None, source.lower().strip(), reduced.lower().strip()).ratio())


def evaluate_roundtrip(cases: list[tuple[str, str]]) -> dict[str, float]:
    if not cases:
        return {"exact_rate": 0.0, "near_rate": 0.0, "mean_similarity": 0.0}
    exact = 0
    near = 0
    sims = []
    for source, reduced in cases:
        sim = roundtrip_similarity(source, reduced)
        sims.append(sim)
        if source.lower().strip() == reduced.lower().strip():
            exact += 1
        if sim >= 0.80:
            near += 1
    total = len(cases)
    return {
        "exact_rate": exact / total,
        "near_rate": near / total,
        "mean_similarity": sum(sims) / total,
    }

