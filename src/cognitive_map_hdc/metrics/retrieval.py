"""Retrieval metrics."""

from __future__ import annotations


def recall_at_k(hits_by_query: list[list[str]], gold_by_query: list[set[str]], k: int) -> float:
    if not hits_by_query or not gold_by_query:
        return 0.0
    correct = 0
    total = min(len(hits_by_query), len(gold_by_query))
    for idx in range(total):
        preds = set(hits_by_query[idx][:k])
        gold = gold_by_query[idx]
        if preds & gold:
            correct += 1
    return float(correct / max(1, total))

