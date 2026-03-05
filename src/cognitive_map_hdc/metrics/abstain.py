"""Abstention metrics and gates."""

from __future__ import annotations

from cognitive_map_hdc.types import ReductionDecision


def abstain_metrics(decisions: list[ReductionDecision], is_negative_case: list[bool]) -> dict[str, float]:
    if not decisions:
        return {"failure_to_abstain": 0.0, "abstain_precision": 0.0}
    total_neg = sum(1 for flag in is_negative_case if flag)
    emitted_on_neg = 0
    abstain_count = 0
    true_abstain = 0
    for decision, negative in zip(decisions, is_negative_case):
        emitted = decision.action in {"emit", "emit_relation"}
        abstained = decision.action == "abstain"
        if negative and emitted:
            emitted_on_neg += 1
        if abstained:
            abstain_count += 1
            if negative:
                true_abstain += 1
    failure = float(emitted_on_neg / max(1, total_neg))
    precision = float(true_abstain / max(1, abstain_count))
    return {"failure_to_abstain": failure, "abstain_precision": precision}


def abstain_gate(decisions: list[ReductionDecision], is_negative_case: list[bool]) -> dict[str, object]:
    metrics = abstain_metrics(decisions, is_negative_case)
    checks = {
        "failure_to_abstain": metrics["failure_to_abstain"] <= 0.15,
        "abstain_precision": metrics["abstain_precision"] >= 0.75,
    }
    return {**metrics, "checks": checks, "pass": all(checks.values())}

