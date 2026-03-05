"""LRC operator program execution."""

from __future__ import annotations

from dataclasses import dataclass

from cognitive_map_hdc.lrc.expand import expand_text
from cognitive_map_hdc.lrc.reduce import ReductionSpaces, run_reduce_pass
from cognitive_map_hdc.types import ProgramRunResult, ProgramStep, ReducerConfig


@dataclass(frozen=True)
class ProgramConfig:
    definition_style: str = "literal_first"
    reduce_mode: str = "lexical"
    reduce_cfg: ReducerConfig = ReducerConfig()
    recursive_limit: int = 12


def run_operator_program(
    text: str,
    program: tuple[str, ...],
    config: ProgramConfig,
    spaces: ReductionSpaces,
) -> ProgramRunResult:
    current = text
    steps: list[ProgramStep] = []
    seen = {current.lower().strip()}
    stop_reason = "completed"
    pending_expansion = None

    for idx, op in enumerate(program, start=1):
        if op.upper() == "E":
            expansion = expand_text(current, style=config.definition_style)
            steps.append(
                ProgramStep(
                    step=idx,
                    operation="E",
                    input_text=current,
                    output_text=expansion.expanded_text,
                    details={"token_count": len(expansion.tokens)},
                )
            )
            current = expansion.expanded_text
            pending_expansion = expansion
            continue

        if op.upper() == "R":
            if pending_expansion is not None:
                expansion = pending_expansion
                used_pending = True
            else:
                expansion = expand_text(current, style=config.definition_style)
                used_pending = False
            reduced = run_reduce_pass(expansion, mode=config.reduce_mode, reducer_config=config.reduce_cfg, spaces=spaces)
            steps.append(
                ProgramStep(
                    step=idx,
                    operation="R",
                    input_text=current,
                    output_text=reduced.output_text,
                    details={
                        "changed": reduced.changed,
                        "used_pending_expansion": used_pending,
                        "actions": [decision.action for decision in reduced.decisions],
                    },
                )
            )
            current = reduced.output_text
            pending_expansion = None
            continue

        if op.upper() == "R*":
            local_current = current
            iteration_count = 0
            local_reason = "max_steps_reached"
            action_trace: list[list[str]] = []
            local_pending = pending_expansion
            for _ in range(config.recursive_limit):
                iteration_count += 1
                if local_pending is not None:
                    expansion = local_pending
                    local_pending = None
                else:
                    expansion = expand_text(local_current, style=config.definition_style)
                reduced = run_reduce_pass(expansion, mode=config.reduce_mode, reducer_config=config.reduce_cfg, spaces=spaces)
                action_trace.append([decision.action for decision in reduced.decisions])
                normalized = reduced.output_text.lower().strip()
                local_current = reduced.output_text
                if not reduced.changed:
                    local_reason = "no_change"
                    break
                if normalized in seen:
                    local_reason = "cycle_detected"
                    break
                seen.add(normalized)
            steps.append(
                ProgramStep(
                    step=idx,
                    operation="R*",
                    input_text=current,
                    output_text=local_current,
                    details={"iterations": iteration_count, "stop_reason": local_reason, "actions": action_trace},
                )
            )
            current = local_current
            pending_expansion = None
            if local_reason != "max_steps_reached":
                stop_reason = local_reason
            continue

        raise ValueError(f"Unsupported operator: {op}")

    return ProgramRunResult(
        initial_text=text,
        final_text=current,
        operation_sequence=program,
        steps=tuple(steps),
        stop_reason=stop_reason,
    )
