"""Run LRC operator sequence experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cognitive_map_hdc.lrc.recursive_programs import ProgramConfig, run_operator_program
from cognitive_map_hdc.lrc.reduce import ReductionSpaces
from cognitive_map_hdc.metrics.lrc_roundtrip import evaluate_roundtrip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--program", type=str, default="E,R")
    parser.add_argument("--mode", type=str, default="lexical")
    parser.add_argument("--out", type=Path, default=Path("docs") / "reports" / "lrc_operator_sequences.json")
    args = parser.parse_args()

    program = tuple(item.strip() for item in args.program.split(",") if item.strip())
    cases = [
        "The cat jumped over the dog.",
        "A positive emotional state with pleasure and contentment.",
        "A tool used for cutting material.",
        "A vehicle for transportation on roads.",
    ]
    cfg = ProgramConfig(reduce_mode=args.mode)
    runs = []
    pairs = []
    for case in cases:
        result = run_operator_program(case, program=program, config=cfg, spaces=ReductionSpaces())
        runs.append(
            {
                "input": case,
                "final": result.final_text,
                "stop_reason": result.stop_reason,
                "steps": [{"op": step.operation, "output": step.output_text, "details": step.details} for step in result.steps],
            }
        )
        pairs.append((case, result.final_text))

    report = {"program": list(program), "mode": args.mode, "roundtrip": evaluate_roundtrip(pairs), "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote report: {args.out}")


if __name__ == "__main__":
    main()

