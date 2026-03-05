"""Attractor-style analysis over recursive reduction."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from nltk.corpus import wordnet as wn

from cognitive_map_hdc.lrc.recursive_programs import ProgramConfig, run_operator_program
from cognitive_map_hdc.lrc.reduce import ReductionSpaces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-count", type=int, default=200)
    parser.add_argument("--recursive-limit", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("docs") / "reports" / "attractor_analysis.json")
    args = parser.parse_args()

    words = []
    for synset in wn.all_synsets(pos=wn.NOUN):
        lemma = synset.lemma_names()[0].replace("_", " ")
        if " " in lemma:
            continue
        words.append(lemma)
        if len(words) >= args.seed_count:
            break

    cfg = ProgramConfig(reduce_mode="lexical", recursive_limit=args.recursive_limit)
    basin = Counter()
    stop = Counter()
    for word in words:
        result = run_operator_program(word, ("R*",), cfg, spaces=ReductionSpaces())
        basin[result.final_text.lower()] += 1
        stop[result.stop_reason] += 1

    report = {
        "seed_count": len(words),
        "basin_summary": basin.most_common(50),
        "stop_reasons": dict(stop),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote report: {args.out}")


if __name__ == "__main__":
    main()

