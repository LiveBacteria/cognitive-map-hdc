"""Regenerate frozen parity fixtures.

This script intentionally writes fixed JSON fixtures used by CI parity tests.
Developer-only live comparisons with local LRC_PoC / WordVec can be added here
without changing CI behavior.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from cognitive_map_hdc.lrc.recursive_programs import ProgramConfig, run_operator_program
from cognitive_map_hdc.lrc.reduce import ReductionSpaces
from cognitive_map_hdc.wordnet_graph.loaders import load_wordnet_graph
from cognitive_map_hdc.wordnet_graph.relation_vocab import EVAL_RELATIONS, build_relation_store
from cognitive_map_hdc.wordvec.local_compile import LocalCompileConfig, compile_local_vectors
from cognitive_map_hdc.wordvec.seeds import build_seed_vectors


def _try_live_compare(lrc_repo: Path, wordvec_repo: Path) -> dict[str, object]:
    report: dict[str, object] = {"lrc": {"status": "skipped"}, "wordvec": {"status": "skipped"}}

    if lrc_repo.exists():
        try:
            sys.path.insert(0, str(lrc_repo / "src"))
            from lrc_poc.lexicon import build_wordnet_lexicon  # type: ignore
            from lrc_poc.pipeline import LRCPipeline  # type: ignore
            from lrc_poc.sentence_ops import run_sentence_definition_cycle  # type: ignore

            lexicon = build_wordnet_lexicon(limit_per_pos=2000, max_entries=5000)
            pipeline = LRCPipeline(lexicon=lexicon)
            result = run_sentence_definition_cycle(
                text="The cat jumped over the dog.",
                lexicon=lexicon,
                pipeline=pipeline,
                mode=0,
            )
            report["lrc"] = {"status": "ok", "reduced_sentence": result["reduced_sentence"]}
        except Exception as exc:  # pragma: no cover - optional developer path
            report["lrc"] = {"status": "error", "error": str(exc)}
        finally:
            if str(lrc_repo / "src") in sys.path:
                sys.path.remove(str(lrc_repo / "src"))

    if wordvec_repo.exists():
        try:
            sys.path.insert(0, str(wordvec_repo / "src"))
            from hdc_wordnet.mapper import ItemMemory, encode_synset  # type: ignore
            from nltk.corpus import wordnet as wn

            memory = ItemMemory(dim=4096)
            dog_hdv = encode_synset(wn.synsets("dog")[0], memory)
            report["wordvec"] = {
                "status": "ok",
                "dim": int(len(dog_hdv)),
                "memory_tokens": int(len(memory.memory)),
            }
        except Exception as exc:  # pragma: no cover - optional developer path
            report["wordvec"] = {"status": "error", "error": str(exc)}
        finally:
            if str(wordvec_repo / "src") in sys.path:
                sys.path.remove(str(wordvec_repo / "src"))

    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--live-compare", action="store_true", help="Optionally compare to local baseline repos.")
    parser.add_argument("--lrc-repo", type=Path, default=Path(r"C:\Users\LiveB\Documents\Projects\LRC_PoC"))
    parser.add_argument("--wordvec-repo", type=Path, default=Path(r"C:\Users\LiveB\Documents\Projects\HDC-WordNet"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    fixtures = root / "tests" / "fixtures" / "parity"
    fixtures.mkdir(parents=True, exist_ok=True)

    lrc_cases = [
        "The cat jumped over the dog.",
        "A positive emotional state with pleasure and contentment.",
        "A vehicle for transportation.",
    ]
    lrc_payload = []
    for text in lrc_cases:
        result = run_operator_program(text, ("E", "R"), ProgramConfig(reduce_mode="lexical"), spaces=ReductionSpaces())
        lrc_payload.append({"input": text, "final_text": result.final_text})
    (fixtures / "lrc_baseline_cases.json").write_text(json.dumps(lrc_payload, indent=2), encoding="utf-8")

    graph = load_wordnet_graph(relations=EVAL_RELATIONS, include_pos=("n",), max_nodes=2000)
    small_ids = graph.node_ids[:2000]
    # Build a consistent mini-space to freeze expected relation query behavior.
    relation_store = build_relation_store(dim=4096, seed=41)
    seed = build_seed_vectors(graph=graph, dim=4096, seed=41)
    local = compile_local_vectors(graph=graph, seeds=seed, relation_vectors=relation_store, config=LocalCompileConfig())
    local_norms = np.linalg.norm(local.vectors.astype(np.float32), axis=1)
    payload = {
        "node_count": len(small_ids),
        "probe_node": small_ids[100],
        "probe_relation": "hypernym",
        "vector_dim": 4096,
        "local_norm_p95": float(np.quantile(local_norms, 0.95)) if len(local_norms) else 0.0,
    }
    (fixtures / "wordvec_baseline_cases.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.live_compare:
        live = _try_live_compare(args.lrc_repo, args.wordvec_repo)
        (fixtures / "live_comparison_report.json").write_text(json.dumps(live, indent=2), encoding="utf-8")

    print(f"Wrote parity fixtures to {fixtures}")


if __name__ == "__main__":
    main()
