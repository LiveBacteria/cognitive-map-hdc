"""CLI entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cognitive_map_hdc.lrc.recursive_programs import ProgramConfig, run_operator_program
from cognitive_map_hdc.lrc.reduce import ReductionSpaces
from cognitive_map_hdc.metrics.collapse import evaluate_hub_collapse, evaluate_neighbor_hub_sanity, evaluate_separability
from cognitive_map_hdc.metrics.identity import evaluate_identity_gates
from cognitive_map_hdc.metrics.proximity import proximity_correlation_with_ci, stratified_pair_sample
from cognitive_map_hdc.types import ReducerConfig
from cognitive_map_hdc.wordnet_graph.loaders import load_wordnet_graph
from cognitive_map_hdc.wordnet_graph.graph_views import induced_subgraph
from cognitive_map_hdc.wordnet_graph.relation_vocab import (
    EVAL_RELATIONS,
    build_relation_store,
    load_relation_store,
    save_relation_store,
)
from cognitive_map_hdc.wordvec.local_compile import LocalCompileConfig, compile_local_vectors
from cognitive_map_hdc.wordvec.recursive_closure import RecursiveClosureConfig, run_recursive_closure
from cognitive_map_hdc.wordvec.seeds import build_seed_vectors, load_vector_store, save_vector_store


def _parse_relations(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return EVAL_RELATIONS
    parts = [item.strip() for item in raw.replace(";", ",").split(",")]
    return tuple(item for item in parts if item)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="cognitive-map-hdc CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-spaces", help="Build seed/local/recursive spaces.")
    build.add_argument("--dim", type=int, default=10000)
    build.add_argument("--seed", type=int, default=1337)
    build.add_argument("--out", type=Path, default=Path("artifacts") / "spaces")
    build.add_argument("--relations", type=str, default=",".join(EVAL_RELATIONS))
    build.add_argument("--pos", type=str, default="", help="Comma-separated POS filter (optional).")

    run = sub.add_parser("run-lrc", help="Run LRC operator program.")
    run.add_argument("--text", type=str, required=True)
    run.add_argument("--program", type=str, default="E,R")
    run.add_argument("--definition-style", type=str, default="literal_first")
    run.add_argument("--mode", type=str, default="lexical")
    run.add_argument("--spaces-dir", type=Path, default=None)

    bench = sub.add_parser("benchmark-gates", help="Evaluate core gates from saved spaces.")
    bench.add_argument("--spaces-dir", type=Path, required=True)
    bench.add_argument("--relations", type=str, default=",".join(EVAL_RELATIONS))
    bench.add_argument("--sample-size", type=int, default=50000)
    bench.add_argument("--with-proximity", action="store_true")
    bench.add_argument("--pair-count", type=int, default=2_000_000)
    bench.add_argument("--bootstrap", type=int, default=1000)
    bench.add_argument("--out", type=Path, default=Path("docs") / "reports" / "gate_report.json")
    return parser


def _load_spaces(spaces_dir: Path):
    seed = load_vector_store(spaces_dir / "seed.json")
    local = load_vector_store(spaces_dir / "local.json")
    recursive = load_vector_store(spaces_dir / "recursive.json")
    relation_store = load_relation_store(spaces_dir / "relations.npz")
    return seed, local, recursive, relation_store


def cmd_build_spaces(args: argparse.Namespace) -> int:
    relations = _parse_relations(args.relations)
    include_pos = tuple(item.strip() for item in args.pos.split(",") if item.strip()) or None
    graph = load_wordnet_graph(relations=relations, include_pos=include_pos)
    relation_store = build_relation_store(dim=args.dim, seed=args.seed)
    seeds = build_seed_vectors(graph=graph, dim=args.dim, seed=args.seed)
    local = compile_local_vectors(graph=graph, seeds=seeds, relation_vectors=relation_store, config=LocalCompileConfig())
    recursive = run_recursive_closure(
        graph=graph,
        local_vectors=local,
        relation_vectors=relation_store,
        config=RecursiveClosureConfig(),
        seed_vectors=seeds,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    save_vector_store(seeds, args.out, dtype="int8", normalize=False)
    save_vector_store(local, args.out, dtype="float16", normalize=True)
    save_vector_store(recursive, args.out, dtype="float16", normalize=True)
    save_relation_store(relation_store, args.out / "relations.npz")
    (args.out / "graph_meta.json").write_text(json.dumps(graph.metadata, indent=2), encoding="utf-8")
    print(f"Wrote spaces to {args.out}")
    return 0


def cmd_run_lrc(args: argparse.Namespace) -> int:
    program = tuple(item.strip() for item in args.program.split(",") if item.strip())
    spaces = ReductionSpaces()
    if args.spaces_dir:
        seed, local, recursive, relation_store = _load_spaces(args.spaces_dir)
        spaces = ReductionSpaces(seed_space=seed, local_space=local, recursive_space=recursive, relation_store=relation_store)
    cfg = ProgramConfig(
        definition_style=args.definition_style,
        reduce_mode=args.mode,
        reduce_cfg=ReducerConfig(),
    )
    result = run_operator_program(text=args.text, program=program, config=cfg, spaces=spaces)
    print(json.dumps(
        {
            "initial_text": result.initial_text,
            "final_text": result.final_text,
            "stop_reason": result.stop_reason,
            "steps": [
                {"step": s.step, "operation": s.operation, "output_text": s.output_text, "details": s.details}
                for s in result.steps
            ],
        },
        indent=2,
    ))
    return 0


def cmd_benchmark_gates(args: argparse.Namespace) -> int:
    seed, local, recursive, _ = _load_spaces(args.spaces_dir)
    relations = _parse_relations(args.relations)
    sample_size = min(args.sample_size, len(seed.node_ids))
    rng = np.random.default_rng(19)
    indices = rng.choice(len(seed.node_ids), size=sample_size, replace=False).tolist()

    identity = evaluate_identity_gates(seed=seed, local=local, recursive=recursive, indices=indices)
    hub = evaluate_hub_collapse(space=recursive, query_indices=indices)
    separability = evaluate_separability(local=local, recursive=recursive)

    report = {
        "identity": identity,
        "hub_collapse": hub,
        "separability": separability,
    }
    if args.with_proximity:
        full_graph = load_wordnet_graph(relations=relations)
        missing = [node_id for node_id in seed.node_ids if node_id not in full_graph.id_to_index]
        if missing:
            raise ValueError(f"{len(missing)} node ids from spaces are missing in loaded graph.")
        old_indices = [full_graph.id_to_index[node_id] for node_id in seed.node_ids]
        aligned_graph = induced_subgraph(full_graph, old_indices)
        pair_buckets = stratified_pair_sample(aligned_graph, relations=relations, n_pairs=args.pair_count)
        report["proximity"] = proximity_correlation_with_ci(
            local=local,
            recursive=recursive,
            pair_buckets=pair_buckets,
            n_bootstrap=args.bootstrap,
        )
        report["neighbor_hub_sanity"] = evaluate_neighbor_hub_sanity(
            graph=aligned_graph,
            recursive=recursive,
            query_indices=indices,
            relations=relations,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote gate report: {args.out}")
    return 0


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "build-spaces":
        raise SystemExit(cmd_build_spaces(args))
    if args.command == "run-lrc":
        raise SystemExit(cmd_run_lrc(args))
    if args.command == "benchmark-gates":
        raise SystemExit(cmd_benchmark_gates(args))
    raise SystemExit(2)


if __name__ == "__main__":
    main()
