"""Benchmark seed/local/recursive channels and gate metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cognitive_map_hdc.metrics.collapse import evaluate_hub_collapse, evaluate_neighbor_hub_sanity, evaluate_separability
from cognitive_map_hdc.metrics.identity import evaluate_identity_gates
from cognitive_map_hdc.metrics.proximity import proximity_correlation_with_ci, stratified_pair_sample
from cognitive_map_hdc.wordnet_graph.loaders import load_wordnet_graph, sample_nodes_stratified_by_pos
from cognitive_map_hdc.wordnet_graph.relation_vocab import EVAL_RELATIONS
from cognitive_map_hdc.wordvec.seeds import load_vector_store


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spaces-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=50000)
    parser.add_argument("--pair-count", type=int, default=2_000_000)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("docs") / "reports" / "seed_local_recursive_benchmark.json")
    args = parser.parse_args()

    seed = load_vector_store(args.spaces_dir / "seed.json")
    local = load_vector_store(args.spaces_dir / "local.json")
    recursive = load_vector_store(args.spaces_dir / "recursive.json")
    graph = load_wordnet_graph(relations=EVAL_RELATIONS)

    indices = sample_nodes_stratified_by_pos(graph, sample_size=min(args.sample_size, graph.node_count))
    pair_buckets = stratified_pair_sample(graph, relations=EVAL_RELATIONS, n_pairs=args.pair_count)

    report = {
        "identity": evaluate_identity_gates(seed=seed, local=local, recursive=recursive, indices=indices),
        "proximity": proximity_correlation_with_ci(local=local, recursive=recursive, pair_buckets=pair_buckets, n_bootstrap=args.bootstrap),
        "hub_collapse": evaluate_hub_collapse(space=recursive, query_indices=indices),
        "separability": evaluate_separability(local=local, recursive=recursive),
        "neighbor_hub_sanity": evaluate_neighbor_hub_sanity(
            graph=graph,
            recursive=recursive,
            query_indices=indices,
            relations=EVAL_RELATIONS,
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote report: {args.out}")


if __name__ == "__main__":
    main()

