from __future__ import annotations

import numpy as np

from cognitive_map_hdc.metrics.identity import evaluate_identity_gates
from cognitive_map_hdc.wordnet_graph.loaders import load_wordnet_graph, sample_nodes_stratified_by_pos
from cognitive_map_hdc.wordnet_graph.relation_vocab import build_relation_store, validate_relation_store
from cognitive_map_hdc.wordvec.local_compile import LocalCompileConfig, compile_local_vectors
from cognitive_map_hdc.wordvec.recursive_closure import RecursiveClosureConfig, run_recursive_closure
from cognitive_map_hdc.wordvec.search import nearest_neighbors
from cognitive_map_hdc.wordvec.seeds import build_seed_vectors


def test_relation_store_validate() -> None:
    store = build_relation_store(dim=256, seed=19)
    validate_relation_store(store)


def test_wordvec_channels_small_graph() -> None:
    graph = load_wordnet_graph(relations=("hypernym", "hyponym", "similar_to"), include_pos=("n",), max_nodes=500)
    relation_store = build_relation_store(dim=512, seed=101)
    seed = build_seed_vectors(graph=graph, dim=512, seed=101)
    local = compile_local_vectors(graph=graph, seeds=seed, relation_vectors=relation_store, config=LocalCompileConfig())
    recursive = run_recursive_closure(
        graph=graph,
        local_vectors=local,
        relation_vectors=relation_store,
        config=RecursiveClosureConfig(iterations=2),
        seed_vectors=seed,
    )
    assert local.vectors.shape == recursive.vectors.shape == (graph.node_count, 512)
    norms = np.linalg.norm(recursive.vectors.astype(np.float32), axis=1)
    assert float(np.quantile(np.abs(norms - 1.0), 0.95)) < 0.02

    probe = graph.node_ids[100]
    hits = nearest_neighbors(recursive.vector_of(probe), recursive, top_k=10)
    hit_ids = {item.node_id for item in hits}
    assert probe in hit_ids

    indices = sample_nodes_stratified_by_pos(graph, sample_size=min(200, graph.node_count))
    identity = evaluate_identity_gates(seed=seed, local=local, recursive=recursive, indices=indices)
    assert "checks" in identity

