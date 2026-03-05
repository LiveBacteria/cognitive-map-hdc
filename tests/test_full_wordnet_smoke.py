from __future__ import annotations

import pytest

from cognitive_map_hdc.wordnet_graph.loaders import load_wordnet_graph
from cognitive_map_hdc.wordnet_graph.relation_vocab import build_relation_store
from cognitive_map_hdc.wordvec.local_compile import LocalCompileConfig, compile_local_vectors
from cognitive_map_hdc.wordvec.seeds import build_seed_vectors


@pytest.mark.full_wordnet
def test_full_wordnet_smoke_cpu() -> None:
    graph = load_wordnet_graph(relations=("hypernym",), max_nodes=None)
    relation_store = build_relation_store(dim=128, seed=99)
    seeds = build_seed_vectors(graph=graph, dim=128, seed=99)
    local = compile_local_vectors(graph=graph, seeds=seeds, relation_vectors=relation_store, config=LocalCompileConfig())
    assert graph.node_count > 100_000
    assert local.vectors.shape[0] == graph.node_count

