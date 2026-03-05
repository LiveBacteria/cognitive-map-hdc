from __future__ import annotations

import json
from pathlib import Path

from cognitive_map_hdc.lrc.recursive_programs import ProgramConfig, run_operator_program
from cognitive_map_hdc.lrc.reduce import ReductionSpaces
from cognitive_map_hdc.wordnet_graph.loaders import load_wordnet_graph
from cognitive_map_hdc.wordnet_graph.relation_vocab import EVAL_RELATIONS, build_relation_store
from cognitive_map_hdc.wordvec.local_compile import LocalCompileConfig, compile_local_vectors
from cognitive_map_hdc.wordvec.seeds import build_seed_vectors


def test_lrc_parity_fixture() -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "parity" / "lrc_baseline_cases.json"
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    for item in payload:
        result = run_operator_program(
            item["input"],
            ("E", "R"),
            ProgramConfig(reduce_mode="lexical"),
            spaces=ReductionSpaces(),
        )
        assert result.final_text == item["final_text"]


def test_wordvec_parity_fixture() -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "parity" / "wordvec_baseline_cases.json"
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))

    graph = load_wordnet_graph(relations=EVAL_RELATIONS, include_pos=("n",), max_nodes=payload["node_count"])
    relation_store = build_relation_store(dim=payload["vector_dim"], seed=41)
    seed = build_seed_vectors(graph=graph, dim=payload["vector_dim"], seed=41)
    local = compile_local_vectors(graph=graph, seeds=seed, relation_vectors=relation_store, config=LocalCompileConfig())

    assert graph.node_count == payload["node_count"]
    assert payload["probe_node"] in graph.node_ids
    assert payload["probe_relation"] in relation_store.vectors
    assert local.vectors.shape[1] == payload["vector_dim"]

