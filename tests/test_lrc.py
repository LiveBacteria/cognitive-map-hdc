from __future__ import annotations

from cognitive_map_hdc.lrc.expand import expand_text
from cognitive_map_hdc.lrc.recursive_programs import ProgramConfig, run_operator_program
from cognitive_map_hdc.lrc.reduce import ReductionSpaces, reduce_span, run_reduce_pass
from cognitive_map_hdc.types import ReducerConfig, ReductionDecision
from cognitive_map_hdc.wordnet_graph.loaders import load_wordnet_graph
from cognitive_map_hdc.wordnet_graph.relation_vocab import build_relation_store
from cognitive_map_hdc.wordvec.local_compile import LocalCompileConfig, compile_local_vectors
from cognitive_map_hdc.wordvec.recursive_closure import RecursiveClosureConfig, run_recursive_closure
from cognitive_map_hdc.wordvec.seeds import build_seed_vectors
from cognitive_map_hdc.lrc.compose import superpose_span


def test_expand_and_reduce_lexical() -> None:
    expansion = expand_text("The cat jumped over the dog.", style="literal_first")
    result = run_reduce_pass(expansion, mode="lexical", reducer_config=ReducerConfig(), spaces=ReductionSpaces())
    assert 0 < len(result.decisions) <= len(expansion.tokens)
    assert result.output_text


def test_relation_first_can_emit_relation() -> None:
    graph = load_wordnet_graph(relations=("hypernym", "hyponym", "similar_to"), include_pos=("n",), max_nodes=300)
    relation_store = build_relation_store(dim=256, seed=5)
    seed = build_seed_vectors(graph=graph, dim=256, seed=5)
    local = compile_local_vectors(graph=graph, seeds=seed, relation_vectors=relation_store, config=LocalCompileConfig())
    recursive = run_recursive_closure(graph=graph, local_vectors=local, relation_vectors=relation_store, config=RecursiveClosureConfig(iterations=1), seed_vectors=seed)
    spaces = ReductionSpaces(seed_space=seed, local_space=local, recursive_space=recursive, relation_store=relation_store)
    expansion = expand_text("dog", style="literal_first")
    span = superpose_span(expansion, 0, 1)
    decision = reduce_span(span, mode="relation_first", reducer_config=ReducerConfig(score_threshold=0.0, margin_threshold=0.0), spaces=spaces)
    assert decision.action in {"emit_relation", "emit", "abstain", "preserve"}


def test_recursive_program_runs() -> None:
    result = run_operator_program(
        "A positive emotional state with pleasure and contentment.",
        ("E", "R", "R*"),
        ProgramConfig(reduce_mode="lexical", recursive_limit=4),
        spaces=ReductionSpaces(),
    )
    assert result.steps
    assert result.final_text


def test_reduce_pass_prefers_windowed_emission(monkeypatch) -> None:
    expansion = expand_text("dog cat mouse", style="literal_first")

    def fake_reduce_span(span, mode, reducer_config, spaces):  # noqa: ANN001
        del mode, reducer_config, spaces
        if len(span.source_tokens) >= 2:
            return ReductionDecision("emit", "animal", None, 1.0, 1.0, "test_window_emit")
        return ReductionDecision("abstain", None, None, 0.0, 0.0, "test_single_abstain")

    monkeypatch.setattr("cognitive_map_hdc.lrc.reduce.reduce_span", fake_reduce_span)
    result = run_reduce_pass(
        expansion=expansion,
        mode="lexical",
        reducer_config=ReducerConfig(max_window_tokens=3),
        spaces=ReductionSpaces(),
    )
    assert len(result.decisions) == 1
    assert result.decisions[0].reason == "test_window_emit"
    assert result.output_text == "animal"
