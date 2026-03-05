# Build Plan

This repository implements the `cognitive-map-hdc` research-grade guardrail plan:

1. Strict package layout:
   - `core`, `wordnet_graph`, `wordvec`, `lrc`, `gcvsa`, `metrics`.
2. Full-WordNet vector channels:
   - `seed` (`int8`), `local` (`float16` normalized), `recursive` (`float16` normalized).
3. Mandatory norm audit gates on load.
4. Deterministic LRC operator programs with reduction actions:
   - `emit`, `abstain`, `preserve`, `emit_relation`.
5. Scoped GC-VSA subgraph branch:
   - deterministic layouts + forward/inverse traversal tests + robustness sweeps.
6. Centralized metrics and acceptance gates:
   - identity retention, proximity delta + CI, hub collapse, separability, abstain, round-trip.
7. Reproducible parity in CI:
   - frozen fixtures under `tests/fixtures/parity`.

See `README.md` and CLI help for runnable entrypoints.

