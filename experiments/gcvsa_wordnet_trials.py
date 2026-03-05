"""GC-VSA robustness trials on deterministic subgraph embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cognitive_map_hdc.gcvsa.encoding import GCVSAConfig, cosine_gcvsa
from cognitive_map_hdc.gcvsa.graph_embedding import GraphEmbedConfig, embed_subgraph_to_gc_space
from cognitive_map_hdc.gcvsa.traversal import follow_relation_step
from cognitive_map_hdc.types import GCVSAVector
from cognitive_map_hdc.wordnet_graph.loaders import load_wordnet_graph
from cognitive_map_hdc.wordnet_graph.relation_vocab import EVAL_RELATIONS


def _add_noise(vec: GCVSAVector, sigma: float, seed: int) -> GCVSAVector:
    rng = np.random.default_rng(seed)
    noisy = vec.data + rng.normal(0.0, sigma, size=vec.data.shape).astype(np.float32)
    norm = np.linalg.norm(noisy.reshape(-1)) + 1e-8
    return GCVSAVector(noisy / norm)


def _drop_modules(vec: GCVSAVector, drop_ratio: float, seed: int) -> GCVSAVector:
    rng = np.random.default_rng(seed)
    mask = np.ones(vec.data.shape[:2], dtype=np.float32)
    total = mask.size
    drop = int(total * drop_ratio)
    if drop > 0:
        idx = rng.choice(total, size=drop, replace=False)
        flat = mask.reshape(-1)
        flat[idx] = 0.0
        mask = flat.reshape(mask.shape)
    dropped = vec.data * mask[:, :, None, None, None]
    norm = np.linalg.norm(dropped.reshape(-1)) + 1e-8
    return GCVSAVector(dropped / norm)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=96)
    parser.add_argument("--layout", type=str, default="force", choices=("tree", "force"))
    parser.add_argument("--out", type=Path, default=Path("docs") / "reports" / "gcvsa_wordnet_trials.json")
    args = parser.parse_args()

    graph = load_wordnet_graph(relations=EVAL_RELATIONS, include_pos=("n",))
    node_ids = graph.node_ids[: min(args.nodes, graph.node_count)]
    emb = embed_subgraph_to_gc_space(
        graph=graph,
        node_ids=node_ids,
        cfg=GCVSAConfig(),
        embed_cfg=GraphEmbedConfig(layout=args.layout),
    )

    noise_levels = [0.01, 0.03, 0.05]
    dropout_levels = [0.1, 0.2, 0.3]
    noise_results = []
    dropout_results = []

    sample_node = node_ids[0]
    ref = emb.vectors[sample_node]
    for sigma in noise_levels:
        noisy = _add_noise(ref, sigma=sigma, seed=101)
        noise_results.append({"sigma": sigma, "cosine": cosine_gcvsa(noisy, ref)})
    for drop in dropout_levels:
        dropped = _drop_modules(ref, drop_ratio=drop, seed=202)
        dropout_results.append({"drop_ratio": drop, "cosine": cosine_gcvsa(dropped, ref)})

    relation_scores = []
    for relation, transform in emb.relation_transforms.items():
        candidate = follow_relation_step(ref, transform)
        relation_scores.append({"relation": relation, "score_vs_self": cosine_gcvsa(candidate, ref)})

    report = {
        "layout": args.layout,
        "node_count": len(node_ids),
        "noise_curve": noise_results,
        "dropout_curve": dropout_results,
        "relation_probe": relation_scores,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote report: {args.out}")


if __name__ == "__main__":
    main()

