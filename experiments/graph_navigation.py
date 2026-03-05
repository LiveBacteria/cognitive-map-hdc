"""Compare graph navigation in recursive WordVec and GC-VSA subgraph branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cognitive_map_hdc.gcvsa.encoding import GCVSAConfig
from cognitive_map_hdc.gcvsa.graph_embedding import GraphEmbedConfig, embed_subgraph_to_gc_space
from cognitive_map_hdc.gcvsa.traversal import follow_inverse_step, follow_relation_step
from cognitive_map_hdc.gcvsa.encoding import cosine_gcvsa
from cognitive_map_hdc.wordnet_graph.loaders import load_wordnet_graph
from cognitive_map_hdc.wordnet_graph.relation_vocab import EVAL_RELATIONS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=128)
    parser.add_argument("--layout", type=str, default="tree", choices=("tree", "force"))
    parser.add_argument("--out", type=Path, default=Path("docs") / "reports" / "graph_navigation.json")
    args = parser.parse_args()

    graph = load_wordnet_graph(relations=EVAL_RELATIONS, include_pos=("n",))
    node_ids = graph.node_ids[: min(args.nodes, graph.node_count)]
    cfg = GCVSAConfig()
    embedding = embed_subgraph_to_gc_space(
        graph=graph,
        node_ids=node_ids,
        cfg=cfg,
        embed_cfg=GraphEmbedConfig(layout=args.layout),
    )

    forward_scores = []
    inverse_scores = []
    for relation, transform in embedding.relation_transforms.items():
        # Evaluate on first available edge of this relation in the selected set.
        for src_idx, dst_idx in graph.edges_by_relation.get(relation, []):
            src_id = graph.node_ids[src_idx]
            dst_id = graph.node_ids[dst_idx]
            if src_id not in embedding.vectors or dst_id not in embedding.vectors:
                continue
            pred = follow_relation_step(embedding.vectors[src_id], transform)
            inv = follow_inverse_step(embedding.vectors[dst_id], transform)
            forward_scores.append(cosine_gcvsa(pred, embedding.vectors[dst_id]))
            inverse_scores.append(cosine_gcvsa(inv, embedding.vectors[src_id]))
            break

    report = {
        "layout": args.layout,
        "node_count": len(node_ids),
        "relations_evaluated": len(forward_scores),
        "forward_mean_cosine": float(sum(forward_scores) / max(1, len(forward_scores))),
        "inverse_mean_cosine": float(sum(inverse_scores) / max(1, len(inverse_scores))),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote report: {args.out}")


if __name__ == "__main__":
    main()

