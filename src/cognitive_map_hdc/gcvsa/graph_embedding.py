"""Graph-to-GC-VSA subgraph embedding."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from cognitive_map_hdc.gcvsa.encoding import GCVSAConfig, encode_position
from cognitive_map_hdc.gcvsa.transforms import gc_unbind
from cognitive_map_hdc.types import GCVSAEmbedding, GCVSAVector, WordNetGraph


@dataclass(frozen=True)
class GraphEmbedConfig:
    layout: str = "tree"
    seed: int = 23


def _build_nx_subgraph(graph: WordNetGraph, node_ids: list[str]) -> nx.Graph:
    g = nx.Graph()
    indices = [graph.id_to_index[node_id] for node_id in node_ids]
    index_set = set(indices)
    g.add_nodes_from(node_ids)
    for relation, edges in graph.edges_by_relation.items():
        for src, dst in edges:
            if src in index_set and dst in index_set:
                g.add_edge(graph.node_ids[src], graph.node_ids[dst], relation=relation)
    return g


def _tree_layout(g: nx.Graph, root: str) -> dict[str, tuple[float, float]]:
    layout: dict[str, tuple[float, float]] = {}
    queue = [(root, 0, 0.0)]
    visited = set()
    while queue:
        node, depth, x = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        layout[node] = (x, -float(depth))
        children = [child for child in g.neighbors(node) if child not in visited]
        width = max(1, len(children))
        for idx, child in enumerate(children):
            offset = x + (idx - (width - 1) / 2.0)
            queue.append((child, depth + 1, offset))
    for node in g.nodes():
        layout.setdefault(node, (0.0, 0.0))
    return layout


def embed_subgraph_to_gc_space(
    graph: WordNetGraph,
    node_ids: list[str],
    cfg: GCVSAConfig,
    embed_cfg: GraphEmbedConfig,
) -> GCVSAEmbedding:
    g = _build_nx_subgraph(graph, node_ids)
    if not g.nodes:
        raise ValueError("No nodes available for embedding.")

    if embed_cfg.layout == "tree":
        root = sorted(g.nodes())[0]
        raw_pos = _tree_layout(g, root=root)
    elif embed_cfg.layout == "force":
        raw = nx.spring_layout(g, seed=embed_cfg.seed, dim=2)
        raw_pos = {node: (float(xy[0]), float(xy[1])) for node, xy in raw.items()}
    else:
        raise ValueError(f"Unsupported layout: {embed_cfg.layout}")

    vectors: dict[str, GCVSAVector] = {}
    for node, (x, y) in raw_pos.items():
        vectors[node] = encode_position(x=x, y=y, cfg=cfg)

    relation_accum: dict[str, list[GCVSAVector]] = {}
    for left, right, data in g.edges(data=True):
        relation = str(data.get("relation", "similar_to"))
        transform = gc_unbind(vectors[right], vectors[left])
        relation_accum.setdefault(relation, []).append(transform)

    relation_transforms: dict[str, GCVSAVector] = {}
    for relation, transforms in relation_accum.items():
        stacked = np.stack([item.data for item in transforms], axis=0)
        mean = stacked.mean(axis=0).astype(np.float32)
        norm = np.linalg.norm(mean.reshape(-1)) + 1e-8
        relation_transforms[relation] = GCVSAVector(mean / norm)

    return GCVSAEmbedding(
        node_ids=list(node_ids),
        positions={node: (float(x), float(y)) for node, (x, y) in raw_pos.items()},
        vectors=vectors,
        relation_transforms=relation_transforms,
        layout=embed_cfg.layout,
    )

