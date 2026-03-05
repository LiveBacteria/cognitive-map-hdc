"""Graph projections and helper views."""

from __future__ import annotations

import networkx as nx
import numpy as np

from cognitive_map_hdc.types import WordNetGraph


def to_undirected_projection(
    graph: WordNetGraph,
    relations: tuple[str, ...],
) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(graph.node_count))
    for relation in relations:
        for src, dst in graph.edges_by_relation.get(relation, []):
            if src == dst:
                continue
            g.add_edge(src, dst, relation=relation)
    return g


def hub_nodes(
    graph: WordNetGraph,
    relations: tuple[str, ...],
    quantile: float = 0.995,
) -> set[int]:
    g = to_undirected_projection(graph=graph, relations=relations)
    degrees = np.array([deg for _, deg in g.degree()], dtype=np.float32)
    if len(degrees) == 0:
        return set()
    threshold = float(np.quantile(degrees, quantile))
    return {node for node, degree in g.degree() if float(degree) >= threshold}


def induced_subgraph(graph: WordNetGraph, node_indices: list[int]) -> WordNetGraph:
    old_to_new = {old: new for new, old in enumerate(node_indices)}
    node_ids = [graph.node_ids[idx] for idx in node_indices]
    node_pos = [graph.node_pos[idx] for idx in node_indices]

    edges_by_relation: dict[str, list[tuple[int, int]]] = {}
    out_adj: dict[str, list[list[int]]] = {}
    in_adj: dict[str, list[list[int]]] = {}

    selected = set(node_indices)
    for relation, edges in graph.edges_by_relation.items():
        filtered: list[tuple[int, int]] = []
        for src, dst in edges:
            if src in selected and dst in selected:
                filtered.append((old_to_new[src], old_to_new[dst]))
        edges_by_relation[relation] = filtered
        out_adj[relation] = [[] for _ in node_indices]
        in_adj[relation] = [[] for _ in node_indices]
        for src, dst in filtered:
            out_adj[relation][src].append(dst)
            in_adj[relation][dst].append(src)

    return WordNetGraph(
        node_ids=node_ids,
        node_pos=node_pos,
        edges_by_relation=edges_by_relation,
        out_adj=out_adj,
        in_adj=in_adj,
        metadata={"source_nodes": node_indices},
    )

