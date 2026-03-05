"""Search APIs for vector spaces."""

from __future__ import annotations

from cognitive_map_hdc.core.hdc_primitives import bind
from cognitive_map_hdc.core.similarity import topk_cosine_chunked
from cognitive_map_hdc.types import RelationStore, SearchHit, VectorStore


def nearest_neighbors(query_vec, space: VectorStore, top_k: int = 10) -> list[SearchHit]:
    return topk_cosine_chunked(query=query_vec, space=space, top_k=top_k, channel=space.kind)


def relation_query(
    node_id: str,
    relation: str,
    space: VectorStore,
    relation_vectors: RelationStore,
    top_k: int = 10,
) -> list[SearchHit]:
    idx = space.index_of(node_id)
    if relation not in relation_vectors.vectors:
        raise ValueError(f"Unknown relation: {relation}")
    rel_vec = relation_vectors.vectors[relation]
    query = bind(space.vectors[idx], rel_vec)
    return topk_cosine_chunked(query=query, space=space, top_k=top_k, channel=f"{space.kind}:{relation}")

