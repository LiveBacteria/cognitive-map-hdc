"""GC-VSA traversal operations."""

from __future__ import annotations

from cognitive_map_hdc.gcvsa.transforms import gc_bind, gc_unbind
from cognitive_map_hdc.types import GCVSAVector


def follow_relation_step(node_vec: GCVSAVector, relation_transform: GCVSAVector) -> GCVSAVector:
    return gc_bind(node_vec, relation_transform)


def follow_inverse_step(node_vec: GCVSAVector, relation_transform: GCVSAVector) -> GCVSAVector:
    return gc_unbind(node_vec, relation_transform)


def follow_path(node_vec: GCVSAVector, relation_transforms: list[GCVSAVector]) -> GCVSAVector:
    current = node_vec
    for transform in relation_transforms:
        current = follow_relation_step(current, transform)
    return current

