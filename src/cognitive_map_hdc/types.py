"""Shared public types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

HDVector = np.ndarray


@dataclass(frozen=True)
class QueryWeights:
    alpha: float = 0.45
    beta: float = 0.35
    gamma: float = 0.20

    def as_array(self) -> np.ndarray:
        values = np.array([self.alpha, self.beta, self.gamma], dtype=np.float32)
        total = float(values.sum())
        if total <= 0.0:
            raise ValueError("QueryWeights sum must be positive.")
        return values / total


@dataclass
class SearchHit:
    node_id: str
    score: float
    channel: str = "default"


@dataclass
class VectorStore:
    node_ids: list[str]
    vectors: np.ndarray
    kind: str
    normalized: bool
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2:
            raise ValueError("VectorStore.vectors must be a 2D array.")
        if len(self.node_ids) != self.vectors.shape[0]:
            raise ValueError("node_ids length must match vectors row count.")
        self._id_to_index = {node_id: idx for idx, node_id in enumerate(self.node_ids)}

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def index_of(self, node_id: str) -> int:
        return self._id_to_index[node_id]

    def vector_of(self, node_id: str) -> HDVector:
        return self.vectors[self.index_of(node_id)]


@dataclass(frozen=True)
class RelationStore:
    vectors: dict[str, HDVector]
    inverse_name: dict[str, str]
    inverse_vectors: dict[str, HDVector]
    directed: dict[str, bool]


@dataclass
class WordNetGraph:
    node_ids: list[str]
    node_pos: list[str]
    edges_by_relation: dict[str, list[tuple[int, int]]]
    out_adj: dict[str, list[list[int]]]
    in_adj: dict[str, list[list[int]]]
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.node_ids) != len(self.node_pos):
            raise ValueError("node_ids and node_pos lengths must match.")
        self.id_to_index = {node_id: idx for idx, node_id in enumerate(self.node_ids)}

    @property
    def node_count(self) -> int:
        return len(self.node_ids)


@dataclass(frozen=True)
class ExpansionToken:
    token: str
    lowered: str
    definition: str
    synonyms: tuple[str, ...]
    broader: tuple[str, ...]
    related: tuple[str, ...]
    synset_id: str | None = None


@dataclass(frozen=True)
class ExpansionResult:
    source_text: str
    tokens: tuple[ExpansionToken, ...]
    expanded_text: str


@dataclass(frozen=True)
class SemanticSpan:
    start: int
    end: int
    source_tokens: tuple[ExpansionToken, ...]
    source_text: str
    definitions: tuple[str, ...]
    synonyms: tuple[str, ...]
    broader: tuple[str, ...]
    related: tuple[str, ...]


@dataclass(frozen=True)
class ReducerConfig:
    score_threshold: float = 0.45
    margin_threshold: float = 0.08
    max_window_tokens: int = 3


@dataclass(frozen=True)
class ReductionDecision:
    action: Literal["emit", "abstain", "preserve", "emit_relation"]
    winner: str | None
    relation: str | None
    score: float
    margin: float
    reason: str


@dataclass(frozen=True)
class ReducePassResult:
    output_text: str
    decisions: tuple[ReductionDecision, ...]
    changed: bool


@dataclass(frozen=True)
class ProgramStep:
    step: int
    operation: str
    input_text: str
    output_text: str
    details: dict[str, object]


@dataclass(frozen=True)
class ProgramRunResult:
    initial_text: str
    final_text: str
    operation_sequence: tuple[str, ...]
    steps: tuple[ProgramStep, ...]
    stop_reason: str


@dataclass(frozen=True)
class GCVSAVector:
    data: np.ndarray

    def flatten(self) -> np.ndarray:
        return self.data.reshape(-1)


@dataclass(frozen=True)
class GCVSAEmbedding:
    node_ids: list[str]
    positions: dict[str, tuple[float, float]]
    vectors: dict[str, GCVSAVector]
    relation_transforms: dict[str, GCVSAVector]
    layout: str
