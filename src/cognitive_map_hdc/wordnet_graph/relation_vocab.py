"""Relation vocabulary and inverse mapping."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path

import numpy as np

from cognitive_map_hdc.core.hdc_primitives import generate_bipolar
from cognitive_map_hdc.types import RelationStore

RelationGetter = Callable[[object], list[object]]

EVAL_RELATIONS: tuple[str, ...] = (
    "hypernym",
    "hyponym",
    "meronym",
    "holonym",
    "entailment",
    "similar_to",
)

INVERSE_RELATION: dict[str, str] = {
    "hypernym": "hyponym",
    "hyponym": "hypernym",
    "meronym": "holonym",
    "holonym": "meronym",
    "entailment": "entailed_by",
    "entailed_by": "entailment",
    "similar_to": "similar_to",
}

RELATION_DIRECTED: dict[str, bool] = {
    "hypernym": True,
    "hyponym": True,
    "meronym": True,
    "holonym": True,
    "entailment": True,
    "entailed_by": True,
    "similar_to": False,
}


def _meronyms(synset: object) -> list[object]:
    return list(synset.part_meronyms()) + list(synset.substance_meronyms()) + list(synset.member_meronyms())


def _holonyms(synset: object) -> list[object]:
    return list(synset.part_holonyms()) + list(synset.substance_holonyms()) + list(synset.member_holonyms())


def _entailed_by(synset: object) -> list[object]:
    # NLTK does not expose an inverse entailment method directly.
    return []


RELATION_GETTERS: dict[str, RelationGetter] = {
    "hypernym": lambda s: list(s.hypernyms()),
    "hyponym": lambda s: list(s.hyponyms()),
    "meronym": _meronyms,
    "holonym": _holonyms,
    "entailment": lambda s: list(s.entailments()),
    "entailed_by": _entailed_by,
    "similar_to": lambda s: list(s.similar_tos()),
}


def build_relation_store(dim: int, seed: int = 7) -> RelationStore:
    rng = np.random.default_rng(seed)
    vectors: dict[str, np.ndarray] = {}
    for relation in sorted(set(RELATION_DIRECTED.keys())):
        relation_seed = int(rng.integers(0, 2**31 - 1))
        vectors[relation] = generate_bipolar(dim, seed=relation_seed).astype(np.float32)
    inverse_vectors = {name: vectors[INVERSE_RELATION[name]] for name in vectors}
    return RelationStore(
        vectors=vectors,
        inverse_name=dict(INVERSE_RELATION),
        inverse_vectors=inverse_vectors,
        directed=dict(RELATION_DIRECTED),
    )


def validate_relation_store(store: RelationStore) -> None:
    for relation, inverse in store.inverse_name.items():
        if relation not in store.vectors:
            raise ValueError(f"Missing relation vector: {relation}")
        if inverse not in store.vectors:
            raise ValueError(f"Missing inverse relation vector: {inverse}")
        if relation not in store.inverse_vectors:
            raise ValueError(f"Missing cached inverse vector for {relation}")
        if relation not in store.directed:
            raise ValueError(f"Missing directionality flag for relation {relation}")


def save_relation_store(store: RelationStore, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    vectors = {name: vec.astype(np.float32) for name, vec in store.vectors.items()}
    inverse_vectors = {name: vec.astype(np.float32) for name, vec in store.inverse_vectors.items()}
    np.savez_compressed(
        out,
        vectors=vectors,
        inverse_vectors=inverse_vectors,
    )
    meta = {
        "inverse_name": store.inverse_name,
        "directed": store.directed,
        "vector_names": sorted(store.vectors.keys()),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load_relation_store(path: str | Path) -> RelationStore:
    in_path = Path(path)
    bundle = np.load(in_path, allow_pickle=True)
    vectors = bundle["vectors"].item()
    inverse_vectors = bundle["inverse_vectors"].item()
    meta = json.loads(in_path.with_suffix(".json").read_text(encoding="utf-8"))
    store = RelationStore(
        vectors={k: np.asarray(v, dtype=np.float32) for k, v in vectors.items()},
        inverse_name={str(k): str(v) for k, v in meta["inverse_name"].items()},
        inverse_vectors={k: np.asarray(v, dtype=np.float32) for k, v in inverse_vectors.items()},
        directed={str(k): bool(v) for k, v in meta["directed"].items()},
    )
    validate_relation_store(store)
    return store
