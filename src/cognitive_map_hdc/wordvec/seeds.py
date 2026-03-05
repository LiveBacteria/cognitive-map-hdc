"""Seed-space generation and vector store persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cognitive_map_hdc.core.hdc_primitives import generate_bipolar_matrix, normalize_l2
from cognitive_map_hdc.types import VectorStore, WordNetGraph


def build_seed_vectors(graph: WordNetGraph, dim: int, seed: int, backend: str = "numpy") -> VectorStore:
    del backend  # backend routing is kept at primitive level for future extension.
    matrix = generate_bipolar_matrix(graph.node_count, dim, seed=seed)
    return VectorStore(
        node_ids=list(graph.node_ids),
        vectors=matrix.astype(np.int8),
        kind="seed",
        normalized=False,
        metadata={"seed": seed, "dim": dim, "dtype": "int8"},
    )


def norm_audit(vectors: np.ndarray) -> dict[str, float]:
    norms = np.linalg.norm(vectors.astype(np.float32), axis=1)
    delta = np.abs(norms - 1.0)
    return {
        "max_abs_norm_error": float(np.max(delta)),
        "p95_abs_norm_error": float(np.quantile(delta, 0.95)),
        "p99_abs_norm_error": float(np.quantile(delta, 0.99)),
    }


def _save_memmap(path: Path, data: np.ndarray, dtype: np.dtype) -> None:
    mm = np.memmap(path, mode="w+", dtype=dtype, shape=data.shape)
    mm[:] = data[:]
    mm.flush()


def save_vector_store(
    store: VectorStore,
    out_dir: str | Path,
    *,
    dtype: str,
    normalize: bool,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    vectors = store.vectors.astype(np.float32)
    if normalize:
        vectors = normalize_l2(vectors)
    if dtype == "float16":
        vectors = vectors.astype(np.float16)
    elif dtype == "int8":
        vectors = vectors.astype(np.int8)
    else:
        raise ValueError("dtype must be float16 or int8")

    data_path = out_path / f"{store.kind}.memmap"
    _save_memmap(data_path, vectors, vectors.dtype)

    meta = {
        "kind": store.kind,
        "shape": list(vectors.shape),
        "dtype": str(vectors.dtype),
        "normalized": normalize,
        "node_ids": list(store.node_ids),
        "metadata": dict(store.metadata),
    }
    meta_path = out_path / f"{store.kind}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def load_vector_store(meta_path: str | Path) -> VectorStore:
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    data_path = Path(meta_path).with_name(f"{meta['kind']}.memmap")
    shape = tuple(meta["shape"])
    dtype = np.dtype(meta["dtype"])
    mm = np.memmap(data_path, mode="r", dtype=dtype, shape=shape)
    vectors = np.asarray(mm)
    normalized = bool(meta["normalized"])
    if normalized:
        audit = norm_audit(vectors=vectors)
        if audit["p99_abs_norm_error"] > 0.015 or audit["max_abs_norm_error"] > 0.03:
            raise ValueError(f"Norm audit failed: {audit}")
    return VectorStore(
        node_ids=list(meta["node_ids"]),
        vectors=vectors,
        kind=str(meta["kind"]),
        normalized=normalized,
        metadata={"audit": norm_audit(vectors.astype(np.float32)) if normalized else {}, **meta.get("metadata", {})},
    )

