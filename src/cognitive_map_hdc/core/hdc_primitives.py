"""Low-level HDC primitives with numpy + optional torch backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None

BackendName = Literal["numpy", "torch"]


@dataclass
class BackendConfig:
    backend: BackendName = "numpy"
    device: str = "cpu"


CONFIG = BackendConfig()


def set_backend(backend: BackendName, device: str | None = None) -> None:
    if backend == "torch" and torch is None:
        raise ImportError("torch backend requested but torch is not installed.")
    CONFIG.backend = backend
    if device is not None:
        CONFIG.device = device
    elif backend == "torch":
        CONFIG.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    else:
        CONFIG.device = "cpu"


def _rng(seed: int | None = None) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_bipolar(dim: int, seed: int | None = None) -> np.ndarray:
    values = _rng(seed).integers(0, 2, size=dim, dtype=np.int8)
    return (values * 2 - 1).astype(np.int8)


def generate_bipolar_matrix(rows: int, cols: int, seed: int | None = None) -> np.ndarray:
    values = _rng(seed).integers(0, 2, size=(rows, cols), dtype=np.int8)
    return (values * 2 - 1).astype(np.int8)


def bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.multiply(a, b)


def unbind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # For bipolar vectors under elementwise multiply, inverse is self.
    return np.multiply(a, b)


def permute(a: np.ndarray, shifts: int = 1) -> np.ndarray:
    return np.roll(a, shift=shifts, axis=-1)


def bundle(vectors: list[np.ndarray], threshold: bool = True, seed: int | None = None) -> np.ndarray:
    if not vectors:
        raise ValueError("Cannot bundle an empty vector list.")
    stacked = np.stack(vectors, axis=0).astype(np.int32)
    total = stacked.sum(axis=0)
    if not threshold:
        return total.astype(np.float32)
    signed = np.sign(total).astype(np.int8)
    zero_mask = signed == 0
    if np.any(zero_mask):
        signed[zero_mask] = generate_bipolar(int(np.sum(zero_mask)), seed=seed)
    return signed


def normalize_l2(vectors: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = vectors.astype(np.float32, copy=False)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm <= eps else arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return arr / norms


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    av = normalize_l2(a, eps=eps)
    bv = normalize_l2(b, eps=eps)
    return float(np.dot(av, bv))

