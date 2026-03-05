"""GC-VSA encoding and decoding helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from cognitive_map_hdc.types import GCVSAVector


@dataclass(frozen=True)
class GCVSAConfig:
    module_n: int = 3
    n_theta: int = 23
    n_scales: int = 5
    s_min: float = 1.0
    scale_ratio: float = 1.42
    seed: int = 17

    @property
    def scales(self) -> np.ndarray:
        return np.array([self.s_min * (self.scale_ratio**i) for i in range(self.n_scales)], dtype=np.float32)

    @property
    def orientations(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        base = np.linspace(0.0, 2 * np.pi, num=self.n_theta, endpoint=False, dtype=np.float32)
        offset = float(rng.uniform(0.0, 2 * np.pi / max(1, self.n_theta)))
        return (base + offset).astype(np.float32)


def _hex_projection(x: float, y: float, theta: float, scale: float) -> tuple[float, float, float]:
    r = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float32,
    )
    t = np.array(
        [[np.sqrt(3) / 2, -0.5], [-np.sqrt(3) / 2, -0.5], [0.0, 1.0]],
        dtype=np.float32,
    )
    xy = np.array([x, y], dtype=np.float32)
    uvw = (t @ (r @ xy)) / float(scale)
    return float(uvw[0]), float(uvw[1]), float(uvw[2])


def encode_position(x: float, y: float, cfg: GCVSAConfig) -> GCVSAVector:
    n = cfg.module_n
    tensor = np.zeros((cfg.n_scales, cfg.n_theta, n, n, n), dtype=np.float32)
    i = np.arange(n, dtype=np.float32).reshape(n, 1, 1)
    j = np.arange(n, dtype=np.float32).reshape(1, n, 1)
    k = np.arange(n, dtype=np.float32).reshape(1, 1, n)

    for s_idx, scale in enumerate(cfg.scales):
        for t_idx, theta in enumerate(cfg.orientations):
            u, v, w = _hex_projection(x, y, theta=theta, scale=float(scale))
            phase = (
                np.cos((2 * np.pi / n) * (i - u))
                + np.cos((2 * np.pi / n) * (j - v))
                + np.cos((2 * np.pi / n) * (k - w))
            )
            centered = phase - phase.mean()
            norm = np.linalg.norm(centered.reshape(-1)) + 1e-8
            tensor[s_idx, t_idx] = centered / norm
    return GCVSAVector(data=tensor)


def cosine_gcvsa(a: GCVSAVector, b: GCVSAVector) -> float:
    av = a.flatten().astype(np.float32)
    bv = b.flatten().astype(np.float32)
    return float(np.dot(av, bv) / ((np.linalg.norm(av) * np.linalg.norm(bv)) + 1e-8))


def build_codebook(
    xs: Iterable[float],
    ys: Iterable[float],
    cfg: GCVSAConfig,
) -> list[tuple[float, float, GCVSAVector]]:
    codebook = []
    for x in xs:
        for y in ys:
            codebook.append((float(x), float(y), encode_position(float(x), float(y), cfg)))
    return codebook


def decode_position(vec: GCVSAVector, codebook: list[tuple[float, float, GCVSAVector]]) -> tuple[float, float, float]:
    best_x = 0.0
    best_y = 0.0
    best_score = -1.0
    for x, y, ref in codebook:
        score = cosine_gcvsa(vec, ref)
        if score > best_score:
            best_score = score
            best_x, best_y = x, y
    return best_x, best_y, best_score

