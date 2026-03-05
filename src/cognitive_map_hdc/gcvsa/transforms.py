"""GC-VSA transforms and traversal primitives."""

from __future__ import annotations

import numpy as np

from cognitive_map_hdc.types import GCVSAVector


def _fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    fa = np.fft.fftn(a)
    fb = np.fft.fftn(b)
    return np.fft.ifftn(fa * fb).real.astype(np.float32)


def gc_bind(a: GCVSAVector, b: GCVSAVector) -> GCVSAVector:
    out = np.zeros_like(a.data, dtype=np.float32)
    for s_idx in range(a.data.shape[0]):
        for t_idx in range(a.data.shape[1]):
            out[s_idx, t_idx] = _fft_convolve(a.data[s_idx, t_idx], b.data[s_idx, t_idx])
    norm = np.linalg.norm(out.reshape(-1)) + 1e-8
    return GCVSAVector(data=out / norm)


def gc_unbind(a: GCVSAVector, b: GCVSAVector) -> GCVSAVector:
    out = np.zeros_like(a.data, dtype=np.float32)
    for s_idx in range(a.data.shape[0]):
        for t_idx in range(a.data.shape[1]):
            fa = np.fft.fftn(a.data[s_idx, t_idx])
            fb = np.fft.fftn(b.data[s_idx, t_idx])
            out[s_idx, t_idx] = np.fft.ifftn(fa * np.conj(fb)).real.astype(np.float32)
    norm = np.linalg.norm(out.reshape(-1)) + 1e-8
    return GCVSAVector(data=out / norm)


def gc_rotate(vec: GCVSAVector, theta: float) -> GCVSAVector:
    n_theta = vec.data.shape[1]
    shift = int(round(theta / (2 * np.pi) * n_theta))
    rotated = np.roll(vec.data, shift=shift, axis=1)
    return GCVSAVector(data=rotated.astype(np.float32))

