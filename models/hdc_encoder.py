"""Hyperdimensional encoder for DelHDC-CF.

Projects a canonical geometric tuple into a D-dimensional binary
hypervector through a user-keyed continuous item memory, interpolated
soft quantization, multiplicative binding and majority bundling.
"""
from __future__ import annotations

import math

import numpy as np

# Operational limits per feature: d1, d2 (pixels), alpha1, alpha2, theta_int (radians).
LIMITS: list[tuple[float, float]] = [
    (8.5, 115.0),
    (19.3, 215.0),
    (0.0, 2.0 * math.pi),
    (0.0, 2.0 * math.pi),
    (0.0, math.pi),
]
N_FEATURES = len(LIMITS)


def generate_item_memory(user_key: int, dim: int = 10000, bins: int = 11) -> np.ndarray:
    """Five continuous item memories of `bins` bipolar basis hypervectors each.

    Seeded by the user key, so every identity is assigned an independent,
    near-orthogonal vector space. This is what makes the template cancelable:
    reissuing the key reissues the whole space.

    Returns an array of shape (5, bins, dim) with entries in {-1.0, +1.0}.
    """
    rng = np.random.default_rng(seed=user_key)
    return rng.choice([-1.0, 1.0], size=(N_FEATURES, bins, dim)).astype(np.float32)


def soft_quantize(value: float, feature: int, mems: np.ndarray, bins: int) -> np.ndarray:
    """Interpolate between the two adjacent bins of a continuous feature.

    Hard binning would discard the sub-bin precision that separates two
    impressions of the same finger, so the value is spread across its two
    neighbouring basis hypervectors by fractional weight.
    """
    vmin, vmax = LIMITS[feature]
    value = min(max(value, vmin), vmax)                   # clip to operational range
    exact = (value - vmin) / (vmax - vmin) * (bins - 1)
    lo, hi = math.floor(exact), math.ceil(exact)
    if lo == hi:
        return mems[feature][lo]
    w = exact - lo
    return (1.0 - w) * mems[feature][lo] + w * mems[feature][hi]


class HDCEncoder:
    """Bundles canonical geometric tuples into one binary template."""

    def __init__(self, dim: int = 10000, bins: int = 11) -> None:
        self.dim = dim
        self.bins = bins

    def bind(self, tup: list[float], mems: np.ndarray) -> np.ndarray:
        """Bind the five soft-quantized features by element-wise product."""
        bound = soft_quantize(tup[0], 0, mems, self.bins)
        for k in range(1, N_FEATURES):
            bound = bound * soft_quantize(tup[k], k, mems, self.bins)
        return np.where(bound >= 0.0, 1.0, -1.0)

    def encode(self, tuples: list[list[float]], mems: np.ndarray) -> np.ndarray:
        """Bundle every tuple by majority vote into a uint8 binary template."""
        if not tuples:
            raise ValueError("no geometric tuples to encode")
        accum = np.zeros(self.dim, dtype=np.float32)
        for tup in tuples:
            accum += self.bind(tup, mems)
        return (accum >= 0.0).astype(np.uint8)
