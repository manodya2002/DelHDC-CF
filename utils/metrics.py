"""Distance and error-rate metrics."""
from __future__ import annotations

import numpy as np


def hamming(a: np.ndarray, b: np.ndarray) -> float:
    """Fractional Hamming distance between two binary templates."""
    if a.shape != b.shape:
        raise ValueError(f"template shape mismatch: {a.shape} vs {b.shape}")
    return float(np.count_nonzero(a != b)) / a.size


def equal_error_rate(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """EER and its threshold for a DISTANCE score, accepting when d <= tau.

    Returns (eer, tau). The sweep runs over every observed distance, so the
    resolution of the EER is bounded by the number of genuine comparisons:
    with 100 genuine pairs the FRR moves in steps of 1%.
    """
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError("need both genuine and impostor scores")
    taus = np.concatenate([[0.0], np.unique(np.concatenate([genuine, impostor])), [1.0]])
    best_gap, best_tau, best_eer = 1.0, 0.0, 1.0
    for tau in taus:
        far = np.count_nonzero(impostor <= tau) / impostor.size   # false accepts
        frr = np.count_nonzero(genuine > tau) / genuine.size      # false rejects
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap, best_tau, best_eer = gap, float(tau), (far + frr) / 2.0
    return best_eer, best_tau
