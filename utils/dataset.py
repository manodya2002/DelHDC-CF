"""Loading FVC minutiae files and enumerating comparison pairs."""
from __future__ import annotations

import itertools
import os

import numpy as np


def parse_minutiae_file(path: str) -> np.ndarray:
    """Read an FVC minutiae file of 'x y theta [type]' lines.

    Raises on a missing, empty or malformed file rather than returning an
    empty set: a silently empty minutiae list produces an all-zero template,
    and two all-zero templates compare at Hamming distance 0, i.e. a false
    accept reported as a perfect match.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    rows = []
    with open(path, "r") as fh:
        for lineno, line in enumerate(fh, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 3:
                raise ValueError(f"{path}:{lineno}: expected 'x y theta', got {line!r}")
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    if not rows:
        raise ValueError(f"{path}: no minutiae found")
    return np.asarray(rows, dtype=np.float64)


class FVCDataset:
    """An FVC database directory of <finger>_<impression>.tif.txt files."""

    def __init__(self, root: str, fingers: int = 100, impressions: int = 8) -> None:
        if not os.path.isdir(root):
            raise NotADirectoryError(root)
        self.root = root
        self.fingers = list(range(1, fingers + 1))
        self.impressions = list(range(1, impressions + 1))

    def path(self, finger: int, impression: int) -> str:
        return os.path.join(self.root, f"{finger}_{impression}.tif.txt")

    def minutiae(self, finger: int, impression: int) -> np.ndarray:
        return parse_minutiae_file(self.path(finger, impression))

    def genuine_pairs(self, protocol: str = "all-pairs"):
        """Within-finger impression pairs.

        all-pairs: every pair, 100 x C(8,2) = 2,800 comparisons (FVC standard).
        first-two: impression 1 vs 2 only, 100 comparisons.
        """
        if protocol == "first-two":
            combos = [(1, 2)]
        elif protocol == "all-pairs":
            combos = list(itertools.combinations(self.impressions, 2))
        else:
            raise ValueError(f"unknown genuine protocol {protocol!r}")
        for f in self.fingers:
            for i, j in combos:
                yield (f, i), (f, j)

    def impostor_pairs(self, impression: int = 1):
        """Cross-finger pairs at one impression, C(100,2) = 4,950 comparisons."""
        for a, b in itertools.combinations(self.fingers, 2):
            yield (a, impression), (b, impression)
