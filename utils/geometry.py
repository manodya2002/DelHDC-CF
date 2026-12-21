"""Delaunay triangulation of the minutiae set and canonical tuple extraction."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import Delaunay

EDGE_MIN, EDGE_MAX = 5.0, 350.0   # robust-neighbourhood window, in pixels
QHULL_OPTS = "QJ"                 # joggle degenerate inputs; use everywhere


def normalize_angle_2pi(angle: float) -> float:
    """Wrap an angle into [0, 2*pi)."""
    return angle % (2.0 * math.pi)


def extract_tuples(points: np.ndarray) -> tuple[list[list[float]], dict[str, int]]:
    """Triangulate the minutiae and return one canonical 5-tuple per perspective.

    Each triangle is read from all three of its vertices in turn. From the
    origin vertex, the tuple is the two edge lengths, the two radial
    orientations relative to the origin minutia's own angle, and the internal
    angle between the edges. Edges outside [5, 350] px are dropped as scanner
    artefacts or deformation-prone long connections, and the shorter edge is
    always listed first so that capture order cannot change the tuple.
    """
    if len(points) < 4:
        raise ValueError(f"need >= 4 minutiae to triangulate, got {len(points)}")

    tri = Delaunay(points[:, 0:2], qhull_options=QHULL_OPTS)
    stats = {"raw_triangles": len(tri.simplices), "valid_perspectives": 0}
    tuples: list[list[float]] = []

    for simplex in tri.simplices:
        a, b, c = simplex
        for centre_i, p1_i, p2_i in ((a, b, c), (b, c, a), (c, a, b)):
            centre, p1, p2 = points[centre_i], points[p1_i], points[p2_i]
            v1, v2 = p1[:2] - centre[:2], p2[:2] - centre[:2]
            d1, d2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if not (EDGE_MIN <= d1 <= EDGE_MAX and EDGE_MIN <= d2 <= EDGE_MAX):
                continue
            denom = d1 * d2
            if denom == 0.0:
                continue
            a1 = normalize_angle_2pi(math.atan2(v1[1], v1[0]) - centre[2])
            a2 = normalize_angle_2pi(math.atan2(v2[1], v2[0]) - centre[2])
            theta = math.acos(float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)))
            # canonical ordering: shorter edge first
            tuples.append([d1, d2, a1, a2, theta] if d1 <= d2
                          else [d2, d1, a2, a1, theta])

    stats["valid_perspectives"] = len(tuples)
    if not tuples:
        raise ValueError("no triangle survived the edge-length filter")
    return tuples, stats
