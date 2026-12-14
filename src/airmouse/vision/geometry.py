"""Small, dependency-free (NumPy only) 3D geometry helpers. All functions are pure and NaN-safe."""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-9


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two points."""
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle in degrees at vertex ``b`` formed by points a-b-c (180 = perfectly straight).

    Returns NaN when a segment has zero length, so callers can detect degenerate input.
    """
    u = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    v = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < EPS or nv < EPS:
        return math.nan
    cos = float(np.dot(u, v) / (nu * nv))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def unit(v: np.ndarray) -> np.ndarray | None:
    """Unit vector, or None for a (near) zero vector."""
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return None if n < EPS else arr / n


def ramp(x: float, lo: float, hi: float) -> float:
    """Linear map of ``x`` from [lo, hi] to [0, 1], clamped. NaN stays NaN."""
    if math.isnan(x):
        return math.nan
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))
