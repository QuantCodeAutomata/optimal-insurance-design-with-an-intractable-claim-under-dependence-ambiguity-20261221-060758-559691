"""Cumulative Gauss-Legendre quadrature on an ascending grid."""
from __future__ import annotations

from typing import Callable

import numpy as np

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)


def cum_quad(f: Callable[[np.ndarray], np.ndarray], s_asc: np.ndarray, order_split: int = 1) -> np.ndarray:
    """F(s_k) = int_0^{s_k} f(v) dv for an ascending grid s_asc (duplicates allowed), F(0) = 0.

    Each grid cell is integrated with a 12-point Gauss-Legendre rule (optionally after ``order_split``
    equal subdivisions); the first cell starts at 0.
    """
    s_asc = np.asarray(s_asc, float)
    edges = np.concatenate([[0.0], s_asc])
    lo, hi = edges[:-1], edges[1:]
    total = np.zeros(len(lo))
    for k in range(order_split):
        a = lo + (hi - lo) * k / order_split
        b = lo + (hi - lo) * (k + 1) / order_split
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        pts = mid[:, None] + half[:, None] * _NODES[None, :]
        total += half * (f(pts.ravel()).reshape(pts.shape) @ _WEIGHTS)
    return np.cumsum(total)
