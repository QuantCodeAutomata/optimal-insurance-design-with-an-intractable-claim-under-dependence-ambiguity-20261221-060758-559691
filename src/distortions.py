"""Pricing distortions w(s) with w(0)=0, w(1)=1 and their derivatives (paper Examples 3.1, 4.1-4.3, 5.1, D.1-D.4).

Each factory returns a tuple (w, dw, d2w) of vectorised functions of the tail probability s.
Premium of the contract is Pi_w(I) = (1+theta) int w(P(I(X) >= z)) dz and W(p) = 1 - w(1-p).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import norm

Fn = Callable[[np.ndarray], np.ndarray]


def identity() -> tuple[Fn, Fn, Fn]:
    """Expected-value pricing w(s) = s."""
    return (lambda s: np.asarray(s, float), lambda s: np.ones_like(np.asarray(s, float)),
            lambda s: np.zeros_like(np.asarray(s, float)))


def wang(a: float, b: float) -> tuple[Fn, Fn, Fn]:
    """Two-parameter Wang transform w(s) = Phi(a + b Phi^{-1}(s)); b<1 gives infinite slope at 0 (kappa = 1 - b^2)."""
    def w(s):
        s = np.asarray(s, float)
        out = np.zeros_like(s)
        m = (s > 0) & (s < 1)
        out[m] = norm.cdf(a + b * norm.ppf(s[m]))
        out[s >= 1] = 1.0
        return out

    def dw(s):
        s = np.asarray(s, float)
        z = norm.ppf(np.clip(s, 1e-300, 1 - 1e-16))
        return b * np.exp(norm.logpdf(a + b * z) - norm.logpdf(z))

    def d2w(s):
        s = np.asarray(s, float)
        z = norm.ppf(np.clip(s, 1e-300, 1 - 1e-16))
        return dw(s) * (z - b * (a + b * z)) / norm.pdf(z)

    return w, dw, d2w


def prelec(alpha: float, beta: float) -> tuple[Fn, Fn, Fn]:
    """Prelec distortion w(s) = exp[-beta (-log s)^alpha] (Example D.3)."""
    def w(s):
        s = np.asarray(s, float)
        out = np.zeros_like(s)
        m = s > 0
        out[m] = np.exp(-beta * (-np.log(s[m])) ** alpha)
        return out

    def dw(s):
        s = np.asarray(s, float)
        r = -np.log(s)
        return beta * alpha * r ** (alpha - 1.0) / s * np.exp(-beta * r ** alpha)

    def d2w(s):
        s = np.asarray(s, float)
        r = -np.log(s)
        return dw(s) / s * ((1.0 - alpha) / r + beta * alpha * r ** (alpha - 1.0) - 1.0)

    return w, dw, d2w


def power(beta: float) -> tuple[Fn, Fn, Fn]:
    """Power distortion w(s) = s^beta (Example 4.3, beta = 3/4)."""
    return (lambda s: np.asarray(s, float) ** beta,
            lambda s: beta * np.asarray(s, float) ** (beta - 1.0),
            lambda s: beta * (beta - 1.0) * np.asarray(s, float) ** (beta - 2.0))


def exp_concave(k: float) -> tuple[Fn, Fn, Fn]:
    """Exponential concave distortion w(s) = (1 - e^{-k s}) / (1 - e^{-k}) (Examples 5.1, D.1; k = 2, 2.5)."""
    den = 1.0 - np.exp(-k)
    return (lambda s: (1.0 - np.exp(-k * np.asarray(s, float))) / den,
            lambda s: k * np.exp(-k * np.asarray(s, float)) / den,
            lambda s: -k * k * np.exp(-k * np.asarray(s, float)) / den)


def quad_concave(delta: float) -> tuple[Fn, Fn, Fn]:
    """Quadratic concave distortion w(s) = s + delta s (1 - s), 0 < delta < 1 (Appendix D.4)."""
    return (lambda s: np.asarray(s, float) + delta * np.asarray(s, float) * (1.0 - np.asarray(s, float)),
            lambda s: 1.0 + delta * (1.0 - 2.0 * np.asarray(s, float)),
            lambda s: np.full_like(np.asarray(s, float), -2.0 * delta))
