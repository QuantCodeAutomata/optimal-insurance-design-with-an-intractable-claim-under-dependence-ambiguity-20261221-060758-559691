"""Consistency diagnostics of the discretisation (paper Appendix C, Proposition C.1)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from src.evaluate import contract_value
from src.model import Disc, build_disc, refine_grid
from src.solver import kmid, premium


def slopes_of_retention(d: Disc, K_of_x: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Cellwise slopes s_i = (K(x_i) - K(x_{i-1})) / dx_i of a retention given as a function of the loss x = Q_X(p)."""
    k = K_of_x(d.x)
    return np.clip(np.diff(k) / d.dx, 0.0, 1.0)


def discrete_value(d: Disc, s: np.ndarray) -> float:
    """F_{eps,h}(s) = -L_h(s), the discrete expected utility (C.2)."""
    return contract_value(d, kmid(d, s), pi=premium(d, s))


def continuum_value(econ, eps: float, s_grid: np.ndarray, K_of_x: Callable, pi_exact: float, refine: int = 16) -> float:
    """F(K, C*_eps) of an exact retention, by midpoint quadrature on a ``refine``-times finer grid."""
    df = build_disc(econ, refine_grid(s_grid, refine), eps)
    return contract_value(df, K_of_x(df.x_mid), pi=pi_exact)


def full_insurance_premium(d: Disc) -> float:
    """pi_bar = (1+theta) int_0^1 Q_X(p) W'(p) dp, the premium of full insurance (K = 0), midpoint approximation."""
    return d.pi0


def expected_marginal_utility_bound(d: Disc, pi_bar: float) -> float:
    """C = ((2+theta)/2) E[u'(varpi + Y - t_bar)], t_bar = x_bar + pi_bar, under C*_eps (Proposition C.1)."""
    e = d.econ
    t_bar = e.x_bar + pi_bar
    eu = sum(e.bs[l] * np.exp(-e.etas[l] * (e.varpi - e.w_ref - t_bar)) * float(d.w_cell[l].sum())
             for l in range(e.L))
    return (2.0 + e.theta) / 2.0 * eu


def sup_error(x_nodes: np.ndarray, K_nodes: np.ndarray, K_of_x: Callable, n_eval: int = 20001) -> float:
    """sup_x |K_h(x) - K(x)| of the piecewise-linear reconstruction against the exact retention on [0, x_bar]."""
    xs = np.linspace(0.0, x_nodes[-1], n_eval)
    return float(np.max(np.abs(np.interp(xs, x_nodes, K_nodes) - K_of_x(xs))))


def loglog_slope(h: np.ndarray, err: np.ndarray) -> float:
    """Least-squares slope of log(err) on log(h), the empirical convergence order."""
    h, err = np.asarray(h), np.asarray(err)
    mask = err > 0
    return float(np.polyfit(np.log(h[mask]), np.log(err[mask]), 1)[0])
