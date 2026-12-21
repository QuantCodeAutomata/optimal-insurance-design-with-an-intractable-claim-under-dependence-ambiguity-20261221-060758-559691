"""Solve an economy and evaluate arbitrary contracts under the reference, adverse and mixed laws.

Public signatures
-----------------
solve_economy(econ, eps, s) -> dict with keys disc, slopes, x, I, K, pi, residual, iterations
retention_midpoints(d, x_nodes, K_nodes) -> K at the cell midpoints of ``d`` (piecewise-linear in x)
contract_value(d, K_mid) -> F = E_{C*_eps}[u(varpi - pi(K) + Y - K(U))] for retention K_mid on ``d``
contract_premium(d, K_mid) -> premium (C.1) of a retention given at cell midpoints
certainty_equivalent(econ, value) -> u^{-1}(value)
"""
from __future__ import annotations

import numpy as np

from src.model import Disc, Economy, build_disc
from src.solver import cs_residual, kend, premium, solve_slopes, solve_slopes_barrier


def solve_economy(econ: Economy, eps: float, s: np.ndarray, method: str = "barrier", **kw) -> dict:
    """Discretise on tail-probability grid ``s`` (decreasing), solve the convex program, rebuild the contract.

    method 'barrier' is the O(n) log-barrier Newton solver; 'newton' the dense projected Newton solver.
    """
    d = build_disc(econ, s, eps)
    slopes, info = (solve_slopes_barrier if method == "barrier" else solve_slopes)(d, **kw)
    k_nodes = kend(d, slopes)
    return {"disc": d, "slopes": slopes, "x": d.x, "K": k_nodes, "I": d.x - k_nodes,
            "pi": premium(d, slopes), "residual": cs_residual(d, slopes)[0], "iterations": info["iterations"]}


def retention_midpoints(d: Disc, x_nodes: np.ndarray, K_nodes: np.ndarray) -> np.ndarray:
    """Retention at the cell midpoints x_{i-1/2} of ``d`` for a piecewise-linear contract K(x)."""
    return np.interp(d.x_mid, x_nodes, K_nodes)


def contract_premium(d: Disc, K_mid: np.ndarray) -> float:
    """(1+theta) sum_i dW_i (x_{i-1/2} - K_{i-1/2})."""
    return d.pi0 - (1.0 + d.econ.theta) * float(np.sum(d.dW * K_mid))


def contract_value(d: Disc, K_mid: np.ndarray, pi: float | None = None) -> float:
    """Expected utility F(K, C*_eps) = -sum_l (b_l/eta_l) e^{-eta_l (varpi - w_ref - pi)} [w_l0 + sum_i w_li e^{eta_l K_i}]."""
    e = d.econ
    pi = contract_premium(d, K_mid) if pi is None else pi
    total = 0.0
    for l in range(e.L):
        inner = d.w_cell[l, 0] + float(np.sum(d.w_cell[l, 1:] * np.exp(e.etas[l] * K_mid)))
        total += e.bs[l] / e.etas[l] * np.exp(-e.etas[l] * (e.varpi - e.w_ref - pi)) * inner
    return -total


def certainty_equivalent(econ: Economy, value: float) -> float:
    """u^{-1}(value)."""
    return econ.u_inv(value)
