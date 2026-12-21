"""Rank-dependent duality under exponential utility (paper Section 7, Proposition 7.1, Theorem 7.2).

A CARA instance is described by the primitives below; all quantities of Section 7 (pricing rank transform,
induced weighting function, attainability function h, convex-order tests, martingale coupling) are functions
of such an instance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

Fn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class RduInstance:
    """CARA economy u(w) = -e^{-eta w}/eta with kernels a_{C0}, a_- and their primitives on [0, p]."""
    eta: float
    theta: float
    m0: float                  # atom of the primary loss at zero
    q_x: Fn                    # primary quantile Q_X(p)
    dq_x: Fn                   # q(p) = Q_X'(p) (0 on [0, m0])
    w: Fn                      # pricing distortion w(s)
    dw: Fn                     # w'(s)
    d2w: Fn                    # w''(s)
    a_ref: Fn                  # a_{C0}(p) = E_{C0}[e^{-eta Y} | U = p]
    a_adv: Fn                  # a_-(p) = e^{-eta Q_v(1-p)}
    a_ref_cum: Fn              # int_0^p a_{C0}
    a_adv_cum: Fn              # int_0^p a_-
    z_quantile: Fn             # quantile function of Z = e^{-eta Y}
    m_eta: float               # M_eta = E[e^{-eta Y}]
    z_support: tuple[float, float]  # (min, max) of Z

    def W(self, p: np.ndarray) -> np.ndarray:
        """Rank-space distortion W(p) = 1 - w(1 - p)."""
        return 1.0 - self.w(1.0 - np.asarray(p, float))

    def dW(self, p: np.ndarray) -> np.ndarray:
        """W'(p) = w'(1 - p)."""
        return self.dw(1.0 - np.asarray(p, float))

    def d2W(self, p: np.ndarray) -> np.ndarray:
        """W''(p) = -w''(1 - p)."""
        return -self.d2w(1.0 - np.asarray(p, float))

    def a_eps(self, eps: float, p: np.ndarray) -> np.ndarray:
        """a_eps = (1 - eps) a_{C0} + eps a_-."""
        return (1.0 - eps) * self.a_ref(p) + eps * self.a_adv(p)

    def a_eps_cum(self, eps: float, p: np.ndarray) -> np.ndarray:
        """int_0^p a_eps."""
        return (1.0 - eps) * self.a_ref_cum(p) + eps * self.a_adv_cum(p)


def w_inverse(inst: RduInstance, r: np.ndarray, iters: int = 80) -> np.ndarray:
    """W^{-1}(r) by vectorised bisection (W is strictly increasing from 0 to 1)."""
    r = np.asarray(r, float)
    lo, hi = np.zeros_like(r), np.ones_like(r)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        up = inst.W(mid) < r
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def omega(inst: RduInstance, eps: float, r: np.ndarray) -> np.ndarray:
    """Induced weighting function omega_eps(r) = (1/M_eta) int_0^{W^{-1}(r)} a_eps(p) dp (eq. 7.2)."""
    return inst.a_eps_cum(eps, w_inverse(inst, r)) / inst.m_eta


def omega_density_at_rank(inst: RduInstance, eps: float, p: np.ndarray) -> np.ndarray:
    """omega_eps'(W(p)) = a_eps(p) / (M_eta W'(p)) (eq. 7.5)."""
    return inst.a_eps(eps, p) / (inst.m_eta * inst.dW(p))


def net_hedging_gradient(inst: RduInstance, eps: float, p: np.ndarray, da_eps: Fn) -> np.ndarray:
    """gamma_eps(p) = a_eps'(p)/a_eps(p) - W''(p)/W'(p) (Theorem 3.4)."""
    return da_eps(p) / inst.a_eps(eps, p) - inst.d2W(p) / inst.dW(p)


def premium_p_form(inst: RduInstance, k: Fn, p: np.ndarray) -> float:
    """pi(K) = (1+theta) int_0^1 [Q_X(p) - K(p)] W'(p) dp (Lemma 2.4)."""
    return float((1.0 + inst.theta) * np.trapz((inst.q_x(p) - k(p)) * inst.dW(p), p))


def premium_r_form(inst: RduInstance, k: Fn, r: np.ndarray) -> float:
    """pi(K) = (1+theta) int_0^1 [Q~_X(r) - K~(r)] dr with Q~_X = Q_X o W^{-1}, K~ = K o W^{-1} (eq. 7.3)."""
    p = w_inverse(inst, r)
    return float((1.0 + inst.theta) * np.trapz(inst.q_x(p) - k(p), r))


def value_p_form(inst: RduInstance, k: Fn, varpi: float, p: np.ndarray, eps: float) -> float:
    """F(K, C*_eps) = -(1/eta) int_0^1 e^{-eta (varpi - pi(K) - K(p))} a_eps(p) dp."""
    pi = premium_p_form(inst, k, p)
    return float(-np.trapz(np.exp(-inst.eta * (varpi - pi - k(p))) * inst.a_eps(eps, p), p) / inst.eta)


def value_rdu_form(inst: RduInstance, k: Fn, varpi: float, r: np.ndarray, eps: float) -> float:
    """M_eta int_0^1 u(varpi - pi(K) - K~(r)) d omega_eps(r) (eq. 7.4), as a Riemann-Stieltjes sum in r."""
    pi = premium_r_form(inst, k, r)
    om = omega(inst, eps, r)
    rm = 0.5 * (r[1:] + r[:-1])
    kt = k(w_inverse(inst, rm))
    u = -np.exp(-inst.eta * (varpi - pi - kt)) / inst.eta
    return float(inst.m_eta * np.sum(u * np.diff(om)))


def attainability_h(inst: RduInstance, eps: float, omega_prime_at_w: Fn, p: np.ndarray) -> np.ndarray:
    """h_{omega,eps}(p) = (M_eta omega'(W(p)) W'(p) - eps a_-(p)) / (1 - eps) (eq. 7.7)."""
    return (inst.m_eta * omega_prime_at_w(p) * inst.dW(p) - eps * inst.a_adv(p)) / (1.0 - eps)


def call_function(values: np.ndarray, weights: np.ndarray, t: np.ndarray) -> np.ndarray:
    """E[(A - t)^+] of the discrete law (values, weights) at every strike in t."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.concatenate([[0.0], np.cumsum(w)])
    cvw = np.concatenate([[0.0], np.cumsum(w * v)])
    idx = np.searchsorted(v, t, side="right")
    return (cvw[-1] - cvw[idx]) - t * (cw[-1] - cw[idx])


def convex_order_gap(a_values: np.ndarray, a_weights: np.ndarray, b_values: np.ndarray, b_weights: np.ndarray,
                     t_grid: np.ndarray) -> tuple[float, float]:
    """(max_t [E(A-t)^+ - E(B-t)^+], |E A - E B|): A <=_cx B iff the first is <= 0 and the second is 0."""
    gap = call_function(a_values, a_weights, t_grid) - call_function(b_values, b_weights, t_grid)
    return float(np.max(gap)), float(abs(np.dot(a_values, a_weights) - np.dot(b_values, b_weights)))


def conditional_on_primary_loss(inst: RduInstance, h: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values and weights of E[h(U) | X]: h on the ranks above m0, one atom (mean of h on [0, m0]) at X = 0."""
    dp = np.diff(p)
    hm = 0.5 * (h[1:] + h[:-1])
    pm = 0.5 * (p[1:] + p[:-1])
    pos = pm > inst.m0
    values, weights = hm[pos], dp[pos]
    if inst.m0 > 0:
        atom_w = float(np.sum(dp[~pos]))
        values = np.append(values, float(np.sum(hm[~pos] * dp[~pos]) / atom_w))
        weights = np.append(weights, atom_w)
    return values, weights


def z_atoms(inst: RduInstance, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n equal-weight atoms of Z = e^{-eta Y}: the means of Z over the n quantile bins (preserves E Z)."""
    sub = 40
    u = (np.arange(n * sub) + 0.5) / (n * sub)
    z = inst.z_quantile(u).reshape(n, sub).mean(axis=1)
    return z, np.full(n, 1.0 / n)


def strassen_coupling(h_cells: np.ndarray, z_values: np.ndarray) -> np.ndarray | None:
    """Joint law pi_ij of (U-cell, Z-atom) with uniform marginals and E[Z | U = cell i] = h_i (Strassen).

    Solved as a feasibility linear program on the grid; returns None when no martingale coupling exists.
    """
    n, m = len(h_cells), len(z_values)
    rows, cols, vals = [], [], []
    for i in range(n):  # sum_j pi_ij = 1/n
        rows += [i] * m; cols += [i * m + j for j in range(m)]; vals += [1.0] * m
    for j in range(m):  # sum_i pi_ij = 1/m
        rows += [n + j] * n; cols += [i * m + j for i in range(n)]; vals += [1.0] * n
    for i in range(n):  # sum_j pi_ij z_j = h_i / n
        rows += [n + m + i] * m; cols += [i * m + j for j in range(m)]; vals += list(z_values)
    a_eq = coo_matrix((vals, (rows, cols)), shape=(n + m + n, n * m)).tocsr()
    b_eq = np.concatenate([np.full(n, 1.0 / n), np.full(m, 1.0 / m), h_cells / n])
    res = linprog(np.zeros(n * m), A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if res.status != 0:
        return None
    return res.x.reshape(n, m)
