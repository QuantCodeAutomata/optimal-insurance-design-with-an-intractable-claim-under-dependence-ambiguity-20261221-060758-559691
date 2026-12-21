"""Convex solver for the discretised robust insurance-design problem (paper Appendix C).

Minimises log L_h(s) over cellwise retention slopes s in [0,1]^n (equations (C.1)-(C.2)); the
function is a log-sum-exp of affine functions of s and hence convex. A projected Newton method
with the exact Hessian is the main solver; a sparse cvxpy formulation (``log_sum_exp``) is the
independent cross-check. The discrete complementary-slackness residual is equation (C.4).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from src.model import Disc


def kmid(d: Disc, s: np.ndarray) -> np.ndarray:
    """Midpoint retentions K_{i-1/2}^h = sum_{j<=i} s_j dx_j - s_i dx_i / 2."""
    t = s * d.dx
    return np.cumsum(t) - 0.5 * t


def kend(d: Disc, s: np.ndarray) -> np.ndarray:
    """Node retentions K_i^h (i = 0..n), K_0 = 0."""
    return np.concatenate([[0.0], np.cumsum(s * d.dx)])


def premium(d: Disc, s: np.ndarray) -> float:
    """Discretised premium pi_h(s) = (1+theta) sum_i dW_i (x_{i-1/2} - K_{i-1/2}^h)   (C.1)."""
    return d.pi0 - float(np.sum(d.c * d.dx * s))


def _terms(d: Disc, s: np.ndarray) -> np.ndarray:
    """Log-terms z_{l,i}(s) of log L_h = logsumexp(z)."""
    eta = d.econ.etas[:, None]
    km = np.concatenate([[0.0], kmid(d, s)])[None, :]
    return d.z0 + eta * (premium(d, s) + km)


def log_objective(d: Disc, s: np.ndarray) -> float:
    """log L_h(s), L_h being the negative discrete expected utility (C.2)."""
    return float(logsumexp(_terms(d, s)))


def _softmax_parts(d: Disc, s: np.ndarray):
    z = _terms(d, s)
    p = np.exp(z - logsumexp(z))
    return p


def grad_hess(d: Disc, s: np.ndarray, hessian: bool = True):
    """Gradient of log L_h w.r.t. the retained money t_j = s_j dx_j and (optionally) its Hessian.

    Returns (g_hat, H_hat, phi) where g_hat_j = d log L / d t_j, H_hat the Hessian in t, and
    phi_j = -g_hat_j / sum_l eta_l P_l the normalised switching function of Step 7.
    The Hessian is a covariance: tridiagonal-plus-low-rank after Sherman-Morrison, assembled here
    in O(L n^2) from reverse cumulative sums.
    """
    eta = d.econ.etas
    p = _softmax_parts(d, s)
    n = d.n
    g = np.zeros(n)
    P = p.sum(axis=1)
    m_all = []
    for l in range(len(eta)):
        q = p[l, 1:]
        m = np.cumsum(q[::-1])[::-1] - 0.5 * q  # sum_{i>j} p_i + p_j / 2
        m_all.append(m)
        g += eta[l] * (m - d.c * P[l])
    phi = -g / float(np.sum(eta * P))
    if not hessian:
        return g, None, phi
    idx = np.arange(n)
    mx = np.maximum.outer(idx, idx)
    H = np.zeros((n, n))
    for l in range(len(eta)):
        q, m = p[l, 1:], m_all[l]
        N = m[mx]
        N[idx, idx] = m - 0.25 * q
        H += eta[l] ** 2 * (N - np.outer(d.c, m) - np.outer(m, d.c) + P[l] * np.outer(d.c, d.c))
    H -= np.outer(g, g)
    return g, H, phi


def cs_residual(d: Disc, s: np.ndarray) -> tuple[float, np.ndarray]:
    """Scale-adjusted complementary-slackness residual (C.4).

    max_j max{ phi_j (1 - s_j) / w(1-p_{j-1}), -phi_j s_j / w(1-p_{j-1}), 0 } with the normalised
    switching function phi_j = c_j - sum_i b_ij M_i / sum_i M_i.
    """
    _, _, phi = grad_hess(d, s, hessian=False)
    wprev = d.econ.w(d.s[:-1])
    r = np.maximum(np.maximum(phi * (1.0 - s), -phi * s), 0.0) / wprev
    return float(r.max()), r


def solve_slopes(d: Disc, s0: np.ndarray | None = None, tol: float = 1e-11, max_iter: int = 200,
                 ridge: float = 1e-12) -> tuple[np.ndarray, dict]:
    """Projected Newton method with Armijo backtracking on the projection arc for min log L_h.

    A tiny relative ridge handles the flat direction that arises under CARA at theta = 0. Convergence
    is declared when the complementary-slackness residual (C.4) falls below ``tol``.
    """
    n = d.n
    s = np.full(n, 0.5) if s0 is None else np.clip(np.asarray(s0, float).copy(), 0.0, 1.0)
    f = log_objective(d, s)
    eta_sum = float(np.sum(d.econ.etas))
    res = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        g, H, phi = grad_hess(d, s)
        res, _ = cs_residual(d, s)
        if res < tol:
            it -= 1
            break
        gn = g / eta_sum
        # epsilon-active set (Bertsekas): variables near a bound whose gradient pushes outward
        pg = np.abs(s - np.clip(s - gn, 0.0, 1.0))
        delta = min(0.1, float(pg.max()))
        active = ((s <= delta) & (g > 0)) | ((s >= 1.0 - delta) & (g < 0))
        free = ~active
        accepted = False
        for damping in (ridge, 1e-9, 1e-6, 1e-3, 1e-1, None):
            step = np.zeros(n)
            if damping is None:
                step = -gn / d.dx  # projected-gradient fallback in t-space
            elif free.any():
                Hf = H[np.ix_(free, free)]
                mu = damping * max(float(np.mean(np.diag(Hf))), 1e-300)
                try:
                    dt = np.linalg.solve(Hf + mu * np.eye(Hf.shape[0]), -g[free])
                except np.linalg.LinAlgError:
                    continue
                step[free] = dt / d.dx[free]
            if float(np.dot(g, step * d.dx)) >= 0.0:
                continue
            alpha = 1.0
            for _ in range(40):
                s_new = np.clip(s + alpha * step, 0.0, 1.0)
                f_new = log_objective(d, s_new)
                if f_new < f + 1e-4 * float(np.dot(g, (s_new - s) * d.dx)):
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break
        if not accepted:
            break
        s, f = s_new, f_new
    res, _ = cs_residual(d, s)
    return s, {"iterations": it, "residual": res, "log_objective": f}


def solve_slopes_cvxpy(d: Disc, solver: str = "CLARABEL") -> np.ndarray:
    """Independent cross-check: the same convex program in cvxpy with ``log_sum_exp``."""
    import cvxpy as cp

    n = d.n
    s = cp.Variable(n)
    K = cp.cumsum(cp.multiply(d.dx, s))
    Kmid = K - 0.5 * cp.multiply(d.dx, s)
    pi = d.pi0 - cp.sum(cp.multiply(d.c * d.dx, s))
    exprs = []
    for l, eta in enumerate(d.econ.etas):
        z0 = d.z0[l]
        finite0 = np.isfinite(z0[0])
        if finite0:
            exprs.append(cp.reshape(z0[0] + eta * pi, (1,), order="C"))
        exprs.append(z0[1:] + eta * (pi + Kmid))
    obj = cp.log_sum_exp(cp.hstack(exprs))
    prob = cp.Problem(cp.Minimize(obj), [s >= 0, s <= 1])
    prob.solve(solver=solver)
    return np.clip(np.asarray(s.value).ravel(), 0.0, 1.0)


def expenditure(d: Disc, s: np.ndarray) -> float:
    """Optimal expenditure pi_h(s) of the discrete contract."""
    return premium(d, s)


def indemnity_nodes(d: Disc, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear indemnity I(x_i) = x_i - K_i^h at the nodes (Step 6); slopes 1 - s_i in [0,1]."""
    return d.x, d.x - kend(d, s)
