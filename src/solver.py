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


# ---------------------------------------------------------------------------------------------
# Linear-complexity barrier Newton solver (paper Appendix C.4 remark: the Hessian of the
# log-sum-exp objective is tridiagonal plus a low-rank correction in the node retentions K_i).
# ---------------------------------------------------------------------------------------------
def _banded_solve(diag: np.ndarray, off: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a symmetric tridiagonal system with partial pivoting (LAPACK gtsv via solve_banded)."""
    from scipy.linalg import solve_banded

    ab = np.zeros((3, len(diag)))
    ab[0, 1:] = off
    ab[1] = diag
    ab[2, :-1] = off
    return solve_banded((1, 1), ab, rhs)


class _KSpace:
    """Objective log L_h in the node retentions K_1..K_n (K_0 = 0) with O(n) Hessian algebra."""

    def __init__(self, d: Disc):
        self.d = d
        self.n = d.n
        self.eta = d.econ.etas
        self.a = np.append(d.c[1:], 0.0) - d.c  # d pi / d K_k = c_{k+1} - c_k
        self.eta_sum = float(np.sum(self.eta))

    def _m(self, K: np.ndarray) -> np.ndarray:
        Kp = np.concatenate([[0.0], K])
        return 0.5 * (Kp[1:] + Kp[:-1])

    def pi(self, K: np.ndarray) -> float:
        t = np.diff(np.concatenate([[0.0], K]))
        return self.d.pi0 - float(np.sum(self.d.c * t))

    def value(self, K: np.ndarray) -> float:
        z = self.d.z0 + self.eta[:, None] * (self.pi(K) + np.concatenate([[0.0], self._m(K)]))[None, :]
        return float(logsumexp(z))

    def grad_and_parts(self, K: np.ndarray):
        d = self.d
        z = d.z0 + self.eta[:, None] * (self.pi(K) + np.concatenate([[0.0], self._m(K)]))[None, :]
        p = np.exp(z - logsumexp(z))
        q = p[:, 1:]
        P = p.sum(axis=1)
        u = 0.5 * (q + np.concatenate([q[:, 1:], np.zeros((len(self.eta), 1))], axis=1))  # B^T q_l
        G = float(np.dot(self.eta, P)) * self.a + (self.eta[:, None] * u).sum(axis=0)
        return G, q, P, u

    def hess_parts(self, q, P, u):
        """Return (diag, off, U, C): H = tridiag(diag, off) + U C U^T."""
        eta2 = self.eta ** 2
        Q = (eta2[:, None] * q).sum(axis=0)
        qn = np.append(Q[1:], 0.0)
        diag = 0.25 * (Q + qn)
        off = 0.25 * Q[1:]
        L = len(self.eta)
        U = np.column_stack([self.a] + [u[l] for l in range(L)])
        gvec = np.concatenate([[float(np.dot(self.eta, P))], self.eta])
        C = np.zeros((L + 1, L + 1))
        for l in range(L):
            C[0, l + 1] += eta2[l]
            C[l + 1, 0] += eta2[l]
            C[0, 0] += eta2[l] * P[l]
        C -= np.outer(gvec, gvec)
        return diag, off, U, C


def _tri_matvec(diag, off, x):
    y = diag * x
    y[:-1] += off * x[1:]
    y[1:] += off * x[:-1]
    return y


def _solve_low_rank(diag, off, U, C, rhs, refine: int = 3):
    """Solve (T + U C U^T) x = rhs by Woodbury with iterative refinement against the exact operator."""
    def solve0(r):
        Ti_r = _banded_solve(diag, off, r)
        Ti_U = np.column_stack([_banded_solve(diag, off, U[:, j]) for j in range(U.shape[1])])
        k = np.eye(U.shape[1]) + C @ (U.T @ Ti_U)
        return Ti_r - Ti_U @ np.linalg.solve(k, C @ (U.T @ Ti_r))

    matvec = lambda x: _tri_matvec(diag, off, x) + U @ (C @ (U.T @ x))
    x = solve0(rhs)
    for _ in range(refine):
        r = rhs - matvec(x)
        x = x + solve0(r)
    return x


def solve_slopes_barrier(d: Disc, mu0: float = 1e-2, mu_min: float = 1e-13, shrink: float = 0.2,
                         newton_tol: float = 1e-10, max_newton: int = 60) -> tuple[np.ndarray, dict]:
    """Log-barrier Newton method for min log L_h over s in [0,1]^n with O(n) work per iteration.

    The barrier is mu * wt_j * (-log s_j - log(1 - s_j)) with wt_j = dx_j w(1-p_{j-1}) so that the
    scale-adjusted residual (C.4) of the barrier solution is of the order of mu.
    """
    ks = _KSpace(d)
    n = d.n
    dx = d.dx
    wt = dx * d.econ.w(d.s[:-1])
    wt = wt / float(np.mean(wt))
    K = np.cumsum(0.5 * dx)

    def tvec(K):
        return np.diff(np.concatenate([[0.0], K]))

    def feasible(K):
        t = tvec(K)
        return bool(np.all(t > 0) and np.all(t < dx))

    def merit(K, mu):
        t = tvec(K)
        if np.any(t <= 0) or np.any(t >= dx):
            return np.inf
        s = t / dx
        return ks.value(K) / ks.eta_sum - mu * float(np.sum(wt * (np.log(s) + np.log1p(-s))))

    mu = mu0
    total = 0
    while True:
        for _ in range(max_newton):
            total += 1
            t = tvec(K)
            s = t / dx
            G, q, P, u = ks.grad_and_parts(K)
            bar_t = mu * wt * (-1.0 / t + 1.0 / (dx - t))  # d barrier / d t_j
            g = G / ks.eta_sum + (bar_t - np.append(bar_t[1:], 0.0))
            diag, off, U, C = ks.hess_parts(q, P, u)
            diag, off, C = diag / ks.eta_sum, off / ks.eta_sum, C / ks.eta_sum
            dd = mu * wt * (1.0 / t ** 2 + 1.0 / (dx - t) ** 2)
            diag = diag + dd + np.append(dd[1:], 0.0)
            off = off - dd[1:]
            step = _solve_low_rank(diag, off, U, C, -g)
            dec = -float(np.dot(g, step))
            if dec < newton_tol * max(mu, 1e-300) or dec < 1e-30:
                break
            alpha = 1.0
            while not feasible(K + alpha * step):
                alpha *= 0.5
                if alpha < 1e-16:
                    break
            f0 = merit(K, mu)
            ok = False
            while alpha > 1e-16:
                if merit(K + alpha * step, mu) <= f0 - 1e-4 * alpha * dec:
                    ok = True
                    break
                alpha *= 0.5
            if not ok:
                break
            K = K + alpha * step
        if mu <= mu_min:
            break
        mu = max(mu * shrink, mu_min)
    s = np.clip(tvec(K) / dx, 0.0, 1.0)
    res, _ = cs_residual(d, s)
    return s, {"iterations": total, "residual": res, "log_objective": log_objective(d, s)}
