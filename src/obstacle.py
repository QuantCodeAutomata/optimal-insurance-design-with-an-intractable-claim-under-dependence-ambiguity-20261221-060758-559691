"""Double-obstacle boundary-value problem of Corollary B.4 (CARA), independent of the convex solver.

Find psi on [0, 1] with psi(0) = psi_left, psi(1) = psi_right and, with alpha = a'/a and c = eta q,

    min{ max{ psi'' - (alpha + c) psi', W - psi }, psi'' - alpha psi' } = 0,   psi' > 0.

The optimal retention is K(p) = (1/eta) log(psi'(p)/psi'(0)) - (1/eta) log(a(p)/a(0)).

Method: the variational inequality says that K' = q where psi > W (retention), K' = 0 where psi < W
(full marginal coverage) and psi = W on coinsurance intervals (sliding mode). It is regularised as
the smooth boundary-value problem psi'' = (alpha + c sigmoid((psi - W)/delta)) psi' on a uniform grid with
second-order central differences, solved by damped Newton (tridiagonal Jacobian) with continuation
delta -> 0 (each stage warm-started by the previous one). The residual of the *unregularised*
discrete min-max system is reported as a diagnostic. (A plain semismooth Newton iteration on the
min-max system 2-cycles between active sets, hence the regularisation.)
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.special import expit


def _regularised_system(psi: np.ndarray, delta: float, p: np.ndarray, alpha: np.ndarray, w_obs: np.ndarray, c: float):
    """Residual R (scaled by h^2) and tridiagonal Jacobian of the regularised problem at the interior nodes."""
    h = p[1] - p[0]
    sg = expit((psi - w_obs) / delta)
    dsg = sg * (1.0 - sg) / delta
    d1 = (psi[2:] - psi[:-2]) / (2.0 * h)
    d2 = (psi[2:] - 2.0 * psi[1:-1] + psi[:-2]) / h**2
    drift = alpha[1:-1] + c * sg[1:-1]
    res = (d2 - drift * d1) * h * h
    lo, up = 1.0 + 0.5 * h * drift, 1.0 - 0.5 * h * drift
    mid = -2.0 - c * dsg[1:-1] * d1 * h * h
    return res, diags([lo[1:], mid, up[:-1]], [-1, 0, 1], format="csc")


def minmax_residual(psi: np.ndarray, p: np.ndarray, alpha: np.ndarray, w_obs: np.ndarray, c: float) -> float:
    """max_i |min{max{L_q psi, W - psi}, L_0 psi}| on interior nodes, with L_c psi = h^2 (psi'' - (alpha + c) psi')."""
    h = p[1] - p[0]
    d1 = (psi[2:] - psi[:-2]) / (2.0 * h)
    d2 = (psi[2:] - 2.0 * psi[1:-1] + psi[:-2]) / h**2
    l0 = (d2 - alpha[1:-1] * d1) * h * h
    lq = (d2 - (alpha[1:-1] + c) * d1) * h * h
    g = np.minimum(np.maximum(lq, w_obs[1:-1] - psi[1:-1]), l0)
    return float(np.max(np.abs(g)))


def solve_double_obstacle(p: np.ndarray, alpha: np.ndarray, w_obs: np.ndarray, c: float, psi_left: float,
                          psi_right: float, delta_start: float, delta_end: float, stages_per_decade: int = 2,
                          rel_tol: float = 1e-5, max_newton: int = 100) -> tuple[np.ndarray, dict]:
    """Solve the double-obstacle problem on the uniform grid ``p`` by regularisation continuation.

    The Newton tolerance on the h^2-scaled residual is ``rel_tol * h^2``.
    Returns psi and a dict with the final regularisation width, the Newton count and residual diagnostics.
    """
    psi = psi_left + (psi_right - psi_left) * (p - p[0]) / (p[-1] - p[0])
    n_stages = int(round(np.log10(delta_start / delta_end) * stages_per_decade)) + 1
    tol = rel_tol * (p[1] - p[0]) ** 2
    newton_total = 0
    norm = np.inf
    for delta in np.geomspace(delta_start, delta_end, n_stages):
        for _ in range(max_newton):
            res, jac = _regularised_system(psi, delta, p, alpha, w_obs, c)
            norm = float(np.max(np.abs(res)))
            if norm < tol:
                break
            step = spsolve(jac, -res)
            t = 1.0
            while t > 1e-6:
                trial = psi.copy()
                trial[1:-1] += t * step
                if np.max(np.abs(_regularised_system(trial, delta, p, alpha, w_obs, c)[0])) < (1.0 - 1e-4 * t) * norm:
                    break
                t *= 0.5
            psi = trial
            newton_total += 1
        else:
            raise RuntimeError(f"Newton did not converge at delta={delta:.3g} (residual {norm:.3g})")
    return psi, {"delta_final": float(delta), "newton_iterations": newton_total, "regularised_residual": norm,
                 "minmax_residual": minmax_residual(psi, p, alpha, w_obs, c)}


def retention_from_psi(p: np.ndarray, psi: np.ndarray, kernel: np.ndarray, eta: float) -> np.ndarray:
    """K(p) = (1/eta)[log(psi'(p)/psi'(0)) - log(a(p)/a(0))] with second-order differences for psi'."""
    dpsi = np.gradient(psi, p, edge_order=2)
    return (np.log(dpsi / dpsi[0]) - np.log(kernel / kernel[0])) / eta
