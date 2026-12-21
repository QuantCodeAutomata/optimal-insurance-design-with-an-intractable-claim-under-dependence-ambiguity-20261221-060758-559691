"""Closed-form building blocks of Examples 4.1, D.1 and D.2 (benchmarks and primitives)."""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

# ---------------------------------------------------------------- Example 4.1


def deductible_equation(d: float, eps: float) -> float:
    """d + 6 eps/(5+3 eps) e^{-d} - 1/3, the switching condition of Example 4.1."""
    return d + 6.0 * eps / (5.0 + 3.0 * eps) * np.exp(-d) - 1.0 / 3.0


def deductible_ex41(eps: float) -> float:
    """Optimal straight deductible d_eps of Example 4.1 (0 for eps >= 1/3)."""
    if eps >= 1.0 / 3.0:
        return 0.0
    return float(brentq(deductible_equation, 0.0, 1.0, args=(eps,), xtol=1e-14))


def expenditure_ex41(eps: float) -> float:
    """pi_eps = (3/10)(1 - d_eps)^2."""
    return 0.3 * (1.0 - deductible_ex41(eps)) ** 2


# ---------------------------------------------------------------- Example D.1
M0_D1 = 2.0 * (np.exp(0.5) - 1.0)  # E[e^{-Y} | U = p], p <= 1/2


def _i0_ref() -> float:
    """I_{0,C0} = M_0 int_0^{1/2} e^{4p} dp."""
    return M0_D1 * (np.exp(2.0) - 1.0) / 4.0


def _i0_adv() -> float:
    """I_{0,C^-} = int_0^{1/2} e^{5p} dp."""
    return (np.exp(2.5) - 1.0) / 5.0


def n_d1(eps: float, r: float) -> float:
    """N_eps(r) = (1-eps) I_{0,C0} + eps I_{0,C^-} + int_{1/2}^r e^{5p} dp."""
    return (1 - eps) * _i0_ref() + eps * _i0_adv() + (np.exp(5 * r) - np.exp(2.5)) / 5.0


def psi_d1(eps: float, r: float) -> float:
    """Psi_eps(r) = (2/(e^2-1)) [e^{-3r} N_eps(r) + (e^2 - e^{2r})/2]."""
    return 2.0 / (np.exp(2.0) - 1.0) * (np.exp(-3 * r) * n_d1(eps, r) + (np.exp(2.0) - np.exp(2 * r)) / 2.0)


def loading_d1() -> float:
    """theta with 1 + theta = 1/Psi_0(1/2)."""
    return 1.0 / psi_d1(0.0, 0.5) - 1.0


def root_d1(eps: float) -> float:
    """r(eps) in [1/2, 1): Psi_eps(r) = Psi_0(1/2)."""
    target = psi_d1(0.0, 0.5)
    if eps == 0.0:
        return 0.5
    return float(brentq(lambda r: psi_d1(eps, r) - target, 0.5, 1.0 - 1e-12, xtol=1e-14))


def expenditure_d1(r: float, theta: float) -> float:
    """pi(K^r) = 3 (1+theta) int_r^1 (p - r) W'(p) dp with W'(p) = 2 e^{2p}/(e^2-1)."""
    val, _ = quad(lambda p: (p - r) * 2.0 * np.exp(2 * p) / (np.exp(2.0) - 1.0), r, 1.0, epsabs=1e-14, epsrel=1e-13)
    return 3.0 * (1.0 + theta) * val


def exposure_d1(eps: float, varpi: float = 1.0) -> float:
    """Delta(K_eps) = e^{-varpi + pi_eps} (I_{0,C^-} - I_{0,C0})."""
    th = loading_d1()
    return float(np.exp(-varpi + expenditure_d1(root_d1(eps), th)) * (_i0_adv() - _i0_ref()))


# ---------------------------------------------------------------- Example D.2
def m_d2(k: np.ndarray) -> np.ndarray:
    """M(k) = E[u'(1 + Y - k)] = sinh(1) e^{k} + (1/2) sinh(2) e^{2k}, Y ~ U[-1, 1]."""
    k = np.asarray(k, float)
    return np.sinh(1.0) * np.exp(k) + 0.5 * np.sinh(2.0) * np.exp(2 * k)


def z0_d2() -> float:
    """Z_0 = int_0^1 M(t/2) dt."""
    return float(2.0 * np.sinh(1.0) * (np.exp(0.5) - 1.0) + 0.5 * np.sinh(2.0) * (np.exp(1.0) - 1.0))


def w_big_d2(p: np.ndarray) -> np.ndarray:
    """W(p) = int_0^p M(t/2) dt / Z_0."""
    p = np.asarray(p, float)
    return (2.0 * np.sinh(1.0) * np.expm1(p / 2.0) + 0.5 * np.sinh(2.0) * np.expm1(p)) / z0_d2()


def pi0_d2() -> float:
    """pi_0 = (1/2) int_0^1 p W'(p) dp."""
    val, _ = quad(lambda p: p * float(m_d2(p / 2.0)) / z0_d2(), 0.0, 1.0, epsabs=1e-14)
    return 0.5 * val
