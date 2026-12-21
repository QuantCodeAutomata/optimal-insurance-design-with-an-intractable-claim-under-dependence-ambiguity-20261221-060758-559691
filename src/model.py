"""Model primitives and the endogenous convex discretisation (paper Section 2, Appendix C.1-C.2).

Everything is parametrised by the tail probability s = 1 - p so that extreme layers keep full
floating-point precision: Q_X(1-s), the distortion w(s) and the adverse tail integrals
H_l(s) = int_0^s e^{-eta_l Q_v(v)} dv are all functions of s.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

ArrayFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class Economy:
    """Primitives of one insurance-design problem under an exponential-mixture utility.

    u(w) = -sum_l (b_l/eta_l) exp(-eta_l (w - w_ref)).

    Attributes
    ----------
    name: label of the economy.
    varpi: initial wealth.
    theta: safety loading.
    m0: atom of X at zero, F_X(0).
    etas, bs: exponential-mixture parameters (eta_l, b_l).
    w_ref: reference wealth of the utility.
    Q_s: s -> Q_X(1 - s), vectorised.
    w: pricing distortion s -> w(s) with w(0)=0, w(1)=1.
    ref_cum: (l, s) -> int_{1-s}^{1} a_{l,C0}(p) dp, the reference-law kernel integrated over the
        top s of the rank scale (independence: M_l * s).
    adv_cum: (l, s) -> H_l(s) = int_0^s e^{-eta_l Q_v(v)} dv, the adverse-law integral.
    ref_kernel: optional (l, p) -> a_{l,C0}(p), used by diagnostics.
    adv_kernel: optional (l, s) -> e^{-eta_l Q_v(s)} = a_{l,-}(1 - s).
    dw: optional derivative of w.
    d2w: optional second derivative of w.
    """

    name: str
    varpi: float
    theta: float
    m0: float
    etas: np.ndarray
    bs: np.ndarray
    w_ref: float
    Q_s: ArrayFn
    w: ArrayFn
    ref_cum: Callable[[int, np.ndarray], np.ndarray]
    adv_cum: Callable[[int, np.ndarray], np.ndarray]
    ref_kernel: Optional[Callable[[int, np.ndarray], np.ndarray]] = None
    adv_kernel: Optional[Callable[[int, np.ndarray], np.ndarray]] = None
    dw: Optional[ArrayFn] = None
    d2w: Optional[ArrayFn] = None
    extra: dict = field(default_factory=dict)

    @property
    def L(self) -> int:
        return len(self.etas)

    @property
    def x_bar(self) -> float:
        return float(self.Q_s(np.array([0.0]))[0])

    def u(self, wealth: np.ndarray) -> np.ndarray:
        """Utility of wealth."""
        wealth = np.asarray(wealth, dtype=float)
        return -sum(b / e * np.exp(-e * (wealth - self.w_ref)) for b, e in zip(self.bs, self.etas))

    def u_inv(self, value: float) -> float:
        """Certainty equivalent u^{-1}(value) by bisection on the strictly increasing u."""
        lo, hi = self.w_ref - 50.0, self.w_ref + 50.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if float(self.u(mid)) < value:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def make_grid(m0: float, n_uniform: int, n_tail: int = 0, s_tail: float = 1e-3,
              s_min: float = 1e-9, extra_breaks: tuple[float, ...] = ()) -> np.ndarray:
    """Tail-probability grid s_0 = 1-m0 > s_1 > ... > s_n = 0 of the cells partitioning [m0, 1].

    The bulk [m0, 1-s_tail] is uniform in p with ``n_uniform`` cells; the top s_tail of the rank
    scale is covered by ``n_tail`` cells geometrically graded in s from s_tail down to s_min, then
    one last cell [s_min, 0]. With ``n_tail = 0`` the whole range is uniform.
    ``extra_breaks`` are tail probabilities that must be cell boundaries (conditional-law breakpoints);
    they are added to the uniform part.
    """
    s_top = 1.0 - m0
    if n_tail == 0:
        s = np.linspace(s_top, 0.0, n_uniform + 1)
    else:
        bulk = np.linspace(s_top, s_tail, n_uniform + 1)
        tail = np.geomspace(s_tail, s_min, n_tail + 1)[1:]
        s = np.concatenate([bulk, tail, [0.0]])
    if extra_breaks:
        s = np.unique(np.concatenate([s, np.array(extra_breaks)]))[::-1]
    assert np.all(np.diff(s) < 0), "grid must be strictly decreasing in s"
    return s


def refine_grid(s: np.ndarray, factor: int) -> np.ndarray:
    """Split every cell of ``s`` into ``factor`` subcells (uniform in s within a cell)."""
    frac = np.arange(factor) / factor
    fine = s[:-1, None] + (s[1:] - s[:-1])[:, None] * frac[None, :]
    return np.concatenate([fine.ravel(), s[-1:]])


@dataclass
class Disc:
    """Discretised problem on a grid (Appendix C.1-C.2); all arrays are indexed by cell i = 1..n."""

    econ: Economy
    eps: float
    s: np.ndarray  # (n+1,) tail probabilities of the grid points
    x: np.ndarray  # (n+1,) x_i = Q_X(p_i)
    dx: np.ndarray  # (n,)
    dW: np.ndarray  # (n,)  W(p_i) - W(p_{i-1})
    c: np.ndarray  # (n,)  discrete marginal prices c_j^h
    x_mid: np.ndarray  # (n,)
    pi0: float  # premium at s = 0 slopes (full retention-free): (1+theta) sum dW x_mid
    z0: np.ndarray  # (L, n+1) log coefficients, column 0 = zero-loss cell
    w_cell: np.ndarray  # (L, n+1) cell weights w_{l,i}

    @property
    def n(self) -> int:
        return len(self.dx)


def cell_weights(econ: Economy, s: np.ndarray, eps: float) -> np.ndarray:
    """Integrated weights w_{l,0..n} of the kernel a_{l,eps} = (1-eps) a_{l,C0} + eps a_{l,-} (Step 3)."""
    s_asc = s[::-1]
    out = np.zeros((econ.L, len(s)))
    for l in range(econ.L):
        parts = []
        for frac, fn in ((1.0 - eps, econ.ref_cum), (eps, econ.adv_cum)):
            if frac == 0.0:
                parts.append(np.zeros(len(s) + 1))
                continue
            cum_asc = fn(l, np.concatenate([s_asc, [1.0]]))  # cumulative at s grid and at s=1
            parts.append(frac * cum_asc)
        cum_s = (parts[0] + parts[1])[: len(s)][::-1]  # cumulative at s_0 > ... > s_n
        cum_one = (parts[0] + parts[1])[-1]
        out[l, 0] = cum_one - cum_s[0]
        out[l, 1:] = cum_s[:-1] - cum_s[1:]
    return out


def build_disc(econ: Economy, s: np.ndarray, eps: float) -> Disc:
    """Cellwise quantities of Appendix C.1: x_i, dx_i, dW_i, c_j^h, log weights of (C.2)."""
    assert 0.0 <= eps <= 1.0
    s = np.asarray(s, dtype=float)
    x = econ.Q_s(s)
    dx = x[1:] - x[:-1]
    wv = econ.w(s)
    dW = wv[:-1] - wv[1:]  # W(p_i) - W(p_{i-1}) = w(s_{i-1}) - w(s_i)
    assert np.all(dx > 0) and np.all(dW > 0)
    # sum_{i>j} dW_i = w(s_j) because w(0) = 0 telescopes the layers above cell j
    c = (1.0 + econ.theta) * (wv[1:] + 0.5 * dW)
    x_mid = 0.5 * (x[:-1] + x[1:])
    pi0 = (1.0 + econ.theta) * float(np.sum(dW * x_mid))
    wc = cell_weights(econ, s, eps)
    with np.errstate(divide="ignore"):
        z0 = (np.log(econ.bs / econ.etas)[:, None] + np.log(wc)
              - (econ.etas * (econ.varpi - econ.w_ref))[:, None])
    return Disc(econ, eps, s, x, dx, dW, c, x_mid, pi0, z0, wc)
