"""Synthetic model primitives of the paper's numerical examples (no market data is used).

Every function returns an ``Economy`` (see src/model.py): loss quantile, secondary-claim quantile,
utility, pricing distortion, reference coupling and loading of one example. Parameters come from
src/config.py.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from src import closed_forms as cf
from src import config as C
from src import distortions as dist
from src import rdu
from src.model import Economy
from src.quadrature import cum_quad


def _const_ref(consts: np.ndarray):
    """Independence reference law: a_{l,C0}(p) = E[e^{-eta_l Y}] for all p."""
    return lambda l, s: consts[l] * np.asarray(s, float)


def example_3_1() -> Economy:
    """Example 3.1: uniform loss, bounded adverse secondary claim, inverse-S Wang pricing (exp_2)."""
    eta = np.array([C.EX31_ETA])
    w, dw, d2w = dist.wang(C.EX31_A_W, C.EX31_B_W)
    bY, ps, ks = C.EX31_B_Y, C.EX31_P_STAR, C.EX31_K_S

    def adv_kernel(l, s):  # e^{-eta Q_v(s)}, Q_v(s) = -(bY/ks) log(1 + e^{ks (1-s-p*)})
        return np.exp(eta[l] * (bY / ks) * np.logaddexp(0.0, ks * (1.0 - np.asarray(s, float) - ps)))

    adv_cum = lambda l, s: cum_quad(lambda v: adv_kernel(l, v), s, order_split=4)
    const = np.array([quad(lambda v: adv_kernel(0, np.array([v]))[0], 0, 1, points=[1 - ps], limit=400,
                           epsabs=1e-13)[0]])
    return Economy("example_3_1", C.EX31_VARPI, C.EX31_THETA, 0.0, eta, np.array([1.0]), 0.0,
                   lambda s: C.EX31_X_BAR * (1.0 - np.asarray(s, float)), w, _const_ref(const), adv_cum,
                   ref_kernel=lambda l, p: np.full_like(np.asarray(p, float), const[l]),
                   adv_kernel=adv_kernel, dw=dw, d2w=d2w, extra={"M": const})


def example_4_1() -> Economy:
    """Example 4.1: no-loss atom 1/2, two-point secondary claim, expected-value pricing, loading 6/5 (exp_3)."""
    L2 = np.log(2.0)
    eta = np.array([1.0])
    w, dw, d2w = dist.identity()

    def adv_kernel(l, s):  # e^{-Q_v(s)}: 2 on (0,1/2), 1/2 on (1/2,1)
        return np.where(np.asarray(s, float) < 0.5, 2.0, 0.5)

    def adv_cum(l, s):
        s = np.asarray(s, float)
        return np.where(s <= 0.5, 2.0 * s, 1.0 + 0.5 * (s - 0.5))

    return Economy("example_4_1", C.EX41_VARPI, C.EX41_THETA, 0.5, eta, np.array([1.0]), 0.0,
                   lambda s: 1.0 - 2.0 * np.asarray(s, float), w, _const_ref(np.array([1.25])), adv_cum,
                   ref_kernel=lambda l, p: np.full_like(np.asarray(p, float), 1.25),
                   adv_kernel=adv_kernel, dw=dw, d2w=d2w, extra={"log2": L2})


def example_4_2(beta_y: float, a_w: float = C.EX42_A_W, b_w: float = C.EX42_B_W,
                theta: float = C.EX42_THETA, big_m: float = C.EX42_M) -> Economy:
    """Example 4.2: exponential-tailed secondary claim Q_v(s) = M + log(s)/beta_Y, Wang pricing (exp_4)."""
    eta = C.EX42_ETA
    nu = eta / beta_y
    assert nu < 1.0, "Assumption 2.5 requires beta_Y > eta"
    pref = np.exp(-eta * big_m)
    w, dw, d2w = dist.wang(a_w, b_w)
    ref_const = np.array([pref / (1.0 - nu)])
    return Economy(f"example_4_2_beta{beta_y}", C.EX42_VARPI, theta, 0.0, np.array([eta]), np.array([1.0]), 0.0,
                   lambda s: C.EX42_X_BAR * (1.0 - np.asarray(s, float) ** 0.25), w, _const_ref(ref_const),
                   lambda l, s: pref * np.asarray(s, float) ** (1.0 - nu) / (1.0 - nu),
                   ref_kernel=lambda l, p: np.full_like(np.asarray(p, float), ref_const[l]),
                   adv_kernel=lambda l, s: pref * np.asarray(s, float) ** (-nu),
                   dw=dw, d2w=d2w, extra={"nu": nu, "kappa_W": 1.0 - b_w ** 2})


def example_4_3() -> Economy:
    """Example 4.3: DARA mixture utility, power distortion s^{3/4}, log-tailed secondary claim (exp_5)."""
    eta = np.array(C.EX43_ETAS)
    kap = C.EX43_SEC_SCALE  # Q_v(s) = kap * log s
    expo = kap * eta  # e^{-eta Q_v(s)} = s^{-kap eta}
    assert np.all(expo < 1.0)
    w, dw, d2w = dist.power(C.EX43_BETA)
    ref_const = 1.0 / (1.0 - expo)
    return Economy("example_4_3", C.EX43_VARPI, C.EX43_THETA, 0.0, eta, np.array(C.EX43_BS), 0.0,
                   lambda s: 1.0 - np.asarray(s, float) ** C.EX43_GAMMA, w, _const_ref(ref_const),
                   lambda l, s: np.asarray(s, float) ** (1.0 - expo[l]) / (1.0 - expo[l]),
                   ref_kernel=lambda l, p: np.full_like(np.asarray(p, float), ref_const[l]),
                   adv_kernel=lambda l, s: np.asarray(s, float) ** (-expo[l]), dw=dw, d2w=d2w,
                   extra={"ref_const": ref_const})


def example_5_1(bernstein=None) -> Economy:
    """Example 5.1: X = 4U, Y = -V, DARA mixture, exponential concave distortion (exp_6).

    ``bernstein`` is a BernsteinCopula (src/bernstein.py) for the smooth reference density, or None
    for reference independence.
    """
    etas = np.array(C.EX51_ETAS)
    w, dw, d2w = dist.exp_concave(C.EX51_DIST_K)
    theta = (1.0 - np.exp(-C.EX51_DIST_K)) / (1.0 - np.exp(-0.8)) - 1.0
    ind_const = np.expm1(etas) / etas  # E[e^{eta V}], V ~ U[0,1]
    if bernstein is None:
        ref_cum, ref_kernel = _const_ref(ind_const), (lambda l, p: np.full_like(np.asarray(p, float), ind_const[l]))
    else:
        ref_cum = lambda l, s: bernstein.tail_cum(l, s)
        ref_kernel = lambda l, p: bernstein.kernel(l, p)
    return Economy("example_5_1" + ("_bernstein" if bernstein is not None else "_indep"), C.EX51_VARPI,
                   float(theta), 0.0, etas, np.array(C.EX51_BS), 0.0,
                   lambda s: C.EX51_X_BAR * (1.0 - np.asarray(s, float)), w, ref_cum,
                   lambda l, s: (np.exp(etas[l]) - np.exp(etas[l] * (1.0 - np.asarray(s, float)))) / etas[l],
                   ref_kernel=ref_kernel,
                   adv_kernel=lambda l, s: np.exp(etas[l] * (1.0 - np.asarray(s, float))), dw=dw, d2w=d2w)


def example_d1() -> Economy:
    """Example D.1: closed-form coinsurance economy with a reference law equal to the adverse law on {U > 1/2} (exp_7)."""
    w, dw, d2w = dist.exp_concave(2.0)
    m0c = cf.M0_D1
    e = np.e

    def ref_cum(l, s):  # int_{1-s}^1 a_{C0}: e^p for p>1/2, M_0 for p<=1/2
        s = np.asarray(s, float)
        return np.where(s <= 0.5, e - np.exp(1.0 - s), (e - np.exp(0.5)) + m0c * (s - 0.5))

    def ref_kernel(l, p):
        p = np.asarray(p, float)
        return np.where(p > 0.5, np.exp(p), m0c)

    return Economy("example_d1", C.EXD1_VARPI, cf.loading_d1(), 0.0, np.array([1.0]), np.array([1.0]), 0.0,
                   lambda s: 4.0 * (1.0 - np.asarray(s, float)), w, ref_cum,
                   lambda l, s: e - np.exp(1.0 - np.asarray(s, float)),
                   ref_kernel=ref_kernel, adv_kernel=lambda l, s: np.exp(1.0 - np.asarray(s, float)), dw=dw, d2w=d2w)


def example_d2() -> Economy:
    """Example D.2: DARA economy with a pricing distortion built from the utility, m0 = 0, theta = 0 (exp_8)."""
    etas = np.array([1.0, 2.0])
    w_big = cf.w_big_d2

    def w(s):
        return 1.0 - w_big(1.0 - np.asarray(s, float))

    def dw(s):
        return cf.m_d2((1.0 - np.asarray(s, float)) / 2.0) / cf.z0_d2()

    pi0 = cf.pi0_d2()
    ind_const = np.sinh(etas) / etas  # E[e^{-eta Y}], Y ~ U[-1,1]
    return Economy("example_d2", 1.0 + pi0, 0.0, 0.0, etas, np.array([1.0, 1.0]), 1.0,
                   lambda s: 1.0 - np.asarray(s, float), w, _const_ref(ind_const),
                   lambda l, s: np.exp(etas[l]) * (1.0 - np.exp(-2.0 * etas[l] * np.asarray(s, float))) / (2.0 * etas[l]),
                   ref_kernel=lambda l, p: np.full_like(np.asarray(p, float), ind_const[l]),
                   adv_kernel=lambda l, s: np.exp(-etas[l] * (2.0 * np.asarray(s, float) - 1.0)), dw=dw,
                   extra={"pi0": pi0})


def example_d4(distortion: str = "wang", dara_wealth: float | None = None, tau_y: float = C.EXD4_TAU_Y) -> Economy:
    """Appendix D.4 baseline: m0 = 0.10, scaled Beta loss, uniform-type secondary claim (exp_10).

    ``distortion`` in {'identity', 'quadratic', 'exponential', 'wang'}; ``dara_wealth`` None selects CARA.
    """
    if distortion == "identity":
        w, dw, d2w = dist.identity()
    elif distortion == "quadratic":
        w, dw, d2w = dist.quad_concave(C.EXD4_QUAD_COEF)
    elif distortion == "exponential":
        w, dw, d2w = dist.exp_concave(C.EXD4_EXP_COEF)
    elif distortion == "wang":
        w, dw, d2w = dist.wang(C.EXD4_WANG_A, C.EXD4_WANG_B)
    else:
        raise ValueError(distortion)
    if dara_wealth is None:
        etas, bs, w_ref, varpi = np.array([C.EXD4_CARA_ETA]), np.array([1.0]), 0.0, 1.0
    else:
        a, e1, e2, w_ref = C.EXD4_DARA
        etas, bs, varpi = np.array([e1, e2]), np.array([a, 1.0 - a]), dara_wealth
    mu = C.EXD4_MU_Y
    m0 = C.EXD4_M0
    # secondary claim Y = mu + tau (2V - 1): e^{-eta Q_v(v)} = e^{-eta mu} e^{-eta tau (2v - 1)}
    cum = lambda l, s: (np.exp(-etas[l] * mu) * np.exp(etas[l] * tau_y)
                        * (1.0 - np.exp(-2.0 * etas[l] * tau_y * np.asarray(s, float))) / (2.0 * etas[l] * tau_y))
    consts = np.array([float(cum(l, np.array([1.0]))[0]) for l in range(len(etas))])
    return Economy(f"example_d4_{distortion}", varpi, C.EXD4_THETA, m0, etas, bs, w_ref,
                   lambda s: C.EXD4_X_SCALE * (1.0 - (np.asarray(s, float) / (1.0 - m0)) ** (1.0 / 3.0)), w,
                   _const_ref(consts), cum, ref_kernel=lambda l, p: np.full_like(np.asarray(p, float), consts[l]),
                   adv_kernel=lambda l, s: np.exp(-etas[l] * (mu + tau_y * (2.0 * np.asarray(s, float) - 1.0))),
                   dw=dw, d2w=d2w)


def example_d3(c: float) -> Economy:
    """Example D.3: Prelec pricing and the parametric secondary-quantile family Q_{v,c} (exp_11)."""
    alpha, t0, eta = C.EXD3_ALPHA, C.EXD3_T0, C.EXD3_ETA
    assert alpha == 0.5, "closed-form tail integral below is for alpha = 1/2"
    w, dw, d2w = dist.prelec(alpha, C.EXD3_BETA)

    def tail_h(l, s):  # H(s) = e^{t0} int_{tau(s)}^inf e^{-c tau^alpha} dtau, alpha = 1/2 closed form
        s = np.asarray(s, float)
        y = np.sqrt(np.log(1.0 / np.maximum(s, 1e-300)) + t0)
        out = np.exp(t0) * 2.0 * np.exp(-c * y) * (c * y + 1.0) / c ** 2
        return np.where(s <= 0, 0.0, out)

    const = np.array([float(tail_h(0, np.array([1.0]))[0])])
    return Economy(f"example_d3_c{c}", C.EXD3_VARPI, C.EXD3_THETA, 0.0, np.array([eta]), np.array([1.0]), 0.0,
                   lambda s: C.EXD3_X_BAR * (1.0 - np.asarray(s, float) ** 0.25), w, _const_ref(const), tail_h,
                   ref_kernel=lambda l, p: np.full_like(np.asarray(p, float), const[l]),
                   adv_kernel=lambda l, s: np.exp((np.log(1.0 / np.asarray(s, float)) + t0)
                                                  - c * (np.log(1.0 / np.asarray(s, float)) + t0) ** alpha),
                   dw=dw, d2w=d2w)


def section7_smooth() -> rdu.RduInstance:
    """CARA instance for Section 7 (exp_9): X ~ U[0, X_MAX], Y ~ U[-1, 0], concave exponential distortion, C0 = independence."""
    w, dw, d2w = dist.exp_concave(C.EX9_W_EXP_COEF)
    m = float(np.e - 1.0)  # E[e^{-Y}] = int_0^1 e^v dv
    return rdu.RduInstance(
        eta=C.EX9_ETA, theta=C.EX9_THETA_SMOOTH, m0=0.0,
        q_x=lambda p: C.EX9_X_MAX * np.asarray(p, float), dq_x=lambda p: np.full_like(np.asarray(p, float), C.EX9_X_MAX),
        w=w, dw=dw, d2w=d2w,
        a_ref=lambda p: np.full_like(np.asarray(p, float), m), a_adv=lambda p: np.exp(np.asarray(p, float)),
        a_ref_cum=lambda p: m * np.asarray(p, float), a_adv_cum=lambda p: np.expm1(np.asarray(p, float)),
        z_quantile=lambda u: np.exp(np.asarray(u, float)), m_eta=m, z_support=(1.0, float(np.e)))


def section7_atom() -> rdu.RduInstance:
    """CARA instance with a no-loss atom (exp_9): Example 4.1 primitives (m0 = 1/2, two-point Y = -+log 2, expected-value pricing)."""
    w, dw, d2w = dist.identity()
    lo = lambda p: np.asarray(p, float) < 0.5
    return rdu.RduInstance(
        eta=1.0, theta=C.EX9_THETA_ATOM, m0=0.5,
        q_x=lambda p: np.maximum(2.0 * np.asarray(p, float) - 1.0, 0.0),
        dq_x=lambda p: np.where(lo(p), 0.0, 2.0), w=w, dw=dw, d2w=d2w,
        a_ref=lambda p: np.full_like(np.asarray(p, float), 1.25), a_adv=lambda p: np.where(lo(p), 0.5, 2.0),
        a_ref_cum=lambda p: 1.25 * np.asarray(p, float),
        a_adv_cum=lambda p: np.where(lo(p), 0.5 * np.asarray(p, float), 0.25 + 2.0 * (np.asarray(p, float) - 0.5)),
        z_quantile=lambda u: np.where(np.asarray(u, float) < 0.5, 0.5, 2.0), m_eta=1.25, z_support=(0.5, 2.0))
