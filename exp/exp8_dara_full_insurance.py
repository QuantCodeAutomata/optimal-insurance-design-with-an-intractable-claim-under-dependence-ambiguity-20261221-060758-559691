"""exp_8: DARA transition from coinsurance to full insurance without a no-loss atom (Example D.2, Figure 8).

Run: python -m exp.exp8_dara_full_insurance
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad

from data.generate_synthetic import example_d2
from src import closed_forms as cf
from src import config as C
from src.evaluate import certainty_equivalent, contract_value, retention_midpoints, solve_economy
from src.model import Economy, build_disc, make_grid
from src.reporting import save_figure, save_metrics, save_table

EPS_FULL_PAPER = 0.42  # critical radius of Figure 8(b)
PI_PAPER = {0.0: 0.28, 0.1: 0.34, 0.2: 0.41, 0.3: 0.50, 0.4: 0.57}  # Figure 8 table (a), struck out in the caption
DELTA_PAPER = {0.0: 0.58, 0.1: 0.48, 0.2: 0.34, 0.3: 0.18, 0.4: 0.04}  # same table, exposure
I_AT_1_PAPER = {0.0: 0.50, 0.12: 0.71, 0.26: 0.86, "full": 1.0}  # Figure 8(c), I_eps(1)
COV_AT_0_PAPER = {0.0: 0.50, 0.12: 0.54, 0.26: 0.60, "full": 1.0}  # Figure 8(d), I'_eps(0)


def make_economy() -> Economy:
    """Example D.2 economy (u = -e^{-(w-1)} - e^{-2(w-1)}/2, i.e. mixture weights b = (1, 1))."""
    return example_d2()


def marginal_utility(econ: Economy, w: np.ndarray) -> np.ndarray:
    """u'(w) = sum_l b_l e^{-eta_l (w - w_ref)}."""
    w = np.asarray(w, float)
    return sum(b * np.exp(-e * (w - econ.w_ref)) for b, e in zip(econ.bs, econ.etas))


def absolute_risk_aversion(econ: Economy, w: np.ndarray) -> np.ndarray:
    """A_u(w) = -u''(w)/u'(w)."""
    w = np.asarray(w, float)
    num = sum(b * e * np.exp(-e * (w - econ.w_ref)) for b, e in zip(econ.bs, econ.etas))
    return num / marginal_utility(econ, w)


def m_quadrature(econ: Economy, k: float) -> float:
    """M(k) = E[u'(1 + Y - k)], Y ~ U[-1, 1], by adaptive quadrature."""
    return quad(lambda y: float(marginal_utility(econ, 1.0 + y - k)) / 2.0, -1.0, 1.0, epsabs=1e-13)[0]


def theorem41_profiles(econ: Economy, n_p: int) -> pd.DataFrame:
    """Theorem 4.1 objects on a rank grid: s_0, s_1, c and the critical radius.

    Z = u'(varpi - pibar + Y), pibar = 2 pi_0; s_j(p) = E_{C_j}[Z 1{U>p}]/E[Z] (j = 0 independence, 1 adverse
    pairing Y = Q_v(1-U) = 1 - 2U); c(p) = w(1-p).
    """
    p = np.linspace(0.0, 1.0, n_p)
    pibar = 2.0 * econ.extra["pi0"]
    z_of_y = lambda y: marginal_utility(econ, econ.varpi - pibar + y)
    ez = quad(lambda y: float(z_of_y(y)) / 2.0, -1.0, 1.0, epsabs=1e-13)[0]
    s0 = 1.0 - p
    s1 = np.array([quad(lambda u: float(z_of_y(1.0 - 2.0 * u)), pp, 1.0, epsabs=1e-13)[0] for pp in p]) / ez
    return pd.DataFrame({"p": p, "s0": s0, "s1": s1, "c": econ.w(1.0 - p)})


def critical_radius(prof: pd.DataFrame) -> float:
    """eps_full = sup_p [c - s_0]^+ / (s_1 - s_0) over the interior of (0, 1)."""
    inner = prof.iloc[1:-1]
    gap = (inner.c - inner.s0).clip(lower=0.0) / (inner.s1 - inner.s0)
    return float(gap.max())


def sign_pattern(prof: pd.DataFrame, eps_list: list[float]) -> pd.DataFrame:
    """Fraction of ranks with s_eps >= c and the minimum of s_eps - c on the interior (0, 1)."""
    inner = prof.iloc[1:-1]
    rows = []
    for e in eps_list:
        d = inner.s0 + e * (inner.s1 - inner.s0) - inner.c
        rows.append({"eps": e, "min_s_minus_c": float(d.min()), "frac_nonneg": float((d >= -1e-12).mean())})
    return pd.DataFrame(rows)


def condition_518(econ: Economy, n_p: int = 2001) -> dict:
    """Pointwise bounds behind (5.18): lhs = 2 A_u(1 - pi_0 + y(p)) > 2 and rhs = (1/2) Abar_u(1 - p/2) < 1.

    Abar_u(1-p/2) = -M'(k)/M(k)... i.e. d log M / dk at k = p/2 with the sign convention M' > 0.
    """
    p = np.linspace(0.0, 1.0, n_p)
    pi0 = econ.extra["pi0"]
    lhs = 2.0 * absolute_risk_aversion(econ, 1.0 - pi0 + (1.0 - 2.0 * p))
    k = p / 2.0
    dm = np.sinh(1.0) * np.exp(k) + np.sinh(2.0) * np.exp(2 * k)  # M'(k)
    rhs = 0.5 * dm / cf.m_d2(k)
    return {"lhs_min": float(lhs.min()), "rhs_max": float(rhs.max()), "lhs_gt_2": bool(lhs.min() > 2.0),
            "rhs_lt_1": bool(rhs.max() < 1.0), "log_derivative_min": float((lhs - rhs).min())}


def solve_sweep(econ: Economy, grid: np.ndarray, eps_list: list[float]) -> pd.DataFrame:
    """Optimal contracts and their exposure Delta(K) = F(K, C0) - F(K, C^-) for every radius."""
    d0, d1 = build_disc(econ, grid, 0.0), build_disc(econ, grid, 1.0)
    rows, sols = [], {}
    for e in eps_list:
        sol = solve_economy(econ, e, grid)
        sols[e] = sol
        km0 = retention_midpoints(d0, sol["x"], sol["K"])
        km1 = retention_midpoints(d1, sol["x"], sol["K"])
        f0, f1 = contract_value(d0, km0, sol["pi"]), contract_value(d1, km1, sol["pi"])
        cov = 1.0 - sol["slopes"]
        rows.append({"eps": e, "pi": sol["pi"], "I_at_x1": float(sol["I"][-1]),
                     "coverage_at_x0": float(0.5 * (cov[0] + cov[1])), "coverage_at_x05": float(cov[len(cov) // 2]),
                     "F_C0": f0, "F_Cminus": f1, "exposure_utility": f0 - f1,
                     "exposure_ce": certainty_equivalent(econ, f0) - certainty_equivalent(econ, f1),
                     "cs_residual": float(np.max(np.abs(sol["residual"]))),
                     "max_dev_from_half": float(np.max(np.abs(sol["I"] - 0.5 * sol["x"])))})
    df = pd.DataFrame(rows)
    df["exposure_rel"] = df.exposure_utility / df.exposure_utility.iloc[0]
    return df.set_index("eps", drop=False).rename_axis(None), sols


def make_figure(df: pd.DataFrame, prof: pd.DataFrame, sols: dict, eps_full: float) -> plt.Figure:
    """Four-panel static figure mirroring Figure 8."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    a = ax[0, 0]
    a.plot(df.eps, df.pi, "o-", label=r"$\pi_\epsilon$")
    b = a.twinx()
    b.plot(df.eps, df.exposure_rel, "s--", color="tab:red", label=r"$\Delta(K_\epsilon)/\Delta(K_0)$")
    a.set(xlabel=r"$\epsilon$", ylabel="expenditure", title="(a) expenditure and exposure")
    b.set_ylabel("relative exposure")
    a = ax[0, 1]
    for e in (0.0, 0.2, eps_full, 1.0):
        a.plot(prof.p, prof.s0 + e * (prof.s1 - prof.s0) - prof.c, label=rf"$\epsilon={e:.2f}$")
    a.axhline(0.0, color="k", lw=0.5)
    a.set(xlabel="p", ylabel=r"$s_\epsilon(p)-c(p)$", title="(b) full-insurance condition")
    a.legend()
    for col, idx in ((0, 0), (1, 1)):
        a = ax[1, col]
        for e, sol in ((e, sols[e]) for e in C.EXD2_EPS):
            if col == 0:
                a.plot(sol["x"], sol["I"], label=rf"$\epsilon={e:g}$")
            else:
                x = sol["x"]
                a.plot(0.5 * (x[1:] + x[:-1]), 0.5 * (1.0 - sol["slopes"] + np.r_[1.0 - sol["slopes"][1:], np.nan]),
                       label=rf"$\epsilon={e:g}$")
        a.set(xlabel="x", ylabel="I(x)" if col == 0 else "I'(x)",
              title="(c) indemnity" if col == 0 else "(d) marginal coverage")
    ax[1, 0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="coarse smoke run (400 cells)")
    args = ap.parse_args()
    t0 = time.time()
    econ = make_economy()
    n = 400 if args.quick else C.EXD2_N_CELLS
    grid = make_grid(0.0, n)
    ks = np.array([0.0, 0.25, 0.5])
    m_err = max(abs(m_quadrature(econ, k) - float(cf.m_d2(k))) for k in ks)
    prof = theorem41_profiles(econ, C.EXD2_P_GRID if not args.quick else 401)
    eps_full = critical_radius(prof)
    eps_all = sorted(set(C.EXD2_EPS) | set(C.EXD2_EPS_TABLE))
    df, sols = solve_sweep(econ, grid, eps_all)
    cond = condition_518(econ)
    k0 = sols[0.0]
    metrics = {
        "n_cells": n, "M_quadrature_max_abs_err": m_err, "pi0_closed_form": econ.extra["pi0"],
        "pi_eps0": float(df.pi.iloc[0]), "max_dev_I0_from_x_over_2": float(df.max_dev_from_half.iloc[0]),
        "cs_residual_eps0": float(k0["residual"]),
        "eps_full_computed": eps_full, "eps_full_paper": EPS_FULL_PAPER,
        "sign_pattern": sign_pattern(prof, [0.0, 0.2, eps_full, 1.0]).to_dict("records"),
        "pi_computed": dict(zip(map(float, df.eps), df.pi)), "pi_paper": PI_PAPER, "pi_locked_paper": 0.57,
        "delta_rel_computed": dict(zip(map(float, df.eps), df.exposure_rel)),
        "delta_paper": DELTA_PAPER,
        "I_at_x1_computed": dict(zip(map(float, df.eps), df.I_at_x1)), "I_at_x1_paper": {str(k): v for k, v in I_AT_1_PAPER.items()},
        "coverage_at_x0_computed": dict(zip(map(float, df.eps), df.coverage_at_x0)),
        "coverage_at_x0_paper": {str(k): v for k, v in COV_AT_0_PAPER.items()},
        "condition_518": cond,
        "I_dominates_I0": bool(all(np.all(s["I"] >= sols[0.0]["I"] - 1e-8) for s in sols.values())),
        "pi_nondecreasing": bool(np.all(np.diff(df.pi) >= -1e-9)),
        "runtime_s": time.time() - t0,
    }
    xs = np.linspace(0.0, 1.0, 11)
    ind = pd.DataFrame({"x": xs, **{f"I_eps{e:g}": np.interp(xs, s["x"], s["I"]) for e, s in sols.items()}})
    save_table(df.drop(columns=["max_dev_from_half"]), "exp8_contracts")
    save_table(ind, "exp8_indemnity")
    save_table(prof.iloc[:: max(1, len(prof) // 40)], "exp8_theorem41")
    save_metrics(metrics, "exp8_metrics")
    save_figure(make_figure(df, prof, sols, eps_full), "exp8_figure8")
    print(df[["eps", "pi", "I_at_x1", "coverage_at_x0", "exposure_utility", "exposure_ce", "exposure_rel"]].to_string())
    print(f"M err {m_err:.2e}, pi(K0)={metrics['pi_eps0']:.6f} vs pi0={metrics['pi0_closed_form']:.6f}, "
          f"max|I0-x/2|={metrics['max_dev_I0_from_x_over_2']:.2e}, eps_full={eps_full:.4f} (paper ~0.42)")
    print("condition (5.18):", cond, f"\nruntime {metrics['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
