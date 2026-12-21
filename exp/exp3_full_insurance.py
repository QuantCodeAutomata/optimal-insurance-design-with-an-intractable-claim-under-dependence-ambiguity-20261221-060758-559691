"""exp_3: full-insurance threshold and deductible dynamics (Example 4.1, Theorem 4.1, Figure 3).

Run: python -m exp.exp3_full_insurance
"""
from __future__ import annotations

import dataclasses

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad

from data.generate_synthetic import example_4_1
from src import closed_forms as cf
from src import config as C
from src.evaluate import certainty_equivalent, contract_value, solve_economy
from src.model import Economy, build_disc, make_grid
from src.reporting import save_figure, save_metrics, save_table

EPS_FULL = 1.0 / 3.0  # Theorem 4.1 threshold of Example 4.1 (closed form 1 + 3 eps/5 = 6/5)


def kernel_eps(econ: Economy, eps: float, p: float) -> float:
    """a_eps(p) = (1-eps) a_C0(p) + eps a_-(p) of the CARA kernel (eta = 1), a_-(p) = e^{-Q_v(1-p)}."""
    return (1.0 - eps) * float(econ.ref_kernel(0, np.array([p]))[0]) + eps * float(econ.adv_kernel(0, np.array([1.0 - p]))[0])


def first_dollar_ratio(econ: Economy, eps: float) -> float:
    """E_{C*_eps}[u'(varpi - pi_bar + Y) | X > 0] / E_{C*_eps}[u'(varpi - pi_bar + Y)] by direct quadrature."""
    num = quad(lambda p: kernel_eps(econ, eps, p), econ.m0, 1.0, points=[0.5, 0.75], limit=200)[0] / (1.0 - econ.m0)
    den = quad(lambda p: kernel_eps(econ, eps, p), 0.0, 1.0, points=[0.5], limit=200)[0]
    return num / den


def full_insurance_premium(econ: Economy) -> float:
    """pi_bar = (1+theta) int Q_X W' dp (w(s) = s: W' = 1)."""
    return (1.0 + econ.theta) * quad(lambda p: float(econ.Q_s(np.array([1.0 - p]))[0]), econ.m0, 1.0)[0]


def solve_sweep(econ: Economy, eps_grid: list[float], n: int) -> pd.DataFrame:
    """Discrete convex solve at each eps: numerical deductible, premium and closed-form benchmarks."""
    rows = []
    grid = make_grid(econ.m0, n)
    for eps in eps_grid:
        sol = solve_economy(econ, eps, grid)
        k = sol["K"]
        slopes = sol["slopes"]
        d_num = float(k[-1])
        d_cf = cf.deductible_ex41(eps)
        rows.append({"eps": eps, "d_numeric": d_num, "d_closed_form": d_cf, "abs_err_d": abs(d_num - d_cf),
                     "premium_numeric": sol["pi"], "premium_closed_form": cf.expenditure_ex41(eps),
                     "max_slope_dev_from_deductible": float(np.max(np.abs(slopes - np.where(sol["disc"].x_mid < d_cf, 1.0, 0.0)))),
                     "cs_residual": sol["residual"], "full_insurance_numeric": bool(d_num < C.EX41_FULL_TOL),
                     "full_insurance_theory": bool(eps >= EPS_FULL - 1e-12)})
    return pd.DataFrame(rows)


def indemnity_table(econ: Economy, n: int) -> pd.DataFrame:
    """Numerical indemnity I_eps(x) on the coarse loss grid next to the closed form min-deductible and the paper table."""
    grid = make_grid(econ.m0, n)
    rows = []
    for eps, paper in C.EX41_PAPER_INDEMNITY.items():
        sol = solve_economy(econ, eps, grid)
        x_cond = (sol["x"])  # losses given X > 0 sit on the nodes x = Q_X(p)
        d = cf.deductible_ex41(eps)
        for x, ip in zip(C.EX41_X_TABLE, paper):
            rows.append({"eps": eps, "x": x, "I_numeric": float(np.interp(x, x_cond, sol["I"])), "I_closed_form": max(x - d, 0.0),
                         "I_paper_table": ip})
    return pd.DataFrame(rows)


def threshold_table(econ: Economy, eps_grid: list[float]) -> pd.DataFrame:
    """First-dollar ratio 1 + 3 eps/5 against the loading 1 + theta (Theorem 4.1 test at p = 1/2)."""
    rows = [{"eps": e, "ratio_quadrature": first_dollar_ratio(econ, e), "ratio_closed_form": 1.0 + 0.6 * e,
             "one_plus_theta": 1.0 + econ.theta, "full_insurance_iff": bool(first_dollar_ratio(econ, e) >= 1.0 + econ.theta - 1e-12)}
            for e in eps_grid]
    return pd.DataFrame(rows)


def counterfactual_econ(econ: Economy) -> Economy:
    """Same primitives with no zero-loss atom: X ~ Unif[0,1], Q_X(p) = p."""
    return dataclasses.replace(econ, name="example_4_1_m0_0", m0=0.0, Q_s=lambda s: 1.0 - np.asarray(s, float))


def ce_pair(d: float, econ: Economy, n: int) -> tuple[float, float, float]:
    """(CE under C0, CE under C^-, premium) of the straight deductible K^d(x) = min(x, d) at wealth varpi."""
    grid = make_grid(econ.m0, n, extra_breaks=((1.0 - d) / 2.0,) if 0.0 < d < 1.0 else ())
    out = []
    for eps in (0.0, 1.0):
        disc = build_disc(econ, grid, eps)
        k_mid = np.minimum(disc.x_mid, d)
        out.append(certainty_equivalent(econ, contract_value(disc, k_mid)))
    return out[0], out[1], 0.3 * (1.0 - d) ** 2


def pareto_tables(econ: Economy, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CE pairs of the deductible family d in [0, d_max] and of the optimal deductibles d_eps, eps in [0, 1/3]."""
    ds = np.linspace(0.0, C.EX41_PARETO_D_MAX, C.EX41_D_GRID)
    fam = pd.DataFrame([dict(zip(("d", "ce_c0", "ce_adverse", "premium"), (d, *ce_pair(float(d), econ, n)))) for d in ds])
    fam["delta_exposure"] = fam.ce_c0 - fam.ce_adverse
    eps_path = np.linspace(0.0, EPS_FULL, 61)
    rows = []
    for e in eps_path:
        d = cf.deductible_ex41(float(e))
        c0, adv, pi = ce_pair(d, econ, n)
        rows.append({"eps": e, "d_eps": d, "ce_c0": c0, "ce_adverse": adv, "premium": pi})
    return fam, pd.DataFrame(rows)


def _figure(sweep: pd.DataFrame, thr: pd.DataFrame, fam: pd.DataFrame, path: pd.DataFrame, cfct: pd.DataFrame):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    e = np.linspace(0, 1, 201)
    ax[0, 0].plot(e, [cf.deductible_ex41(x) for x in e], "k-", label="closed form $d_\\epsilon$")
    ax[0, 0].plot(sweep.eps, sweep.d_numeric, "ro", ms=5, label="discrete solver")
    ax[0, 0].axvline(EPS_FULL, ls=":", c="gray")
    ax[0, 0].set(xlabel="$\\epsilon$", ylabel="deductible $d_\\epsilon$", title="(a) deductible path")
    ax[0, 0].legend()
    ax[0, 1].plot(thr.eps, thr.ratio_quadrature, "bo-", label="first-dollar ratio $1+3\\epsilon/5$")
    ax[0, 1].axhline(1.2, c="r", ls="--", label="$1+\\theta$")
    ax[0, 1].axvline(EPS_FULL, ls=":", c="gray")
    ax[0, 1].set(xlabel="$\\epsilon$", title="(b) Theorem 4.1 test at $p=1/2$")
    ax[0, 1].legend()
    ax[1, 0].plot(cfct.eps, cfct.retention_numeric, "go-", label="$m_0=0$: retention $K(\\bar x)$")
    ax[1, 0].plot(sweep.eps, sweep.d_numeric, "rs--", label="$m_0=1/2$: deductible")
    ax[1, 0].set(xlabel="$\\epsilon$", ylabel="retention at $x=1$", title="(c) counterfactual without zero-loss atom")
    ax[1, 0].legend()
    ax[1, 1].plot(fam.ce_c0, fam.ce_adverse, "k.-", label="deductibles $d\\in[0,1]$")
    ax[1, 1].plot(path.ce_c0, path.ce_adverse, "r-", lw=3, label="optimal $d_\\epsilon$, $\\epsilon\\in[0,1/3]$")
    ax[1, 1].plot([0, 1], [0, 1], c="gray", ls=":")
    ax[1, 1].set(xlabel="CE under $C_0$", ylabel="CE under $C^-$", title="(d) Pareto frontier, $\\varpi=1$",
                 xlim=(0.395, 0.5), ylim=(0.395, 0.5))
    ax[1, 1].legend()
    fig.tight_layout()
    return fig


def run(n: int | None = None) -> dict:
    """Run all six parts, write tables/figure/metrics; return the metrics dictionary."""
    n = C.EX41_N_CELLS if n is None else n
    econ = example_4_1()
    sweep = solve_sweep(econ, C.EX41_EPS_GRID, n)
    thr = threshold_table(econ, [0.0, 0.1, 0.2, 0.3, EPS_FULL, 0.4, 0.5, 1.0])
    ce = counterfactual_econ(econ)
    cf_sweep = solve_sweep(ce, C.EX41_EPS_COUNTERFACTUAL, n)
    cfct = pd.DataFrame({"eps": cf_sweep.eps, "retention_numeric": cf_sweep.d_numeric,
                         "premium_numeric": cf_sweep.premium_numeric, "cs_residual": cf_sweep.cs_residual,
                         "full_insurance_numeric": cf_sweep.full_insurance_numeric,
                         "ratio_first_dollar": [first_dollar_ratio(ce, e) for e in cf_sweep.eps]})
    fam, path = pareto_tables(econ, n)
    ind = indemnity_table(econ, n)
    save_table(ind, "exp3_indemnity_table")
    save_table(sweep, "exp3_deductible_sweep")
    save_table(thr, "exp3_threshold")
    save_table(cfct, "exp3_counterfactual_m0_zero")
    save_table(fam, "exp3_pareto_deductible_family")
    save_table(path, "exp3_pareto_optimal_path")
    save_figure(_figure(sweep, thr, fam, path, cfct), "exp3_figure3")

    d_over = fam[(fam.d > 1.0 / 3.0 + 1e-9)]
    full_pt = path.iloc[-1]
    metrics = {
        "n_cells": n, "eps_full_theory": EPS_FULL,
        "eps_full_numeric_first_full": float(sweep[sweep.full_insurance_numeric].eps.min()),
        "full_insurance_numeric_matches_theory": bool((sweep.full_insurance_numeric == sweep.full_insurance_theory).all()),
        "max_abs_err_deductible": float(sweep.abs_err_d.max()),
        "max_abs_err_premium": float((sweep.premium_numeric - sweep.premium_closed_form).abs().max()),
        "max_cs_residual": float(sweep.cs_residual.max()),
        "ratio_at_eps_full": first_dollar_ratio(econ, EPS_FULL),
        "d_computed": {f"{e:.4g}": cf.deductible_ex41(e) for e in C.EX41_PAPER_D}, "d_paper": {f"{e:.4g}": v for e, v in C.EX41_PAPER_D.items()},
        "premium_eps0_computed": cf.expenditure_ex41(0.0), "premium_eps0_paper": 2.0 / 15.0,
        "premium_full_computed": cf.expenditure_ex41(EPS_FULL), "premium_full_paper": 0.3,
        "counterfactual_min_retention": float(cfct.retention_numeric.min()),
        "counterfactual_full_insurance_ever": bool(cfct.full_insurance_numeric.any()),
        "zero_exposure_deductibles": [float(d) for d in fam[fam.delta_exposure.abs() < 1e-9].d],
        "indemnity_max_abs_dev_vs_closed_form": float((ind.I_numeric - ind.I_closed_form).abs().max()),
        "indemnity_max_abs_dev_vs_paper_table": {f"{e:.3g}": float((g.I_numeric - g.I_paper_table).abs().max()) for e, g in ind.groupby("eps")},
        "frontier_paper_vs_computed": [{"ce_c0": a, "ce_adv_paper": b, "ce_adv_computed": float(np.interp(a, path.ce_c0[::-1], path.ce_adverse[::-1]))}
                                       for a, b in C.EX41_PAPER_FRONTIER],
        "ce_eps0_computed": (float(path.ce_c0.iloc[0]), float(path.ce_adverse.iloc[0])), "ce_eps0_paper_reading": C.EX41_PAPER_FRONTIER[-2],
        "ce_eps_full_computed": (float(full_pt.ce_c0), float(full_pt.ce_adverse)), "ce_eps_full_paper_reading": C.EX41_PAPER_FRONTIER[0],
        "ce_no_insurance_computed": (float(fam.ce_c0.iloc[-1]), float(fam.ce_adverse.iloc[-1])),
        "max_abs_delta_exposure_at_full": float(abs(full_pt.ce_c0 - full_pt.ce_adverse)),
        "ce_deductible_above_threshold_computed": {f"{r.d:.3g}": (float(r.ce_c0), float(r.ce_adverse)) for r in d_over.iloc[::10].itertuples()},
    }
    save_metrics(metrics, "exp3_metrics")
    return metrics


def main() -> None:
    """Entry point: python -m exp.exp3_full_insurance."""
    m = run()
    for k, v in m.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
