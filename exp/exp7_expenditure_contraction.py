"""exp_7: expenditure contraction with a constant coinsurance rate (Example D.1, Figure 7).

Closed form I_eps(x) = (3/4)(x - 4 r(eps))^+ against an independent discrete solve.
Run: python -m exp.exp7_expenditure_contraction
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import example_d1
from src import closed_forms as cf
from src import config as C
from src.evaluate import solve_economy
from src.model import Economy, make_grid
from src.reporting import save_figure, save_metrics, save_table

X_BAR = 4.0  # Q_X(p) = 4p
COINS = 0.75  # constant coinsurance rate I' = 1 + gamma/(eta q) = 1 - 1/4


def indemnity_closed_form(x: np.ndarray, eps: float) -> np.ndarray:
    """I_eps(x) = (3/4)(x - 4 r(eps))^+."""
    return COINS * np.maximum(np.asarray(x, float) - X_BAR * cf.root_d1(eps), 0.0)


def retention_closed_form(p: np.ndarray, eps: float) -> np.ndarray:
    """K_eps(p) = 4p for p <= r, 3r + p for p > r (retention in quantile form)."""
    r = cf.root_d1(eps)
    p = np.asarray(p, float)
    return np.where(p <= r, X_BAR * p, 3.0 * r + p)


def kernel_eps(econ: Economy, eps: float, p: np.ndarray) -> np.ndarray:
    """CARA kernel a_eps(p) = (1-eps) a_C0(p) + eps e^{-Q_v(1-p)}."""
    p = np.asarray(p, float)
    return (1.0 - eps) * econ.ref_kernel(0, p) + eps * econ.adv_kernel(0, 1.0 - p)


def gamma_eps(econ: Economy, eps: float, p: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Net hedging gradient a'_eps/a_eps - W''/W' with W'(p) = w'(1-p), W''(p) = -w''(1-p)."""
    p = np.asarray(p, float)
    da = (kernel_eps(econ, eps, p + h) - kernel_eps(econ, eps, p - h)) / (2.0 * h)
    return da / kernel_eps(econ, eps, p) + econ.d2w(1.0 - p) / econ.dw(1.0 - p)


def optimality_check(econ: Economy, eps: float, n_p: int) -> dict:
    """Check m~ = lambda~ W' on [r,1] (equality), m~ < lambda~ W' below r, and lambda~ = (1+theta) int m~ (Psi = 1/(1+theta))."""
    r = cf.root_d1(eps)
    p = np.linspace(0.0, 1.0, n_p)
    m_t = kernel_eps(econ, eps, p) * np.exp(retention_closed_form(p, eps))
    w1 = econ.dw(1.0 - p)
    lam = float(m_t[-1] / w1[-1])
    dp = p[1] - p[0]
    total = float(np.sum(0.5 * (m_t[1:] + m_t[:-1])) * dp)
    ratio = m_t / (lam * w1)
    above = p > r
    gap = lam * (1.0 - np.concatenate([[0.0], np.cumsum(0.5 * (w1[1:] + w1[:-1]) * dp)])) - (total - np.concatenate(
        [[0.0], np.cumsum(0.5 * (m_t[1:] + m_t[:-1]) * dp)]))  # lambda (1 - W) - int_p^1 m~ = -Gamma(p) >= 0
    return {"eps": eps, "r": r, "lambda_tilde": lam, "psi_residual": abs(total / lam - 1.0 / (1.0 + econ.theta)),
            "max_equality_residual_above_r": float(np.max(np.abs(ratio[above] - 1.0))),
            "max_ratio_below_r": float(ratio[~above].max()), "min_neg_gamma_below_r": float(gap[~above].min()),
            "max_abs_gamma_above_r": float(np.max(np.abs(gap[above]))), "gamma_min_on_upper_half": float(gamma_eps(econ, eps, np.linspace(0.51, 0.99, 50)).min()),
            "gamma_max_on_upper_half": float(gamma_eps(econ, eps, np.linspace(0.51, 0.99, 50)).max())}


def numerical_solve(econ: Economy, eps: float, n: int) -> dict:
    """Discrete convex solve and fitted attachment point / coinsurance rate."""
    sol = solve_economy(econ, eps, make_grid(econ.m0, n))
    x, big_i = sol["x"], sol["I"]
    d_cf = X_BAR * cf.root_d1(eps)
    interior = (x[:-1] > d_cf + 0.1) & (x[1:] > d_cf + 0.1)
    cov = 1.0 - sol["slopes"]
    far = sol["disc"].x_mid > d_cf + 0.1
    fit = np.polyfit(x[x > d_cf + 0.1], big_i[x > d_cf + 0.1], 1)
    return {"sol": sol, "attach_fit": float(-fit[1] / fit[0]), "rate_fit": float(fit[0]),
            "max_dev_I": float(np.max(np.abs(big_i - indemnity_closed_form(x, eps)))),
            "max_dev_coverage_interior": float(np.max(np.abs(cov[far] - COINS))) if interior.any() else float("nan"),
            "max_cov_below_attach": float(cov[sol["disc"].x_mid < d_cf - 0.1].max())}


def run(n: int | None = None, n_p: int | None = None) -> dict:
    """Run the closed-form verification and the discrete cross-check; write tables, figure and metrics."""
    n = C.EXD1_N_CELLS if n is None else n
    n_p = C.EXD1_P_GRID if n_p is None else n_p
    econ = example_d1()
    paper = C.EXD1_PAPER
    rows, ind_rows, kkt_rows, num = [], [], [], {}
    for eps in C.EXD1_EPS:
        r = cf.root_d1(eps)
        pi = cf.expenditure_d1(r, econ.theta)
        nm = numerical_solve(econ, eps, n)
        num[eps] = nm
        rows.append({"eps": eps, "r": r, "attachment_4r": 4 * r, "expenditure": pi, "exposure": cf.exposure_d1(eps, C.EXD1_VARPI),
                     "attachment_numeric_fit": nm["attach_fit"], "coinsurance_rate_numeric": nm["rate_fit"],
                     "premium_numeric": nm["sol"]["pi"], "max_dev_I_vs_closed_form": nm["max_dev_I"],
                     "max_dev_coverage_interior": nm["max_dev_coverage_interior"], "max_coverage_below_attachment": nm["max_cov_below_attach"],
                     "cs_residual": nm["sol"]["residual"]})
        kkt_rows.append(optimality_check(econ, eps, n_p))
        for x in C.EXD1_X_TABLE:
            ind_rows.append({"eps": eps, "x": x, "I_closed_form": float(indemnity_closed_form(x, eps)),
                             "I_numeric": float(np.interp(x, nm["sol"]["x"], nm["sol"]["I"]))})
    summ, kkt, ind = pd.DataFrame(rows), pd.DataFrame(kkt_rows), pd.DataFrame(ind_rows)
    save_table(summ, "exp7_summary")
    save_table(kkt, "exp7_optimality_checks")
    save_table(ind, "exp7_indemnity_table")
    eps_fine = np.linspace(0.0, 1.0, 21)
    path = pd.DataFrame({"eps": eps_fine, "attachment_4r": [4 * cf.root_d1(e) for e in eps_fine],
                         "expenditure": [cf.expenditure_d1(cf.root_d1(e), econ.theta) for e in eps_fine],
                         "exposure": [cf.exposure_d1(e, C.EXD1_VARPI) for e in eps_fine]})
    save_table(path, "exp7_contraction_path")
    save_figure(_figure(econ, num, path), "exp7_figure7")

    i25 = tuple(float(indemnity_closed_form(2.5, e)) for e in C.EXD1_EPS)
    i4 = tuple(float(indemnity_closed_form(4.0, e)) for e in C.EXD1_EPS)
    metrics = {
        "n_cells": n, "theta": econ.theta, "theta_paper": 0.1418,
        "r_at_eps0": cf.root_d1(0.0), "attachment_eps0_to_eps1": (float(summ.attachment_4r.iloc[0]), float(summ.attachment_4r.iloc[-1])),
        "attachment_paper": paper["attach"],
        "expenditure_eps0_to_eps1": (float(summ.expenditure.iloc[0]), float(summ.expenditure.iloc[-1])), "expenditure_paper": paper["expenditure"],
        "exposure_eps0_to_eps1": (float(summ.exposure.iloc[0]), float(summ.exposure.iloc[-1])), "exposure_paper": paper["exposure"],
        "I_at_2.5_computed_eps_0_0.5_1": i25, "I_at_2.5_paper": paper["I_2.5"],
        "I_at_4_computed_eps_0_0.5_1": i4, "I_at_4_paper": paper["I_4"],
        "attachment_increasing": bool(np.all(np.diff(path.attachment_4r) > 0)), "expenditure_decreasing": bool(np.all(np.diff(path.expenditure) < 0)),
        "exposure_decreasing": bool(np.all(np.diff(path.exposure) < 0)),
        "max_dev_I_numeric_vs_closed_form": float(summ.max_dev_I_vs_closed_form.max()),
        "max_attachment_gap_numeric_fit": float((summ.attachment_numeric_fit - summ.attachment_4r).abs().max()),
        "max_premium_gap": float((summ.premium_numeric - summ.expenditure).abs().max()),
        "max_psi_residual": float(kkt.psi_residual.max()), "max_equality_residual_above_r": float(kkt.max_equality_residual_above_r.max()),
        "max_ratio_below_r": float(kkt.max_ratio_below_r.max()), "min_neg_gamma_below_r": float(kkt.min_neg_gamma_below_r.min()),
        "gamma_on_upper_half_range": (float(kkt.gamma_min_on_upper_half.min()), float(kkt.gamma_max_on_upper_half.max())),
        "max_cs_residual": float(summ.cs_residual.max()),
    }
    save_metrics(metrics, "exp7_metrics")
    return metrics


def _figure(econ: Economy, num: dict, path: pd.DataFrame):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.linspace(0.0, X_BAR, 400)
    for (eps, nm), c in zip(num.items(), ("tab:blue", "tab:orange", "tab:green")):
        ax[1].plot(x, indemnity_closed_form(x, eps), c=c, label=f"closed form $\\epsilon={eps}$")
        sol = nm["sol"]
        ax[1].plot(sol["x"][::100], sol["I"][::100], "o", c=c, ms=4, mfc="none")
    ax[1].plot([], [], "ko", mfc="none", label="discrete solver")
    ax[1].set(xlabel="loss $x$", ylabel="indemnity $I_\\epsilon(x)$", title="(b) indemnity schedules")
    ax[1].legend()
    ax[0].plot(path.eps, path.attachment_4r, "b-", label="attachment $4r(\\epsilon)$")
    ax[0].set(xlabel="$\\epsilon$", ylabel="attachment", title="(a) attachment and expenditure")
    t = ax[0].twinx()
    t.plot(path.eps, path.expenditure, "r-", label="expenditure $\\pi_\\epsilon$")
    t.set_ylabel("expenditure")
    ax[0].legend(loc="upper left")
    t.legend(loc="lower right")
    ax[2].plot(path.eps, path.exposure, "k-o", ms=3)
    ax[2].set(xlabel="$\\epsilon$", ylabel="$\\Delta(K_\\epsilon)$", title="(c) dependence exposure, $\\varpi=1$")
    fig.tight_layout()
    return fig


def main() -> None:
    """Entry point: python -m exp.exp7_expenditure_contraction."""
    for k, v in run().items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
