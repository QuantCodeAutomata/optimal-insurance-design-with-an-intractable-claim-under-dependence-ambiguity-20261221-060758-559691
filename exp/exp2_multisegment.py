"""exp_2: multi-segment optimal contracts under an inverse-S Gaussian distortion (Example 3.1, Figure 2).

Convex discrete solve (Appendix C), independent double-obstacle BVP (Corollary B.4, src/obstacle.py),
hedging-gradient region classification (Theorem 3.4) and the paper's reported numbers.
Run: python -m exp.exp2_multisegment
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

from data.generate_synthetic import example_3_1
from src import config as C
from src.evaluate import contract_premium, contract_value, retention_midpoints, solve_economy
from src.model import Economy, make_grid
from src.obstacle import retention_from_psi, solve_double_obstacle
from src.reporting import save_figure, save_metrics, save_table

REGIONS = ("retention", "coinsurance", "full")  # codes 0, 1, 2 of the marginal coverage 1 - K'/q


def kernel_and_dlog(econ: Economy, eps: float, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """a_eps(p) = (1-eps) E[e^{-eta Y}] + eps e^{-eta Q_v(1-p)} and its log-derivative a'_eps/a_eps (analytic)."""
    a_minus = econ.adv_kernel(0, 1.0 - p)
    a = (1.0 - eps) * econ.extra["M"][0] + eps * a_minus
    da = eps * a_minus * C.EX31_ETA * C.EX31_B_Y * expit(C.EX31_K_S * (p - C.EX31_P_STAR))
    return a, da / a


def hedging_gradient(econ: Economy, eps: float, p: np.ndarray) -> np.ndarray:
    """gamma_eps = a'_eps/a_eps - W''/W' with W'(p) = w'(1-p), W''(p) = -w''(1-p)."""
    return kernel_and_dlog(econ, eps, p)[1] + econ.d2w(1.0 - p) / econ.dw(1.0 - p)


def classify_gamma(gamma: np.ndarray, eta_q: float) -> np.ndarray:
    """Theorem 3.4 regions: gamma >= 0 full (2); -eta q < gamma < 0 coinsurance (1); gamma <= -eta q retention (0)."""
    return np.where(gamma >= 0.0, 2, np.where(gamma > -eta_q, 1, 0))


def classify_coverage(cov: np.ndarray, tol: float) -> np.ndarray:
    """Region code of a computed marginal coverage: <= tol retention, >= 1 - tol full, else coinsurance."""
    return np.where(cov <= tol, 0, np.where(cov >= 1.0 - tol, 2, 1))


def segments(x_edges: np.ndarray, code: np.ndarray, min_cells: int) -> list[tuple[int, float, float]]:
    """Run-length segments (code, x_start, x_end) of per-cell region codes; runs shorter than ``min_cells`` join the previous run."""
    runs: list[list] = []
    start = 0
    for i in range(1, len(code) + 1):
        if i == len(code) or code[i] != code[start]:
            runs.append([int(code[start]), start, i])
            start = i
    merged: list[list] = []
    for r in runs:
        if merged and (r[2] - r[1] < min_cells or merged[-1][0] == r[0]):
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    return [(c, float(x_edges[a]), float(x_edges[b])) for c, a, b in merged]


def solve_bvp(econ: Economy, eps: float, n: int) -> dict:
    """Independent solution of the double-obstacle BVP; returns p, psi, retention K and diagnostics."""
    p = np.linspace(0.0, 1.0, n + 1)
    a, alpha = kernel_and_dlog(econ, eps, p)
    w_obs = 1.0 - econ.w(1.0 - p)
    eta_q = C.EX31_ETA * C.EX31_X_BAR
    psi_left = econ.theta / (1.0 + econ.theta)
    psi, info = solve_double_obstacle(p, alpha, w_obs, eta_q, psi_left, 1.0, *C.EX31_OBSTACLE_DELTA)
    return {"p": p, "psi": psi, "K": retention_from_psi(p, psi, a, C.EX31_ETA), "W": w_obs, "info": info}


def analyse(econ: Economy, eps: float, n_cells: int, n_bvp: int) -> dict:
    """Convex solve + BVP + region analysis for one radius."""
    sol = solve_economy(econ, eps, make_grid(econ.m0, n_cells))
    d = sol["disc"]
    eta_q = C.EX31_ETA * C.EX31_X_BAR
    cov = 1.0 - sol["slopes"]
    p_mid = d.x_mid / C.EX31_X_BAR
    gamma = hedging_gradient(econ, eps, p_mid)
    analytic = np.clip(1.0 + gamma / eta_q, 0.0, 1.0)
    code = classify_coverage(cov, C.EX31_COV_TOL)
    bvp = solve_bvp(econ, eps, n_bvp)
    k_cvx_on_bvp = np.interp(bvp["p"] * C.EX31_X_BAR, d.x, sol["K"])
    k_bvp_mid = retention_midpoints(d, bvp["p"] * C.EX31_X_BAR, bvp["K"])
    return {"eps": eps, "sol": sol, "cov": cov, "gamma": gamma, "analytic_cov": analytic, "code": code, "bvp": bvp,
            "dev_K": float(np.max(np.abs(bvp["K"] - k_cvx_on_bvp))), "k_bvp_mid": k_bvp_mid,
            "gamma_code": classify_gamma(gamma, eta_q)}


def coinsurance_deviation(res: dict, margin: int = C.EX31_EDGE_MARGIN_CELLS) -> dict:
    """Max / mean |computed coverage - (1 + gamma/(eta q))| on coinsurance cells, excluding ``margin`` cells next to a regime change."""
    code, cov, ana = res["code"], res["cov"], res["analytic_cov"]
    inner = code == 1
    change = np.flatnonzero(np.diff(code) != 0)
    for k in change:
        inner[max(k - margin + 1, 0): k + margin + 1] = False
    n_in = int(inner.sum())
    dev = np.abs(cov - ana)
    return {"n_coinsurance_cells": int((code == 1).sum()), "n_interior_cells": n_in,
            "max_abs_dev_interior": float(dev[inner].max()) if n_in else float("nan"),
            "mean_abs_dev_interior": float(dev[inner].mean()) if n_in else float("nan"),
            "max_abs_dev_all_coinsurance": float(dev[code == 1].max()) if (code == 1).any() else float("nan")}


def build_tables(results: list[dict], econ: Economy) -> dict[str, pd.DataFrame]:
    """Aggregate tables: premiums/diagnostics, indemnity-vs-x, region boundaries."""
    prem, ind, reg = [], [], []
    for res, paper_pi in zip(results, C.EX31_PAPER_PREMIUM):
        sol, d, eps = res["sol"], res["sol"]["disc"], res["eps"]
        pi_bvp = contract_premium(d, res["k_bvp_mid"])
        f_cvx = contract_value(d, retention_midpoints(d, sol["x"], sol["K"]))
        f_bvp = contract_value(d, res["k_bvp_mid"])
        dev = coinsurance_deviation(res)
        prem.append({"eps": eps, "premium_convex": sol["pi"], "premium_bvp": pi_bvp, "premium_paper": paper_pi,
                     "cs_residual": sol["residual"], "newton_iterations": sol["iterations"],
                     "max_dev_K_bvp_vs_convex": res["dev_K"], "max_dev_I_bvp_vs_convex": res["dev_K"],
                     "F_convex": f_cvx, "F_bvp": f_bvp, "F_bvp_minus_F_convex": f_bvp - f_cvx,
                     "bvp_minmax_residual": res["bvp"]["info"]["minmax_residual"], "bvp_newton": res["bvp"]["info"]["newton_iterations"],
                     "cov_max_dev_vs_gamma_rate_interior": dev["max_abs_dev_interior"], "cov_mean_dev_vs_gamma_rate_interior": dev["mean_abs_dev_interior"],
                     "n_coinsurance_cells": dev["n_coinsurance_cells"]})
        cov_mid, x_mid = res["cov"], d.x_mid
        for x in C.EX31_X_TABLE:
            ind.append({"eps": eps, "x": x, "I_convex": float(np.interp(x, sol["x"], sol["I"])),
                        "I_bvp": float(np.interp(x, res["bvp"]["p"] * C.EX31_X_BAR, res["bvp"]["p"] * C.EX31_X_BAR - res["bvp"]["K"])),
                        "marginal_coverage_convex": float(np.interp(x, x_mid, cov_mid)),
                        "coverage_gamma_rate": float(np.interp(x, x_mid, res["analytic_cov"]))})
        for kind, code in (("computed_coverage", res["code"]), ("gamma_classification", res["gamma_code"])):
            for c, x0, x1 in segments(d.x, code, C.EX31_MIN_SEG_CELLS):
                reg.append({"eps": eps, "source": kind, "region": REGIONS[c], "x_start": x0, "x_end": x1})
    return {"premiums": pd.DataFrame(prem), "indemnity_table": pd.DataFrame(ind), "regions": pd.DataFrame(reg)}


def make_figure(results: list[dict]):
    """Figure 2 analogue: one panel per eps with indemnity (solid convex, dashed BVP) and marginal coverage."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, res in zip(axes.ravel(), results):
        sol, d, bvp = res["sol"], res["sol"]["disc"], res["bvp"]
        xb = bvp["p"] * C.EX31_X_BAR
        ax.plot(sol["x"], sol["I"], "b-", label="indemnity (convex)")
        ax.plot(xb[::40], (xb - bvp["K"])[::40], "c--", label="indemnity (double-obstacle BVP)")
        ax.set(xlabel="loss $x$", ylabel="indemnity $I(x)$", title=f"$\\epsilon={res['eps']}$, $\\pi={sol['pi']:.3f}$")
        tw = ax.twinx()
        tw.plot(d.x_mid, res["cov"], "r-", lw=1, label="marginal coverage $I'$ (convex)")
        coin = res["code"] == 1
        tw.plot(d.x_mid[coin], res["analytic_cov"][coin], "k.", ms=2, label="$1+\\gamma/(\\eta q)$ on coinsurance cells")
        tw.set(ylabel="marginal coverage", ylim=(-0.05, 1.05))
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = tw.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    fig.tight_layout()
    return fig


def run(n_cells: int | None = None, n_bvp: int | None = None) -> dict:
    """Run all parts for eps in config; write tables, figure and metrics; return the metrics."""
    n_cells = C.EX31_N_CELLS if n_cells is None else n_cells
    n_bvp = C.EX31_OBSTACLE_N if n_bvp is None else n_bvp
    econ = example_3_1()
    results = [analyse(econ, eps, n_cells, n_bvp) for eps in C.EX31_EPS]
    tabs = build_tables(results, econ)
    for name, df in tabs.items():
        save_table(df, f"exp2_{name}")
    save_figure(make_figure(results), "exp2_figure2")
    prem, ind = tabs["premiums"], tabs["indemnity_table"]
    i08 = ind[ind.eps == 0.8].set_index("x")
    paper = C.EX31_PAPER_EPS08
    metrics = {
        "n_cells": n_cells, "n_bvp_points": n_bvp,
        "premium_computed": [float(v) for v in prem.premium_convex], "premium_paper": C.EX31_PAPER_PREMIUM,
        "premium_max_abs_gap_vs_paper": float((prem.premium_convex - prem.premium_paper).abs().max()),
        "eps08_computed": {"I(1)": float(i08.I_convex[1.0]), "I(1.5)": float(i08.I_convex[1.5]), "I(2)": float(i08.I_convex[2.0]),
                           "I(2.5)": float(i08.I_convex[2.5]), "cov(1)": float(i08.marginal_coverage_convex[1.0]),
                           "cov(1.5)": float(i08.marginal_coverage_convex[1.5])},
        "eps08_paper": paper,
        "eps0_constant_indemnity": float(ind[(ind.eps == 0.0) & (ind.x >= 1.0)].I_convex.mean()),
        "max_cs_residual": float(prem.cs_residual.max()),
        "bvp_max_dev_K_vs_convex": [float(v) for v in prem.max_dev_K_bvp_vs_convex],
        "bvp_max_premium_gap": float((prem.premium_bvp - prem.premium_convex).abs().max()),
        "bvp_F_gap_bvp_minus_convex": [float(v) for v in prem.F_bvp_minus_F_convex],
        "bvp_minmax_residual": [float(v) for v in prem.bvp_minmax_residual],
        "coinsurance_rate_max_dev_interior": [float(v) for v in prem.cov_max_dev_vs_gamma_rate_interior],
        "coinsurance_rate_mean_dev_interior": [float(v) for v in prem.cov_mean_dev_vs_gamma_rate_interior],
        "eps1_region_sequence": [r.region for r in tabs["regions"].query("eps == 1.0 and source == 'computed_coverage'").itertuples()],
    }
    save_metrics(metrics, "exp2_metrics")
    return metrics


def main() -> None:
    """Entry point: python -m exp.exp2_multisegment."""
    for k, v in run().items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
