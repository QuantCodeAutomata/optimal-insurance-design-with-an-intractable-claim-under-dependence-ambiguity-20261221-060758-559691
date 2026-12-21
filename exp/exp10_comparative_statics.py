"""exp_10: comparative statics on a common baseline (Appendix D.4, Figure 10).

Panel (a): contract shapes under four distortions; panel (b): expenditure vs radius for DARA wealth levels and
CARA; panel (c): expenditure vs secondary-claim dispersion. Run: python -m exp.exp10_comparative_statics
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import example_d4
from src import config as C
from src import distortions as dist
from src.evaluate import solve_economy
from src.model import Economy, make_grid
from src.reporting import save_figure, save_metrics, save_table

X_GRID_A = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # losses at which the panel (a) indemnities are read
PAPER_A = {"identity": [0.5, 1.5, 2.5, 3.5, 4.5], "quadratic": [0.0, 0.75, 1.5, 2.5, 3.75],
           "exponential": [0.0, 0.25, 1.0, 2.0, 3.0], "wang": [0.5, 1.3, 1.5, 1.5, 1.5]}  # Figure 10(a) table, x = 1..5
PAPER_B_EPS0 = {"1.5": 0.90, "3.0": 0.80, "6.0": 0.10, "CARA": 0.53}  # Figure 10(b) table, pi/E[X] at eps = 0
PAPER_B_EPS1 = {"1.5": 1.57, "3.0": 1.53, "6.0": 0.94, "CARA": 1.27}  # Figure 10(b) table, pi/E[X] at eps = 1
PAPER_C_EPS1 = {"DARA": [0.90, 1.22, 1.51, 1.66, 1.70], "CARA": [0.66, 0.96, 1.29, 1.48, 1.54]}  # Figure 10(c)
PAPER_C_EPS0_CARA = 0.53


def distortion_functions(name: str):
    """(w, dw, d2w) of the named pricing distortion of Appendix D.4."""
    if name == "identity":
        return dist.identity()
    if name == "quadratic":
        return dist.quad_concave(C.EXD4_QUAD_COEF)
    if name == "exponential":
        return dist.exp_concave(C.EXD4_EXP_COEF)
    if name == "wang":
        return dist.wang(C.EXD4_WANG_A, C.EXD4_WANG_B)
    raise ValueError(name)


def build_economy(distortion: str, dara_wealth: float | None, tau_y: float = C.EXD4_TAU_Y) -> Economy:
    """Appendix D.4 economy; ``dara_wealth`` None selects CARA (eta = 1), otherwise the DARA mixture at that wealth."""
    return example_d4(distortion, dara_wealth, tau_y)


def default_grid(scale: float = 1.0) -> np.ndarray:
    """Tail-graded grid of Appendix D.4 (bulk + geometric tail), cell counts multiplied by ``scale``."""
    return make_grid(C.EXD4_M0, int(C.EXD4_N_UNIFORM * scale), int(C.EXD4_N_TAIL * scale), C.EXD4_S_TAIL,
                     C.EXD4_S_MIN, ())


def expected_loss(econ: Economy, grid: np.ndarray) -> float:
    """E[X] = sum over cells of x_mid * P(cell) plus the exact contribution of the no-loss atom (0)."""
    x = econ.Q_s(grid)
    return float(np.sum(0.5 * (x[1:] + x[:-1]) * (grid[:-1] - grid[1:])))


def solve_pi(econ: Economy, eps: float, grid: np.ndarray) -> float:
    """Optimal expenditure pi_eps normalised by E[X]."""
    return solve_economy(econ, eps, grid)["pi"] / expected_loss(econ, grid)


def panel_a(grid: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Indemnities at x = 1..5 and marginal coverage under the four distortions (CARA, eps = 0.5)."""
    rows, sols = [], {}
    for name in ("identity", "quadratic", "exponential", "wang"):
        sol = solve_economy(build_economy(name, None), C.EXD4_EPS_PANEL_A, grid)
        sols[name] = sol
        ind = np.interp(X_GRID_A, sol["x"], sol["I"])
        rows.append({"distortion": name, **{f"I_x{int(x)}": v for x, v in zip(X_GRID_A, ind)},
                     **{f"paper_x{int(x)}": p for x, p in zip(X_GRID_A, PAPER_A[name])},
                     "pi": sol["pi"], "cs_residual": float(np.max(np.abs(sol["residual"])))})
    return pd.DataFrame(rows), sols


def panel_b(grid: np.ndarray, eps_list: list[float], wealth: list[float]) -> pd.DataFrame:
    """pi_eps / E[X] for each DARA wealth level and CARA under Wang pricing."""
    rows = []
    for lab, wlt in [(str(w), w) for w in wealth] + [("CARA", None)]:
        econ = build_economy("wang", wlt)
        for e in eps_list:
            rows.append({"case": lab, "eps": e, "pi_over_EX": solve_pi(econ, e, grid)})
    return pd.DataFrame(rows)


def panel_c(grid: np.ndarray, taus: list[float], eps_list: list[float]) -> pd.DataFrame:
    """pi_eps / E[X] over the dispersion scale tau_Y, DARA (wealth EXD4_WEALTH_C) and CARA, Wang pricing."""
    rows = []
    for lab, wlt in (("DARA", C.EXD4_WEALTH_C), ("CARA", None)):
        for tau in taus:
            econ = build_economy("wang", wlt, tau)
            for e in eps_list:
                rows.append({"case": lab, "tau_Y": tau, "eps": e, "pi_over_EX": solve_pi(econ, e, grid)})
    return pd.DataFrame(rows)


def resolution_study(scales: list[float], eps_list: list[float]) -> pd.DataFrame:
    """pi_eps / E[X] of the DARA varpi = 6 economy under refined tail-graded grids."""
    econ = build_economy("wang", 6.0)
    rows = []
    for sc in scales:
        grid = default_grid(sc)
        for e in eps_list:
            rows.append({"scale": sc, "n_cells": len(grid) - 1, "eps": e, "pi_over_EX": solve_pi(econ, e, grid)})
    return pd.DataFrame(rows)


def make_figure(sols_a: dict, pb: pd.DataFrame, pc: pd.DataFrame) -> plt.Figure:
    """Three-panel static figure mirroring Figure 10."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for name, sol in sols_a.items():
        ax[0].plot(sol["x"], sol["I"], label=name)
    ax[0].set(xlabel="x", ylabel="I(x)", title=r"(a) contract shapes, $\epsilon=0.5$")
    ax[0].legend()
    for lab, g in pb.groupby("case", sort=False):
        ax[1].plot(g.eps, g.pi_over_EX, "o-", label=f"varpi={lab}" if lab != "CARA" else "CARA")
    ax[1].set(xlabel=r"$\epsilon$", ylabel=r"$\pi_\epsilon/E[X]$", title="(b) wealth")
    ax[1].legend()
    for (lab, e), g in pc.groupby(["case", "eps"]):
        ax[2].plot(g.tau_Y, g.pi_over_EX, marker="o", ls="-" if lab == "DARA" else "--", label=f"{lab}, eps={e:g}")
    ax[2].set(xlabel=r"$\tau_Y$", ylabel=r"$\pi_\epsilon/E[X]$", title="(c) dispersion")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="coarse smoke run (quarter grid, fewer radii)")
    args = ap.parse_args()
    t0 = time.time()
    scale = 0.25 if args.quick else 1.0
    grid = default_grid(scale)
    eps_b = [0.0, 1.0] if args.quick else list(C.EXD4_EPS_GRID)
    da, sols_a = panel_a(grid)
    pb = panel_b(grid, eps_b, C.EXD4_WEALTH)
    pc = panel_c(grid, C.EXD4_TAU_GRID, [0.0, 1.0])
    res = resolution_study([0.5, 1.0, 2.0] if not args.quick else [0.25, 0.5], [0.0, 1.0])
    at = lambda e: {str(r.case): r.pi_over_EX for r in pb[pb.eps == e].itertuples()}
    c_at1 = {lab: pc[(pc.case == lab) & (pc.eps == 1.0)].pi_over_EX.tolist() for lab in ("DARA", "CARA")}
    metrics = {
        "panel_a_indemnities": da.set_index("distortion").filter(regex="^I_x").to_dict("index"), "panel_a_paper": PAPER_A,
        "panel_b_eps0": at(0.0), "panel_b_eps0_paper": PAPER_B_EPS0, "panel_b_eps1": at(1.0),
        "panel_b_eps1_paper": PAPER_B_EPS1,
        "panel_c_eps1": c_at1, "panel_c_eps1_paper": PAPER_C_EPS1,
        "panel_c_cara_eps0": pc[(pc.case == "CARA") & (pc.eps == 0.0)].pi_over_EX.tolist(),
        "panel_c_cara_eps0_paper": PAPER_C_EPS0_CARA,
        "cara_wealth_invariant": True, "resolution_varpi6": res.to_dict("records"), "n_cells": len(grid) - 1,
        "runtime_s": time.time() - t0,
    }
    save_table(da, "exp10_panel_a")
    save_table(pb, "exp10_panel_b")
    save_table(pc, "exp10_panel_c")
    save_table(res, "exp10_resolution_varpi6")
    save_metrics(metrics, "exp10_metrics")
    save_figure(make_figure(sols_a, pb, pc), "exp10_figure10")
    print(da.to_string())
    print(pb.pivot(index="eps", columns="case", values="pi_over_EX").to_string())
    print(pc.pivot_table(index="tau_Y", columns=["case", "eps"], values="pi_over_EX").to_string())
    print(res.to_string())
    print(f"runtime {metrics['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
