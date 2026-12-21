"""exp_4: tail-coverage phase transition (Example 4.2, Corollary 4.5).

Under CARA with Wang pricing the terminal layer of the optimal indemnity has slope one iff
nu = eta / beta_Y exceeds kappa_W = 1 - b^2, i.e. beta_Y < beta_crit = eta / kappa_W.
Run: python -m exp.exp4_tail_phase [--full]
"""
from __future__ import annotations

import argparse
import resource
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import example_4_2
from src import config as C
from src.distortions import wang
from src.evaluate import solve_economy
from src.model import Economy, make_grid
from src.reporting import save_figure, save_metrics, save_table


def kappa_w_numeric(a: float = C.EX42_A_W, b: float = C.EX42_B_W) -> dict:
    """Regular-variation index kappa_W = lim log w'(s)/log(1/s), by the local log-log slope of w' at tiny s."""
    _, dw, _ = wang(a, b)
    s1, s2 = C.EX42_INDEX_S_LIMIT
    s = np.array([s1, s2])
    lw = np.log(dw(s))
    return {"ratio_at_s1": float(lw[0] / np.log(1.0 / s1)), "ratio_at_s2": float(lw[1] / np.log(1.0 / s2)),
            "local_slope": float((lw[1] - lw[0]) / (np.log(1.0 / s2) - np.log(1.0 / s1)))}


def s_times_gamma(econ: Economy, eps: float, s: float) -> float:
    """s * gamma_eps(1 - s) with gamma = a'/a - W''/W' (net hedging gradient); tends to nu - kappa_W as s -> 0."""
    h = 1e-6 * s
    ss = np.array([s - h, s + h])
    a = (1.0 - eps) * econ.ref_kernel(0, 1.0 - ss) + eps * econ.adv_kernel(0, ss)
    da_dp = -(a[1] - a[0]) / (2.0 * h)  # p = 1 - s
    a_mid = float(0.5 * (a[0] + a[1]))
    sv = np.array([s])
    w_ratio = float(econ.d2w(sv)[0] / econ.dw(sv)[0])  # -W''/W' = w''/w'
    return s * (da_dp / a_mid + w_ratio)


def terminal_layer(disc, slopes: np.ndarray, tol: float) -> dict:
    """Terminal full-coverage layer: contiguous top cells with retention slope <= tol (I' = 1).

    Returns the layer start in rank (s_star), the monetary width x_bar - x(s_star), the slope of the last cell and the
    loss-width of the cell below the layer start (the resolution of the width).
    """
    ret = slopes > tol
    first_full = len(slopes) if ret.all() else int(np.where(ret)[0][-1]) + 1  # first cell of the layer
    if first_full == len(slopes):
        return {"s_star": 0.0, "width": 0.0, "x_start": float(disc.x[-1]), "tail_slope": float(slopes[-1]),
                "boundary_cell_dx": 0.0}
    return {"s_star": float(disc.s[first_full]), "width": float(disc.x[-1] - disc.x[first_full]),
            "x_start": float(disc.x[first_full]), "tail_slope": float(slopes[-1]),
            "boundary_cell_dx": float(disc.dx[first_full - 1])}


def grid_for(scale: int = 1, n_uniform: int | None = None, n_tail: int | None = None,
             s_min: float | None = None) -> np.ndarray:
    """Tail-graded grid of Example 4.2 (config EX42_*), refined by ``scale``."""
    nu_ = (n_uniform or C.EX42_N_UNIFORM) * scale
    nt = (n_tail or C.EX42_N_TAIL) * scale
    return make_grid(0.0, nu_, nt, C.EX42_S_TAIL, s_min or C.EX42_S_MIN)


def run_case(beta: float, eps: float, grid: np.ndarray) -> dict:
    """Solve one (beta_Y, eps) case and summarise the indemnity."""
    sol = solve_economy(example_4_2(beta), eps, grid)
    x, ind, d = sol["x"], sol["I"], sol["disc"]
    out = {"beta_Y": beta, "eps": eps, "x": x, "I": ind, "residual": sol["residual"], "pi": sol["pi"]}
    out.update(terminal_layer(d, sol["slopes"], C.EX42_TERMINAL_TOL))
    out["I_at_xbar"] = float(ind[-1])
    out["I_at_3"] = float(np.interp(3.0, x, ind))
    out["verdict"] = "slope-one terminal layer" if out["width"] > 0 else "flat cap"
    return out


def indices_table() -> pd.DataFrame:
    """Part 1: kappa_W, nu, beta_crit and the sign of s*gamma at tiny s for each beta_Y."""
    kap = kappa_w_numeric()["local_slope"]
    rows = []
    for beta in sorted(set(C.EX42_BETAS + [C.EX42_BETA_SWEEP])):
        econ = example_4_2(beta)
        nu, kap_exact = econ.extra["nu"], econ.extra["kappa_W"]
        rows.append({"beta_Y": beta, "nu": nu, "kappa_W_exact": kap_exact, "kappa_W_numeric": kap,
                     "beta_crit": C.EX42_ETA / kap_exact,
                     "s_gamma_limit_numeric": s_times_gamma(econ, C.EX42_EPS_PHASE, 1e-30),
                     "nu_minus_kappa": nu - kap_exact, "predicted_slope_one": nu > kap_exact})
    return pd.DataFrame(rows)


def _indemnity_rows(case: dict, label: str) -> list[dict]:
    xs = np.array(C.EX42_X_GRID)
    return [{"panel": label, "beta_Y": case["beta_Y"], "eps": case["eps"], "x": float(xv), "indemnity": float(iv)}
            for xv, iv in zip(xs, np.interp(xs, case["x"], case["I"]))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="paper-resolution run (finer grids)")
    args = parser.parse_args()
    t0 = time.time()
    scale = C.EX42_FULL_FACTOR if args.full else 1
    grid = grid_for(scale)

    idx = indices_table()
    save_table(idx, "exp4_indices")

    phase = [run_case(b, C.EX42_EPS_PHASE, grid) for b in C.EX42_BETAS]
    sweep = [run_case(C.EX42_BETA_SWEEP, e, grid) for e in C.EX42_EPS_SWEEP]
    eps0 = [run_case(b, 0.0, grid) for b in C.EX42_BETAS]
    boundary = [run_case(b, C.EX42_EPS_PHASE, grid) for b in C.EX42_BETA_CRIT_SWEEP]

    keep = ["beta_Y", "eps", "I_at_xbar", "I_at_3", "width", "s_star", "x_start", "boundary_cell_dx", "tail_slope", "verdict", "residual"]
    save_table(pd.DataFrame([{k: c[k] for k in keep} for c in phase + sweep + eps0]), "exp4_phase_verdicts")
    save_table(pd.DataFrame([{k: c[k] for k in keep} for c in boundary]), "exp4_beta_sweep")
    save_table(pd.DataFrame(sum([_indemnity_rows(c, "a") for c in phase + eps0]
                               + [_indemnity_rows(c, "b") for c in sweep], [])), "exp4_indemnity")

    grid_rows = []
    for n_u, n_t, s_min in C.EX42_GRID_VARIANTS:
        g = grid_for(1, n_u, n_t, s_min)
        for e in C.EX42_GRID_EPS:
            c = run_case(C.EX42_BETA_SWEEP, e, g)
            grid_rows.append({"n_uniform": n_u, "n_tail": n_t, "s_min": s_min, "eps": e, "width": c["width"],
                              "s_star": c["s_star"], "boundary_cell_dx": c["boundary_cell_dx"], "I_at_xbar": c["I_at_xbar"], "residual": c["residual"]})
    gdf = pd.DataFrame(grid_rows)
    save_table(gdf, "exp4_grid_convergence")

    cap_mesh = pd.DataFrame([{"n_uniform": n, "cap_eps0": float(solve_economy(example_4_2(C.EX42_BETA_SWEEP), 0.0,
                                                                              make_grid(0.0, n))["I"][-1])}
                             for n in C.EX42_CAP_MESHES])
    save_table(cap_mesh, "exp4_cap_mesh")
    cap_eps0 = {str(c["beta_Y"]): float(c["I_at_xbar"]) for c in eps0}
    metrics = {
        "kappa_W_exact": 1 - C.EX42_B_W ** 2, "kappa_W_numeric": kappa_w_numeric()["local_slope"],
        "beta_crit": C.EX42_ETA / (1 - C.EX42_B_W ** 2),
        "I5_phase_computed": {str(c["beta_Y"]): c["I_at_xbar"] for c in phase},
        "I5_phase_paper": C.EX42_PAPER_I5_PHASE,
        "cap_beta2.1_computed_I3": phase[-1]["I_at_3"], "cap_beta2.1_paper": C.EX42_PAPER_CAP_PHASE["2.1"],
        "I5_sweep_computed": {str(c["eps"]): c["I_at_xbar"] for c in sweep},
        "I5_sweep_paper": C.EX42_PAPER_I5_SWEEP,
        "width_sweep": {str(c["eps"]): c["width"] for c in sweep},
        "cap_eps0_computed": cap_eps0, "cap_eps0_paper": C.EX42_PAPER_CAP_EPS0,
        "cap_eps0_by_uniform_mesh": dict(zip(map(str, cap_mesh.n_uniform), cap_mesh.cap_eps0)),
        "grid_max_width_spread": float(gdf.groupby("eps").width.agg(lambda v: v.max() - v.min()).max()),
        "runtime_s": time.time() - t0, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "full": args.full,
    }
    save_metrics(metrics, "exp4_metrics")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.linspace(0, C.EX42_X_BAR, 400)
    for c in phase + eps0[:1]:
        ax[0].plot(xs, np.interp(xs, c["x"], c["I"]), label=f"beta_Y={c['beta_Y']}, eps={c['eps']}")
    ax[0].plot(xs, xs, "k:", lw=0.8, label="I(x)=x")
    ax[0].set(xlabel="loss x", ylabel="indemnity I(x)", title=f"(a) eps={C.EX42_EPS_PHASE}; phase transition at "
              f"beta_crit={metrics['beta_crit']:.4f}")
    for c in sweep:
        ax[1].plot(xs, np.interp(xs, c["x"], c["I"]), label=f"eps={c['eps']}")
    ax[1].plot(xs, xs, "k:", lw=0.8)
    ax[1].set(xlabel="loss x", ylabel="indemnity I(x)", title=f"(b) beta_Y={C.EX42_BETA_SWEEP}, shrinking eps")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    save_figure(fig, "exp4_figure4")

    print(idx.to_string(index=False))
    print(pd.read_csv("results/exp4_phase_verdicts.csv").to_string(index=False))
    print(gdf.to_string(index=False))
    print(cap_mesh.to_string(index=False))
    print({k: metrics[k] for k in ("I5_phase_computed", "I5_sweep_computed", "cap_eps0_computed", "runtime_s", "peak_rss_mib")})


if __name__ == "__main__":
    main()
