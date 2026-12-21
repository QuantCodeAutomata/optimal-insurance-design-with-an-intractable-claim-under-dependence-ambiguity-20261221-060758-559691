"""exp_11: boundary-sensitive tail flip under Prelec pricing (Example D.3, Figure 9).

Product dichotomy log[w_P'(s) e^{eta Q_{v,c}(s)}] -> -inf (c <= beta_P) or +inf (c > beta_P) decides between a terminal
slope-one layer and a flat cap; the contracts are solved at eps = 0.05 and eps = 0 on a tail-graded grid.
Run: python -m exp.exp11_prelec_flip [--full]
"""
from __future__ import annotations

import argparse
import resource
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import example_d3
from src import config as C
from src.distortions import prelec
from src.evaluate import solve_economy
from src.model import make_grid
from src.reporting import save_figure, save_metrics, save_table


def tau(r: np.ndarray) -> np.ndarray:
    """tau(s) = log(1/s) + t_0 as a function of r = log(1/s)."""
    return np.asarray(r, float) + C.EXD3_T0


def q_v(c: float, r: np.ndarray) -> np.ndarray:
    """Q_{v,c}(s) = eta^{-1}[-tau + c tau^alpha] with s = e^{-r}."""
    t = tau(r)
    return (-t + c * t ** C.EXD3_ALPHA) / C.EXD3_ETA


def log_product(c: float, r: np.ndarray) -> np.ndarray:
    """log[w_P'(s) e^{eta Q_{v,c}(s)}] in closed form (r = log(1/s)): log(alpha beta) - t0 + (alpha-1) log r + c tau^alpha - beta r^alpha."""
    a, b = C.EXD3_ALPHA, C.EXD3_BETA
    r = np.asarray(r, float)
    return np.log(a * b) - C.EXD3_T0 + (a - 1.0) * np.log(r) + c * tau(r) ** a - b * r ** a


def indices_table() -> pd.DataFrame:
    """Numerical check of kappa_P, nu, positivity of Q' and finiteness of H_Y for every c."""
    a, b = C.EXD3_ALPHA, C.EXD3_BETA
    w, dw, _ = prelec(a, b)
    r_probe = np.array([1e2, 1e4, 1e6])
    kappa = [float((np.log(a * b) + (a - 1) * np.log(r) + r - b * r ** a) / r) for r in r_probe]
    s12 = np.array([1e-12])
    direct_vs_formula = float(np.log(dw(s12))[0] - (np.log(a * b) + (a - 1) * np.log(np.log(1e12)) + np.log(1e12) - b * np.log(1e12) ** a))
    r_grid = np.concatenate([np.linspace(0.0, 50.0, 20001), np.geomspace(50.0, 1e6, 4001)[1:]])
    rows = []
    for c in C.EXD3_C_VALUES:
        econ = example_d3(c)
        s_chk = np.geomspace(1e-30, 1.0, 200)
        kernel_err = float(np.max(np.abs(np.log(econ.adv_kernel(0, s_chk)) + C.EXD3_ETA * q_v(c, -np.log(s_chk)))))
        s_q_prime = (1.0 - c * a * tau(r_grid) ** (a - 1.0)) / C.EXD3_ETA
        fd = np.gradient(q_v(c, r_grid), r_grid)
        interior = slice(5, -5)
        rows.append({"c": c, "kappa_P_r1e2": kappa[0], "kappa_P_r1e4": kappa[1], "kappa_P_r1e6": kappa[2],
                     "nu_r1e6": float(-C.EXD3_ETA * q_v(c, np.array(1e6)) / 1e6),
                     "min_s_Qprime": float(np.min(s_q_prime)), "Qprime_positive": bool(np.all(s_q_prime > 0)),
                     "fd_sign_check": bool(np.all(fd[interior] < 0)), "H_Y_1": float(econ.adv_cum(0, np.array([1.0]))[0]),
                     "H_Y_1e-12": float(econ.adv_cum(0, np.array([1e-12]))[0]), "kernel_consistency_err": kernel_err,
                     "dw_formula_vs_direct_err": direct_vs_formula})
    return pd.DataFrame(rows)


def dichotomy_table() -> pd.DataFrame:
    """log product on log-spaced s (r up to EXD3_DICH_R_MAX) for every c, plus the sign of the tail trend."""
    r = np.geomspace(1.0, C.EXD3_DICH_R_MAX, C.EXD3_DICH_N)
    rows = []
    for c in C.EXD3_C_VALUES:
        lp = log_product(c, r)
        rows += [{"c": c, "r": float(ri), "s_log10": float(-ri / np.log(10)), "log_product": float(v)} for ri, v in zip(r, lp)]
    return pd.DataFrame(rows)


def grid_for(scale: int = 1, n_uniform: int | None = None, n_tail: int | None = None) -> np.ndarray:
    """Tail-graded grid of Example D.3 (config EXD3_*), refined by ``scale``."""
    return make_grid(0.0, (n_uniform or C.EXD3_N_UNIFORM) * scale, (n_tail or C.EXD3_N_TAIL) * scale,
                     C.EXD3_S_TAIL, C.EXD3_S_MIN)


def run_case(c: float, eps: float, grid: np.ndarray) -> dict:
    """Solve (c, eps) and read off the terminal behaviour and the incremental payout I(5) - I(x_0.99)."""
    econ = example_d3(c)
    r = solve_economy(econ, eps, grid)
    d, x, ind = r["disc"], r["x"], r["I"]
    x_p = float(econ.Q_s(1.0 - C.EXD3_P_REF))
    retained = np.where(r["slopes"] > C.EXD3_TERMINAL_TOL)[0]
    first = int(retained[-1]) + 1 if len(retained) else 0
    tail_slope = float(r["slopes"][-1])
    return {"c": c, "eps": eps, "x": x, "I": ind, "x_p": x_p, "I_at_xbar": float(ind[-1]), "I_at_xp": float(np.interp(x_p, x, ind)),
            "incr": float(ind[-1] - np.interp(x_p, x, ind)), "I_at_3": float(np.interp(3.0, x, ind)),
            "tail_retention_slope": tail_slope, "s_star": float(d.s[first]), "width": float(x[-1] - x[first]),
            "verdict": "slope-one terminal layer" if tail_slope < C.EXD3_TERMINAL_TOL and x[-1] - x[first] > 0 and
            ind[-1] - np.interp(x_p, x, ind) > 1e-3 else "flat cap", "residual": r["residual"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="finer grid")
    args = parser.parse_args()
    t0 = time.time()
    grid = grid_for(C.EXD3_FULL_FACTOR if args.full else 1)

    idx = indices_table()
    save_table(idx, "exp11_indices")
    dich = dichotomy_table()
    save_table(dich, "exp11_dichotomy")
    r_rep = np.log(1.0 / C.EXD3_DICH_S_REPORT)
    dich_sum = pd.DataFrame([{"c": c, "log_product_at_s1e-12": float(log_product(c, np.array(r_rep))),
                              "log_product_at_r1e3": float(log_product(c, np.array(C.EXD3_DICH_R_MAX))),
                              "limit": "-inf" if c <= C.EXD3_BETA else "+inf",
                              "tail_trend_negative": bool(log_product(c, np.array(C.EXD3_DICH_R_MAX)) < log_product(c, np.array(100.0)))}
                             for c in C.EXD3_C_VALUES])
    save_table(dich_sum, "exp11_dichotomy_summary")

    cases = {(c, e): run_case(c, e, grid) for c in C.EXD3_C_VALUES for e in (C.EXD3_EPS, 0.0)}
    keep = ["c", "eps", "I_at_xp", "I_at_xbar", "incr", "I_at_3", "tail_retention_slope", "s_star", "width", "verdict", "residual"]
    summary = pd.DataFrame([{k: v[k] for k in keep} for v in cases.values()])
    summary["incr_paper"] = [C.EXD3_PAPER_INCR[str(c)] if e == C.EXD3_EPS else np.nan for (c, e) in cases]
    save_table(summary, "exp11_contracts")
    save_table(pd.DataFrame([{"c": c, "eps": e, "x": float(xi), "I": float(ii)} for (c, e), v in cases.items()
                             for xi, ii in zip(C.EXD3_X_GRID, np.interp(C.EXD3_X_GRID, v["x"], v["I"]))]), "exp11_indemnity")

    mesh = []
    for n_u, n_t in C.EXD3_MESH_VARIANTS:
        g = grid_for(1, n_u, n_t)
        for c in C.EXD3_C_VALUES:
            v = run_case(c, C.EXD3_EPS, g)
            mesh.append({"n_uniform": n_u, "n_tail": n_t, "c": c, "incr": v["incr"], "I_at_xbar": v["I_at_xbar"], "width": v["width"]})
    mesh_df = pd.DataFrame(mesh)
    save_table(mesh_df, "exp11_mesh_convergence")

    eps05 = {c: cases[(c, C.EXD3_EPS)] for c in C.EXD3_C_VALUES}
    eps0 = {c: cases[(c, 0.0)] for c in C.EXD3_C_VALUES}
    metrics = {
        "kappa_P_numeric_r1e6": float(idx.kappa_P_r1e6.iloc[0]), "kappa_P_paper": 1.0, "nu_numeric": float(idx.nu_r1e6.iloc[0]), "nu_paper": 1.0,
        "Qprime_positive_all_c": bool(idx.Qprime_positive.all()), "H_Y_finite": bool(np.isfinite(idx.H_Y_1).all()),
        "dichotomy_log_product_s1e-12": {str(c): float(log_product(c, np.array(r_rep))) for c in C.EXD3_C_VALUES},
        "dichotomy_tail_trend_negative": {str(c): bool(t) for c, t in zip(dich_sum.c, dich_sum.tail_trend_negative)},
        "incr_computed": {str(c): eps05[c]["incr"] for c in C.EXD3_C_VALUES}, "incr_paper": C.EXD3_PAPER_INCR,
        "verdict": {str(c): eps05[c]["verdict"] for c in C.EXD3_C_VALUES},
        "I_at_3_c1.5": {"computed": eps05[1.5]["I_at_3"], "paper": C.EXD3_PAPER_CAP_C15},
        "cap_eps0": {"computed": {str(c): eps0[c]["I_at_xbar"] for c in C.EXD3_C_VALUES}, "paper": C.EXD3_PAPER_CAP_EPS0},
        "mesh_max_incr_spread": float(mesh_df.groupby("c").incr.agg(lambda v: v.max() - v.min()).max()),
        "max_residual": float(summary.residual.max()), "runtime_s": time.time() - t0,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "full": args.full,
    }
    save_metrics(metrics, "exp11_metrics")

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    r = np.geomspace(1.0, C.EXD3_DICH_R_MAX, 600)
    for c in C.EXD3_C_VALUES:
        ax[0].semilogx(r, log_product(c, r), label=f"c = {c}")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].axvline(r_rep, color="gray", ls=":", lw=0.8)
    ax[0].set(xlabel="log(1/s)", ylabel="log[w_P'(s) e^{eta Q_v,c(s)}]", title="(a) product dichotomy (dotted: s = 1e-12)")
    ax[0].legend(fontsize=8)
    for k, c in enumerate(C.EXD3_C_VALUES):
        v = eps05[c]
        ln, = ax[1].plot(v["x"], v["I"], color=f"C{k}", label=f"c = {c}")
        ax[1].plot([v["x_p"], 5.0], [v["I_at_xp"], v["I_at_xp"] + 5.0 - v["x_p"]], ":", color=f"C{k}", lw=0.9)
        ax[1].plot(eps0[c]["x"], eps0[c]["I"], "--", color="gray", lw=0.7)
    ax[1].plot([], [], ":", color="k", label="slope-one reference from x_0.99")
    ax[1].plot([], [], "--", color="gray", label="eps = 0")
    ax[1].set(xlabel="loss x", ylabel="indemnity I(x)", title="(b) optimal indemnity, eps = 0.05", xlim=(2.5, 5.0), ylim=(0.8, 4.2))
    ax[1].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    save_figure(fig, "exp11_figure9")

    print(indices_table().drop(columns=["dw_formula_vs_direct_err"]).round(4).to_string(index=False))
    print(dich_sum.to_string(index=False))
    print(summary.to_string(index=False))
    print(mesh_df.pivot(index="c", columns="n_tail", values="incr").to_string())
    print({k: metrics[k] for k in ("mesh_max_incr_spread", "max_residual", "runtime_s", "peak_rss_mib")})


if __name__ == "__main__":
    main()
