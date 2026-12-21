"""exp_5: terminal-layer widths and the eps^{7/4} welfare cost under DARA (Example 4.3, Theorems 4.6 and 4.7).

All radii and the reference optimum K_0 are solved on one common tail-graded grid; the regret
R = F(K_0, C0) - F(K_eps, C0) is evaluated on that same grid with the eps = 0 kernel, where K_0 is the exact
discrete optimiser (first-order terms vanish). The difference is computed through expm1/log1p of value ratios.
Run: python -m exp.exp5_terminal_layer [--full]
"""
from __future__ import annotations

import argparse
import resource
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from data.generate_synthetic import example_4_3
from src import config as C
from src.evaluate import solve_economy
from src.model import Disc, Economy, make_grid
from src.reporting import save_figure, save_metrics, save_table
from src.solver import kmid


def grid_for(scale: int = 1, n_uniform: int | None = None, n_tail: int | None = None) -> np.ndarray:
    """Tail-graded grid of Example 4.3 (config EX43_*), refined by ``scale``."""
    return make_grid(0.0, (n_uniform or C.EX43_N_UNIFORM) * scale, (n_tail or C.EX43_N_TAIL) * scale,
                     C.EX43_S_TAIL, C.EX43_S_MIN)


def regret(econ: Economy, d0: Disc, slopes0: np.ndarray, slopes: np.ndarray) -> tuple[float, float, float]:
    """Stable (R, P, F0) with R = F(K_0, C0) - F(K_eps, C0) on grid ``d0`` (eps = 0 kernel) and P = u^{-1}(F0) - u^{-1}(F0 - R).

    With A_l(K) = e^{eta_l pi(K)} [w_l0 + sum_i w_li e^{eta_l K_i}] and F = -sum_l c_l A_l (c_l = b_l/eta_l e^{-eta_l(varpi-w_ref)}):
    R = sum_l c_l A_l(K_0) expm1(log A_l(K_eps) - log A_l(K_0)), with the log-ratio from log1p of weighted expm1(eta dK).
    """
    dK = kmid(d0, slopes) - kmid(d0, slopes0)
    dpi = -(1.0 + econ.theta) * float(np.sum(d0.dW * dK))
    k0 = kmid(d0, slopes0)
    pi0 = d0.pi0 - (1.0 + econ.theta) * float(np.sum(d0.dW * k0))
    big_r, f0 = 0.0, 0.0
    for l, (eta, b) in enumerate(zip(econ.etas, econ.bs)):
        c_l = b / eta * np.exp(-eta * (econ.varpi - econ.w_ref))
        terms = d0.w_cell[l, 1:] * np.exp(eta * k0)
        s0 = d0.w_cell[l, 0] + float(np.sum(terms))
        log_ratio = eta * dpi + np.log1p(float(np.sum(terms * np.expm1(eta * dK))) / s0)
        a0 = np.exp(eta * pi0) * s0
        big_r += c_l * a0 * np.expm1(log_ratio)
        f0 -= c_l * a0
    ce0 = econ.u_inv(f0)
    pref = [b / eta * np.exp(-eta * (ce0 - econ.w_ref)) for eta, b in zip(econ.etas, econ.bs)]
    gap = lambda delta: sum(p * np.expm1(eta * delta) for p, eta in zip(pref, econ.etas)) - big_r
    delta = brentq(gap, 0.0, 1.0, xtol=1e-300, rtol=1e-14) if big_r > 0 else 0.0
    return float(big_r), float(delta), float(f0)


def reference_constants(econ: Economy, d0: Disc, slopes0: np.ndarray) -> dict:
    """z_0, lambda_0 = (1+theta) int m_0(p, T_{K_0}(p)) dp, u'(CE_C0(K_0)) and the asymptotic coefficients of Theorems 4.6/4.7."""
    k0 = kmid(d0, slopes0)
    pi0 = d0.pi0 - (1.0 + econ.theta) * float(np.sum(d0.dW * k0))
    k_top = float(np.sum(slopes0 * d0.dx))
    z0 = econ.varpi - pi0 - k_top
    lam0 = (1.0 + econ.theta) * sum(
        econ.bs[l] * float(np.sum(d0.w_cell[l, 1:] * np.exp(-econ.etas[l] * (econ.varpi - pi0 - k0))))
        for l in range(econ.L))
    _, _, f0 = regret(econ, d0, slopes0, slopes0)
    ce0 = econ.u_inv(f0)
    up = float(np.sum(econ.bs * np.exp(-econ.etas * (ce0 - econ.w_ref))))
    c_y = 4.0 * np.exp(-2.0 * z0)
    return {"pi_0": pi0, "K0_top": k_top, "z0": z0, "lambda0": lam0, "F0": f0, "CE0": ce0, "uprime_CE0": up, "c_Y": c_y,
            "s_coef": (c_y / lam0) ** 2, "P_coef": lam0 / (7.0 * up) * (c_y / lam0) ** 1.75}


def terminal_layer(disc: Disc, slopes: np.ndarray) -> tuple[float, float]:
    """(s_eps, L(s_eps)): rank width of the terminal I' = 1 layer (retention slope <= tol) and its monetary width."""
    ret = slopes > C.EX43_TERMINAL_TOL
    first = int(np.where(ret)[0][-1]) + 1
    return float(disc.s[first]), float(disc.x[-1] - disc.x[first])


def snap(slopes: np.ndarray) -> np.ndarray:
    """Snap barrier slopes within EX43_SNAP_TOL of the bounds to exactly 0 or 1.

    The log-barrier leaves a slack of order mu * n_cells at active bounds; its first-order effect on F(., C0)
    (the switching function is not small in the bulk) differs between problems and would swamp R ~ 1e-9.
    """
    out = slopes.copy()
    out[out < C.EX43_SNAP_TOL] = 0.0
    out[out > 1.0 - C.EX43_SNAP_TOL] = 1.0
    return out


def sweep(grid: np.ndarray, eps_list: list[float], **solver_kw) -> tuple[pd.DataFrame, dict]:
    """Solve eps = 0 and all radii on ``grid``; return one row per radius and the reference constants."""
    econ = example_4_3()
    r0 = solve_economy(econ, 0.0, grid, **solver_kw)
    d0, sl0 = r0["disc"], snap(r0["slopes"])
    ref = reference_constants(econ, d0, sl0)
    rows = []
    for eps in eps_list:
        r = solve_economy(econ, eps, grid, **solver_kw)
        s_eps, length = terminal_layer(d0, r["slopes"])
        sl = snap(r["slopes"])
        big_r, p_eps, _ = regret(econ, d0, sl0, sl)
        naive = ref["F0"] - float(_naive_value(econ, d0, sl))
        rows.append({"eps": eps, "s_eps": s_eps, "L_s_eps": length, "regret_R": big_r, "P_eps": p_eps,
                     "regret_naive": naive, "P_asym": ref["P_coef"] * eps ** 1.75, "s_asym": ref["s_coef"] * eps ** 2,
                     "L_asym": (ref["s_coef"] * eps ** 2) ** C.EX43_GAMMA, "residual": r["residual"]})
    df = pd.DataFrame(rows)
    df["P_over_Pasym"] = df.P_eps / df.P_asym
    df["P_over_eps2"] = df.P_eps / df.eps ** 2
    df["s_over_sasym"] = df.s_eps / df.s_asym
    return df, ref


def _naive_value(econ: Economy, d0: Disc, slopes: np.ndarray) -> float:
    """Direct F(K_eps, C0) = contract_value on the eps = 0 grid (the cancellation-prone reference route)."""
    from src.evaluate import contract_value
    return contract_value(d0, kmid(d0, slopes))


def loglog_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y on log x."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="finer grid (paper resolution of the tail layer)")
    args = parser.parse_args()
    t0 = time.time()
    scale = C.EX43_FULL_FACTOR if args.full else 1
    eps_list = list(C.EX43_EPS_PAPER if args.full else C.EX43_EPS_RUN)
    df, ref = sweep(grid_for(scale), eps_list)
    save_table(df, "exp5_scaling")

    small = df[df.eps <= C.EX43_FIT_EPS_MAX]
    fits = {name: {"small_eps": loglog_slope(small.eps, small[col]), "all": loglog_slope(df.eps, df[col]),
                   "theory": C.EX43_PAPER_SLOPES[name]}
            for name, col in (("s_eps", "s_eps"), ("L", "L_s_eps"), ("P", "P_eps"))}

    extrap = {col: {f"eps^{pw}": float(np.polyfit(small.eps ** pw, small[col], 1)[1]) for pw in (0.125, 0.25)}
              for col in ("P_over_Pasym", "s_over_sasym")}

    grid_rows = []
    for n_u, n_t in C.EX43_GRID_VARIANTS:
        gdf, _ = sweep(grid_for(1, n_u, n_t), C.EX43_GRID_EPS)
        gdf.insert(0, "n_tail", n_t)
        gdf.insert(0, "n_uniform", n_u)
        grid_rows.append(gdf[["n_uniform", "n_tail", "eps", "s_eps", "L_s_eps", "regret_R", "P_eps", "P_over_Pasym"]])
    gtab = pd.concat(grid_rows)
    save_table(gtab, "exp5_grid_convergence")

    noise_df, _ = sweep(grid_for(scale), [C.EX43_NOISE_EPS], mu_min=1e-15, newton_tol=1e-12)
    tab_b = pd.DataFrame([{"eps": e, "P_over_Pasym_paper": a, "P_over_Pasym_run": float(df.P_over_Pasym[np.isclose(df.eps, e)].iloc[0]),
                           "P_over_eps2_paper": b, "P_over_eps2_run": float(df.P_over_eps2[np.isclose(df.eps, e)].iloc[0])}
                          for e, (a, b) in C.EX43_PAPER_TABLE_B.items()])
    save_table(tab_b, "exp5_table_b_comparison")
    base_row = df.iloc[(df.eps - C.EX43_NOISE_EPS).abs().argmin()]
    i3 = int((df.eps - 1e-3).abs().argmin())

    metrics = {
        "reference": ref, "loglog_slopes": fits,
        "at_eps_1e-3": {"computed": {k: float(df.iloc[i3][c]) for k, c in (("L", "L_s_eps"), ("P", "P_eps"), ("s_eps", "s_eps"))},
                        "eps": float(df.eps.iloc[i3]), "reported_in_text": C.EX43_PAPER_EPS1E3,
                        "paper_figure5_table": C.EX43_PAPER_TABLE_EPS1E3},
        "s_eps_at_2e-5": {"computed": float(df.s_eps.iloc[0]), "reported_in_text": C.EX43_PAPER_S_EPS_2E5},
        "ratio_intercepts_at_eps0_(expected_1)": extrap, "P_over_Pasym_range": [float(df.P_over_Pasym.min()), float(df.P_over_Pasym.max())],
        "P_over_Pasym_at_smallest_eps": float(df.P_over_Pasym.iloc[0]), "P_over_Pasym_reported": C.EX43_PAPER_P_RATIO,
        "P_over_eps2_first_last": [float(df.P_over_eps2.iloc[0]), float(df.P_over_eps2.iloc[-1])],
        "solver_noise_regret_rel_change": float(abs(noise_df.regret_R.iloc[0] / base_row.regret_R - 1.0)),
        "naive_vs_stable_regret_max_rel_diff": float((abs(df.regret_naive - df.regret_R) / df.regret_R).max()),
        "grid_max_rel_spread_P": float(gtab.groupby("eps").P_eps.agg(lambda v: (v.max() - v.min()) / v.mean()).max()),
        "runtime_s": time.time() - t0, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "full": args.full,
    }
    save_metrics(metrics, "exp5_metrics")

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for col, asy, lab, mk in (("s_eps", "s_asym", "s_eps (slope 2)", "o"), ("L_s_eps", "L_asym", "L(s_eps) (slope 1/4)", "s"),
                              ("P_eps", "P_asym", "P_eps (slope 7/4)", "^")):
        ln, = ax[0].loglog(df.eps, df[col], mk + "-", ms=4, label=lab)
        ax[0].loglog(df.eps, df[asy], "--", color=ln.get_color(), lw=0.9)
    ax[0].set(xlabel="eps", ylabel="width / welfare cost", title="(a) scaling laws (dashed: exact asymptotics)")
    ax[0].legend(fontsize=8)
    ax[1].semilogx(df.eps, df.P_over_Pasym, "o-", label="P_eps / P_asym")
    ax[1].set(xlabel="eps", ylabel="P_eps / P_asym", title="(b) ratio to asymptotic and P_eps/eps^2")
    ax2 = ax[1].twinx()
    ax2.loglog(df.eps, df.P_over_eps2, "s--", color="C3", label="P_eps / eps^2")
    ax2.set_ylabel("P_eps / eps^2")
    ax[1].legend(loc="upper right", fontsize=8)
    ax2.legend(loc="center right", fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    save_figure(fig, "exp5_figure5")

    print(df[["eps", "s_eps", "L_s_eps", "regret_R", "P_eps", "P_over_Pasym", "P_over_eps2", "s_over_sasym"]].to_string(index=False))
    print(gtab.to_string(index=False))
    print({k: metrics[k] for k in ("reference", "loglog_slopes", "solver_noise_regret_rel_change",
                                    "naive_vs_stable_regret_max_rel_diff", "grid_max_rel_spread_P", "runtime_s",
                                    "peak_rss_mib")})


if __name__ == "__main__":
    main()
