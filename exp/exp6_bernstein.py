"""exp_6: opposite expenditure responses under independence vs a Bernstein copula (Theorem 5.7, Example 5.1, Figure 6).

Run: python -m exp.exp6_bernstein [--quick]
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import example_5_1
from src import config as C
from src.bernstein import BernsteinCopula
from src.evaluate import solve_economy
from src.model import Economy, make_grid
from src.reporting import save_figure, save_metrics, save_table

PI_PAPER_INDEP = [0.285, 0.330, 0.375, 0.415, 0.450, 0.485]  # Figure 6(b) table, C0 = Pi (stylised values)
PI_PAPER_FN = [0.505, 0.50, 0.495, 0.49, 0.485, 0.48]  # Figure 6(b) table, C0 = f_n (stylised values)
HEDGE_PAPER = {0.0: (0.0155, 0.0245), 0.4: (0.0155, 0.0195), 1.0: (0.0, 0.0)}  # p -> (dH/D0, c dD/D0), Figure 6(d)


def make_bernstein(n: int = C.EX51_BERN_N) -> BernsteinCopula:
    """Bernstein copula of Example 5.1 at degree ``n`` (paper: 800)."""
    return BernsteinCopula(n, C.EX51_BERN_D, C.EX51_BERN_MIX, np.array(C.EX51_ETAS))


def smooth_coverage(sol: dict) -> tuple[np.ndarray, np.ndarray]:
    """Marginal coverage 1 - slope averaged over cell pairs, located at the interior nodes.

    The midpoint scheme leaves a two-cell sawtooth mode (t_i = (-1)^i delta) in the cell slopes that does
    not change the retention at the cell midpoints; the pair average removes it.
    """
    cov = 1.0 - sol["slopes"]
    return sol["x"][1:-1], 0.5 * (cov[1:] + cov[:-1])


def coverage_summary(sol: dict) -> dict:
    """Deductible, coinsurance-rate range above the deductible and coverage at selected losses."""
    x, cov = smooth_coverage(sol)
    first = int(np.flatnonzero(cov > 1e-4)[0])
    inner = cov[first + 2:]
    return {"deductible": float(x[first]), "r0": float(x[first] / C.EX51_X_BAR),
            "I_prime_min_above": float(inner.min()), "I_prime_max_above": float(inner.max()),
            **{f"I_prime_at_x{v}": float(np.interp(v, x, cov)) for v in (2.5, 2.9, 3.1, 3.5, 4.0)},
            "max_residual": float(np.max(np.abs(sol["residual"])))}


def solve_sweep(econ: Economy, grid: np.ndarray, eps_list: list[float]) -> list[dict]:
    """Solve the economy for every radius in ``eps_list``."""
    return [solve_economy(econ, e, grid) for e in eps_list]


def hedging_profile(econ: Economy, bern: BernsteinCopula, sol0: dict, n_p: int = 4000) -> pd.DataFrame:
    """Gross hedging gain dH(p)/D_0 and wealth shift c(p) dD/D_0 at K_0 (Section 5.1, Figure 6d).

    m_t(p) = E_{C_t}[u'(varpi - pi - K_0(p) + Y) | U = p] with C_t = (1-t) f_n + t C^-; dH = H_1 - H_0,
    dD = D_1 - D_0, c(p) = (1+theta) w(1-p) (so that c(0) dD = (1+theta) dH(0)).
    """
    p = (np.arange(n_p) + 0.5) / n_p
    k0 = np.interp(C.EX51_X_BAR * p, sol0["x"], sol0["K"])
    m = []
    for t in (0.0, 1.0):
        tot = np.zeros_like(p)
        for l, (eta, b) in enumerate(zip(econ.etas, econ.bs)):
            a_t = (1.0 - t) * bern.kernel(l, p) + t * np.exp(eta * p)
            tot += b * np.exp(-eta * (econ.varpi - sol0["pi"] - k0)) * a_t
        m.append(tot)
    d0, d1 = m[0].mean(), m[1].mean()
    cum = lambda f: np.cumsum(f[::-1])[::-1] / n_p - 0.5 * f / n_p  # int_p^1 f (midpoint rule)
    dh = (cum(m[1]) - cum(m[0])) / d0
    c = (1.0 + econ.theta) * econ.w(1.0 - p)
    return pd.DataFrame({"p": p, "delta_H_over_D0": dh, "c_delta_D_over_D0": c * (d1 - d0) / d0,
                         "gap": c * (d1 - d0) / d0 - dh})


def conditional_loss_table(bern: BernsteinCopula, p: np.ndarray) -> pd.DataFrame:
    """E[-Y | U = p] under Pi, C^- and the Bernstein copula (Figure 6a)."""
    return pd.DataFrame({"p": p, "indep": 0.5 * np.ones_like(p), "adverse": p, "bernstein": bern.cond_mean(p)})


def make_figure(cl: pd.DataFrame, exp_df: pd.DataFrame, cov: pd.DataFrame, hedge: pd.DataFrame, r0: float):
    """Four-panel static figure mirroring Figure 6."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    a = ax[0, 0]
    a.plot(cl.p, cl.indep, label=r"$C_0=\Pi$")
    a.plot(cl.p, cl.bernstein, label=r"$C_{f_n}$")
    a.plot(cl.p, cl.adverse, label=r"$C^-$")
    a.axvline(C.EX51_P_THETA, color="gray", ls=":")
    a.set(xlabel="p", ylabel="E[-Y | U=p]", title="(a) conditional secondary loss")
    a.legend()
    a = ax[0, 1]
    a.plot(exp_df.eps, exp_df.pi_indep, "o-", label=r"$\Pi$")
    a.plot(exp_df.eps, exp_df.pi_bernstein, "s-", label=r"$f_n$")
    a.set(xlabel=r"$\epsilon$", ylabel=r"$\pi_\epsilon$", title="(b) optimal expenditure")
    a.legend()
    a = ax[1, 0]
    for col, lab in (("indep_eps0", r"$\Pi,\epsilon=0$"), ("indep_eps1", r"$\epsilon=1$"),
                     ("bern_eps0", r"$f_n,\epsilon=0$")):
        a.step(cov.x, cov[col], where="post", label=lab)
    a.set(xlabel="x", ylabel="I'(x)", title="(c) marginal coverage")
    a.legend()
    a = ax[1, 1]
    a.plot(hedge.p, hedge.delta_H_over_D0, label=r"$\delta H/D_0$")
    a.plot(hedge.p, hedge.c_delta_D_over_D0, label=r"$c\,\delta D/D_0$")
    a.axvspan(r0, 1.0, color="gray", alpha=0.15)
    a.set(xlabel="p", title="(d) gross hedging gain vs wealth shift")
    a.legend()
    fig.tight_layout()
    return fig


def run(n_cells: int, bern_n: int, eps_list: list[float]) -> dict:
    """Run the full experiment and return tables and metrics."""
    grid = make_grid(0.0, n_cells)
    bern = make_bernstein(bern_n)
    econ_i, econ_b = example_5_1(None), example_5_1(bern)
    sols_i, sols_b = solve_sweep(econ_i, grid, eps_list), solve_sweep(econ_b, grid, eps_list)
    exp_df = pd.DataFrame({"eps": eps_list, "pi_indep": [s["pi"] for s in sols_i],
                           "pi_bernstein": [s["pi"] for s in sols_b]})
    if eps_list == C.EX51_EPS:
        exp_df["pi_indep_paper"], exp_df["pi_bernstein_paper"] = PI_PAPER_INDEP, PI_PAPER_FN
    covs = {f"{k}_eps{int(e)}": coverage_summary(s) for k, sl in (("indep", sols_i), ("bern", sols_b))
            for e, s in zip(eps_list, sl) if e in (0.0, 1.0)}
    xs = np.linspace(0.1, C.EX51_X_BAR - 0.1, 40)
    cov = pd.DataFrame({"x": xs})
    for key, sl in (("indep", sols_i), ("bern", sols_b)):
        for e, s in zip(eps_list, sl):
            if e in (0.0, 1.0):
                cov[f"{key}_eps{int(e)}"] = np.interp(xs, *smooth_coverage(s))
    s0_b = sols_b[eps_list.index(0.0)]
    hedge = hedging_profile(econ_b, bern, s0_b)
    p_tab = np.linspace(0.0, 1.0, 101)
    cl = conditional_loss_table(bern, p_tab)
    return {"exp_df": exp_df, "cov": cov, "hedge": hedge, "cl": cl, "covs": covs, "bern": bern,
            "sols_i": sols_i, "sols_b": sols_b}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="coarse smoke run (degree 200, 400 cells); default is paper settings")
    args = ap.parse_args()
    t0 = time.time()
    n_cells, bern_n = (400, 200) if args.quick else (C.EX51_N_CELLS, C.EX51_BERN_N)
    res = run(n_cells, bern_n, list(C.EX51_EPS))
    exp_df, hedge = res["exp_df"], res["hedge"]
    cov_s = res["covs"]
    r0 = cov_s["bern_eps0"]["r0"]
    band = hedge[hedge.p >= r0]
    pick = lambda p0: hedge.iloc[int(np.argmin(np.abs(hedge.p - p0)))]
    metrics = {
        "bernstein_degree": bern_n, "n_cells": n_cells,
        "pi_indep": exp_df.pi_indep.tolist(), "pi_bernstein": exp_df.pi_bernstein.tolist(),
        "pi_indep_paper": PI_PAPER_INDEP, "pi_bernstein_paper": PI_PAPER_FN,
        "pi_indep_strictly_increasing": bool(np.all(np.diff(exp_df.pi_indep) > 0)),
        "pi_bernstein_strictly_decreasing": bool(np.all(np.diff(exp_df.pi_bernstein) < 0)),
        "pi_gap_at_eps1": float(abs(exp_df.pi_indep.iloc[-1] - exp_df.pi_bernstein.iloc[-1])),
        "coverage": cov_s, "r0_paper": 0.70, "I_prime_indep_eps0_paper": 0.74, "I_prime_eps1_paper": 1.0, "deductible_indep_paper": "2.95-3.1", "d_theta": 2.4,
        "hedging_gain_positive_on_0_1": bool(np.all(hedge.delta_H_over_D0[hedge.p < 1 - 1e-3] > 0)),
        "hedging_gain_below_wealth_shift_on_band": bool(np.all(band.gap[band.p < 1 - 1e-3] > 0)),
        "hedging_at_p": {f"{p}": {"dH_over_D0": float(pick(p).delta_H_over_D0),
                                  "c_dD_over_D0": float(pick(p).c_delta_D_over_D0),
                                  "paper": HEDGE_PAPER.get(p)} for p in (0.0, 0.4, 1.0)},
        "runtime_s": time.time() - t0,
    }
    save_table(exp_df, "exp6_expenditure")
    save_table(res["cov"], "exp6_coverage")
    save_table(hedge.iloc[::40], "exp6_hedging")
    save_table(res["cl"], "exp6_conditional_loss")
    save_metrics(metrics, "exp6_metrics")
    save_figure(make_figure(res["cl"], exp_df, res["cov"], hedge, r0), "exp6_figure6")
    print(exp_df.to_string())
    print({k: metrics[k] for k in ("pi_indep_strictly_increasing", "pi_bernstein_strictly_decreasing",
                                   "hedging_gain_positive_on_0_1", "hedging_gain_below_wealth_shift_on_band")})
    print(f"coverage: {cov_s}\nhedging: {metrics['hedging_at_p']}\nruntime {metrics['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
