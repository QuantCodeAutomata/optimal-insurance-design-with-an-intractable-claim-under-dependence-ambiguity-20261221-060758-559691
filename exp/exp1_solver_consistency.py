"""exp_1: convex discretisation solver and its consistency validation (Appendix C, Proposition C.1).

Benchmarks: Example 4.1 (straight deductible, closed form) and Example D.1 (deductible with 3/4 coinsurance).
Run: python -m exp.exp1_solver_consistency
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.generate_synthetic import example_4_1, example_d1
from src import closed_forms as cf
from src import config as C
from src.consistency import (continuum_value, discrete_value, expected_marginal_utility_bound,
                             full_insurance_premium, loglog_slope, slopes_of_retention, sup_error)
from src.evaluate import solve_economy
from src.model import build_disc, make_grid
from src.reporting import save_metrics, save_table
from src.solver import log_objective, solve_slopes_cvxpy


def _case(label: str, econ, eps: float, n: int, K_exact, pi_exact: float) -> dict:
    grid = make_grid(econ.m0, n)
    sol = solve_economy(econ, eps, grid)
    disc = sol["disc"]
    s_k = slopes_of_retention(disc, K_exact)
    err_f = abs(discrete_value(disc, s_k) - continuum_value(econ, eps, grid, K_exact, pi_exact))
    h = float(np.max(-np.diff(grid)))
    bound = expected_marginal_utility_bound(disc, full_insurance_premium(disc)) * h
    return {"example": label, "eps": eps, "n": n, "h": h, "sup_err_K": sup_error(sol["x"], sol["K"], K_exact),
            "premium_err": abs(sol["pi"] - pi_exact), "cs_residual": sol["residual"],
            "value_consistency_err": err_f, "C_h_bound": bound}


def _ex41_case(eps: float, n: int) -> dict:
    d_star = cf.deductible_ex41(eps)
    return _case("4.1", example_4_1(), eps, n, lambda x: np.minimum(x, d_star), cf.expenditure_ex41(eps))


def _exd1_case(eps: float, n: int) -> dict:
    econ = example_d1()
    r = cf.root_d1(eps)
    K_exact = lambda x: np.where(x <= 4 * r, x, 3 * r + x / 4.0)
    return _case("D.1", econ, eps, n, K_exact, cf.expenditure_d1(r, econ.theta))


def _cvxpy_check(n: int = 100, eps: float = 0.2) -> dict:
    """Agreement of the projected-Newton optimum with an independent cvxpy log-sum-exp solve."""
    econ = example_4_1()
    grid = make_grid(econ.m0, n)
    d = build_disc(econ, grid, eps)
    s_newton = solve_economy(econ, eps, grid)["slopes"]
    s_cvx = solve_slopes_cvxpy(d)
    return {"cvxpy_obj_gap": abs(log_objective(d, s_cvx) - log_objective(d, s_newton)),
            "cvxpy_max_slope_diff": float(np.max(np.abs(s_cvx - s_newton)))}


def main() -> None:
    rows = [_ex41_case(eps, n) for eps in C.EXP1_EPS for n in C.EXP1_MESHES]
    rows += [_exd1_case(eps, 2 * (n // 2)) for eps in C.EXD1_EPS for n in C.EXP1_MESHES]
    df = pd.DataFrame(rows)
    save_table(df, "exp1_mesh_convergence")
    orders = []
    for (ex, eps), g in df.groupby(["example", "eps"]):
        orders.append({"example": ex, "eps": eps, "order_sup_err_K": loglog_slope(g.h, g.sup_err_K),
                       "order_value_err": loglog_slope(g.h, g.value_consistency_err),
                       "max_cs_residual": g.cs_residual.max(),
                       "max_ratio_value_err_to_Ch": float((g.value_consistency_err / g.C_h_bound).max())})
    odf = pd.DataFrame(orders)
    save_table(odf, "exp1_convergence_orders")
    metrics = _cvxpy_check()
    metrics["max_cs_residual_all"] = float(df.cs_residual.max())
    save_metrics(metrics, "exp1_metrics")
    print(odf.to_string())
    print(metrics)


if __name__ == "__main__":
    main()
