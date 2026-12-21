"""exp_1: solver consistency (Proposition C.1) on the closed-form benchmarks."""
import numpy as np
import pytest

from exp.exp1_solver_consistency import _cvxpy_check, _exd1_case, _ex41_case
from src.consistency import loglog_slope


def test_example_4_1_error_shrinks_with_mesh_and_residual_vanishes() -> None:
    coarse, fine = _ex41_case(0.1, 50), _ex41_case(0.1, 200)
    assert fine["sup_err_K"] < coarse["sup_err_K"]
    assert fine["cs_residual"] < 1e-5


def test_example_d1_value_consistency_within_c_h_bound() -> None:
    row = _exd1_case(0.5, 200)
    assert row["value_consistency_err"] <= row["C_h_bound"]
    assert row["cs_residual"] < 1e-5


def test_example_d1_uniform_error_order_is_about_one_or_better() -> None:
    hs, errs = [], []
    for n in (100, 200, 400):
        row = _exd1_case(0.0, n)
        hs.append(row["h"]); errs.append(row["sup_err_K"])
    assert loglog_slope(np.array(hs), np.array(errs)) > 0.9


def test_newton_matches_cvxpy_objective() -> None:
    assert _cvxpy_check(n=60, eps=0.2)["cvxpy_obj_gap"] < 1e-6
