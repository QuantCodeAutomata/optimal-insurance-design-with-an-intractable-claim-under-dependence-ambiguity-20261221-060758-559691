"""Tests of exp_3 (Example 4.1): full-insurance threshold, deductible path, counterfactual, Pareto points."""
from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import example_4_1
from exp import exp3_full_insurance as e3
from src import closed_forms as cf

N = 400


@pytest.fixture(scope="module")
def econ():
    return example_4_1()


def test_first_dollar_ratio_crosses_loading_at_one_third(econ):
    for eps in (0.0, 0.2, 0.5, 1.0):
        assert e3.first_dollar_ratio(econ, eps) == pytest.approx(1.0 + 0.6 * eps, abs=1e-10)
    assert e3.first_dollar_ratio(econ, 1.0 / 3.0) == pytest.approx(1.0 + econ.theta, abs=1e-10)
    assert e3.first_dollar_ratio(econ, 0.3) < 1.0 + econ.theta < e3.first_dollar_ratio(econ, 0.4)


def test_closed_form_deductible_path():
    assert cf.deductible_ex41(0.0) == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert cf.deductible_ex41(0.2) == pytest.approx(0.1486, abs=1e-4)
    assert cf.deductible_ex41(1.0 / 3.0) == 0.0
    ds = [cf.deductible_ex41(e) for e in np.linspace(0, 1.0 / 3.0, 20)]
    assert np.all(np.diff(ds) < 0)
    assert cf.expenditure_ex41(0.0) == pytest.approx(2.0 / 15.0)
    assert cf.expenditure_ex41(0.5) == pytest.approx(0.3)


def test_discrete_solver_reproduces_threshold_and_deductible(econ):
    df = e3.solve_sweep(econ, [0.0, 0.2, 0.3, 1.0 / 3.0, 0.5, 1.0], N)
    assert df.abs_err_d.max() < 2e-3
    assert df.cs_residual.max() < 1e-7
    assert (df.full_insurance_numeric == df.full_insurance_theory).all()
    assert (df.premium_numeric - df.premium_closed_form).abs().max() < 1e-3
    assert df.d_numeric.iloc[0] == pytest.approx(1.0 / 3.0, abs=2e-3)


def test_no_full_insurance_without_zero_loss_atom(econ):
    cfe = e3.counterfactual_econ(econ)
    df = e3.solve_sweep(cfe, [0.0, 0.5, 1.0], N)
    assert (df.d_numeric > 0.1).all()
    assert not df.full_insurance_numeric.any()
    assert e3.first_dollar_ratio(cfe, 1.0) < 1.0 + cfe.theta


def test_pareto_points_and_zero_exposure(econ):
    c0, adv, pi = e3.ce_pair(1.0 / 3.0, econ, N)
    assert (c0, adv) == pytest.approx((0.4925, 0.4118), abs=2e-4)
    assert pi == pytest.approx(2.0 / 15.0)
    fc0, fadv, _ = e3.ce_pair(0.0, econ, N)
    assert fc0 == pytest.approx(0.7 - np.log(1.25), abs=1e-9)
    assert fc0 == pytest.approx(fadv, abs=1e-9)  # full insurance has zero dependence exposure
    d_c0, d_adv, _ = e3.ce_pair(0.6, econ, N)
    assert d_c0 < c0 and d_adv < adv  # a deductible above 1/3 is Pareto dominated
    assert c0 > fc0 and adv < fc0  # the optimum at eps = 0 trades exposure for reference CE
