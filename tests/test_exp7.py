"""Tests of exp_7 (Example D.1): closed-form contract, optimality conditions, discrete cross-check."""
from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import example_d1
from exp import exp7_expenditure_contraction as e7
from src import closed_forms as cf


@pytest.fixture(scope="module")
def econ():
    return example_d1()


def test_root_and_monotone_contraction(econ):
    assert cf.root_d1(0.0) == 0.5
    eps = np.linspace(0, 1, 11)
    r = np.array([cf.root_d1(e) for e in eps])
    assert np.all(np.diff(r) > 0)
    for e, rr in zip(eps, r):
        assert cf.psi_d1(e, rr) == pytest.approx(cf.psi_d1(0.0, 0.5), abs=1e-11)
    pi = [cf.expenditure_d1(x, econ.theta) for x in r]
    assert np.all(np.diff(pi) < 0)
    assert 4 * r[-1] == pytest.approx(2.095, abs=5e-4) and pi[0] == pytest.approx(0.729, abs=5e-4) and pi[-1] == pytest.approx(0.670, abs=5e-4)
    assert cf.exposure_d1(0.0) == pytest.approx(0.1251, abs=1e-4) and cf.exposure_d1(1.0) == pytest.approx(0.1180, abs=1e-4)
    assert econ.theta == pytest.approx(0.1418, abs=1e-4)


def test_gamma_is_minus_one_and_kkt_conditions(econ):
    for eps in (0.0, 0.5, 1.0):
        g = e7.gamma_eps(econ, eps, np.linspace(0.52, 0.98, 30))
        assert np.allclose(g, -1.0, atol=1e-6)  # coinsurance rate 1 + gamma/(eta q) = 3/4 with q = 4
        k = e7.optimality_check(econ, eps, 2001)
        assert k["max_equality_residual_above_r"] < 1e-9
        assert k["max_ratio_below_r"] < 1.0
        assert k["min_neg_gamma_below_r"] > -1e-5
        assert k["psi_residual"] < 1e-3


def test_discrete_solver_matches_closed_form(econ):
    for eps in (0.0, 0.5, 1.0):
        nm = e7.numerical_solve(econ, eps, 400)
        assert nm["max_dev_I"] < 5e-3
        assert nm["rate_fit"] == pytest.approx(0.75, abs=2e-3)
        assert nm["attach_fit"] == pytest.approx(4 * cf.root_d1(eps), abs=5e-3)
        assert nm["sol"]["pi"] == pytest.approx(cf.expenditure_d1(cf.root_d1(eps), econ.theta), abs=2e-3)
        assert nm["sol"]["residual"] < 1e-7
        assert nm["max_cov_below_attach"] < 1e-3
