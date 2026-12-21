"""Tests of exp_6: Bernstein copula properties and opposite expenditure responses (Theorem 5.7, Example 5.1)."""
from __future__ import annotations

import numpy as np
import pytest

from exp.exp6_bernstein import coverage_summary, make_bernstein, run
from src.bernstein import BernsteinCopula

ETAS = np.array([1.0, 2.0])


@pytest.fixture(scope="module")
def bern() -> BernsteinCopula:
    return make_bernstein()


@pytest.mark.parametrize("n", [100, 800])
def test_uniform_marginals_and_positive_density(n: int) -> None:
    b = BernsteinCopula(n, 0.56, 0.008, ETAS)
    grid = np.linspace(0.0, 1.0, 201)
    dens = b.density(grid, grid)
    assert dens.min() >= 0.008 - 1e-12
    np.testing.assert_allclose(b.marginal_p(grid), 1.0, atol=1e-10)
    inner = np.linspace(0.02, 0.98, 25)
    np.testing.assert_allclose(b.marginal_v(inner, n_p=6000), 1.0, atol=2e-3)


def test_kernel_and_tail_integral_match_quadrature(bern: BernsteinCopula) -> None:
    v = (np.arange(20000) + 0.5) / 20000
    for p in (0.2, 0.58, 0.9):
        f = bern.density(np.array([p]), v)[0]
        for l, eta in enumerate(ETAS):
            np.testing.assert_allclose(bern.kernel(l, np.array([p]))[0], (f * np.exp(eta * v)).mean(), rtol=1e-6)
    pq = (np.arange(100000) + 0.5) / 100000
    for l in range(2):
        tail = bern.kernel(l, pq[pq > 0.9]).sum() / 100000
        np.testing.assert_allclose(bern.tail_cum(l, np.array([0.1]))[0], tail, rtol=1e-6)
        total = bern.tail_cum(l, np.array([1.0]))[0]
        np.testing.assert_allclose(total, np.expm1(ETAS[l]) / ETAS[l], rtol=1e-9)  # uniform V marginal


def test_conditional_loss_profile_of_figure_6a(bern: BernsteinCopula) -> None:
    low = bern.cond_mean(np.array([0.0, 0.2, 0.4]))
    np.testing.assert_allclose(low, 0.28, atol=0.005)
    high = np.array([0.6, 0.8, 1.0])
    np.testing.assert_allclose(bern.cond_mean(high), high, atol=0.015)


@pytest.fixture(scope="module")
def res() -> dict:
    return run(500, 800, [0.0, 0.5, 1.0])


def test_opposite_expenditure_responses(res: dict) -> None:
    df = res["exp_df"]
    assert np.all(np.diff(df.pi_indep) > 0)
    assert np.all(np.diff(df.pi_bernstein) < 0)
    assert abs(df.pi_indep.iloc[-1] - df.pi_bernstein.iloc[-1]) < 1e-9
    assert df.pi_indep.iloc[0] == pytest.approx(0.285, abs=0.01)
    assert df.pi_bernstein.iloc[0] == pytest.approx(0.505, abs=0.01)


def test_deductible_then_strict_coinsurance(res: dict) -> None:
    for sols in (res["sols_i"], res["sols_b"]):
        for sol in sols:
            c = coverage_summary(sol)
            assert c["deductible"] > 2.4 - 1e-6  # above d_theta
            assert 0.0 < c["I_prime_min_above"] and c["I_prime_max_above"] < 1.0
    assert coverage_summary(res["sols_i"][0])["I_prime_at_x3.5"] == pytest.approx(0.74, abs=0.01)
    assert coverage_summary(res["sols_i"][-1])["I_prime_at_x3.5"] > 0.99


def test_gross_hedging_gain_positive_but_below_wealth_shift(res: dict) -> None:
    h = res["hedge"]
    interior = h[(h.p > 0) & (h.p < 0.999)]
    assert (interior.delta_H_over_D0 > 0).all()
    r0 = coverage_summary(res["sols_b"][0])["r0"]
    band = interior[interior.p >= r0]
    assert (band.gap > 0).all()
    at0 = h.iloc[0]
    assert at0.delta_H_over_D0 == pytest.approx(0.0155, abs=0.001)
    assert at0.c_delta_D_over_D0 == pytest.approx(0.0245, abs=0.001)
