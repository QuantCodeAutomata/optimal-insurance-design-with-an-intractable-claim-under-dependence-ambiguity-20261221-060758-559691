"""Tests of exp_8: DARA transition to full insurance without a no-loss atom (Example D.2)."""
from __future__ import annotations

import numpy as np
import pytest

from exp.exp8_dara_full_insurance import (condition_518, critical_radius, m_quadrature, make_economy,
                                          sign_pattern, solve_sweep, theorem41_profiles)
from src import closed_forms as cf
from src.model import make_grid

EPS = [0.0, 0.12, 0.26, 0.5, 1.0]


@pytest.fixture(scope="module")
def econ():
    return make_economy()


@pytest.fixture(scope="module")
def sweep(econ):
    return solve_sweep(econ, make_grid(0.0, 400), EPS)


def test_marginal_utility_closed_form(econ) -> None:
    for k in (0.0, 0.3, 0.5):
        assert m_quadrature(econ, k) == pytest.approx(float(cf.m_d2(k)), rel=1e-12)


def test_reference_optimum_is_proportional_coinsurance(sweep) -> None:
    df, sols = sweep
    s0 = sols[0.0]
    assert np.max(np.abs(s0["I"] - 0.5 * s0["x"])) < 1e-6  # K_0 = p/2
    assert df.pi.iloc[0] == pytest.approx(cf.pi0_d2(), abs=1e-6)
    assert np.max(np.abs(s0["residual"])) < 1e-8


def test_critical_radius_and_sign_pattern(econ) -> None:
    prof = theorem41_profiles(econ, 801)
    eps_full = critical_radius(prof)
    assert eps_full == pytest.approx(0.42, abs=0.01)
    pat = sign_pattern(prof, [0.0, 0.2, eps_full + 1e-3, 1.0]).set_index("eps")
    assert pat.min_s_minus_c.iloc[0] < 0 and pat.min_s_minus_c.iloc[1] < 0
    assert pat.min_s_minus_c.iloc[2] >= -1e-9 and pat.min_s_minus_c.iloc[3] > 0


def test_transition_to_full_insurance_and_locked_expenditure(econ, sweep) -> None:
    df, sols = sweep
    pibar = 2.0 * econ.extra["pi0"]
    for e in (0.5, 1.0):
        assert np.max(np.abs(sols[e]["I"] - sols[e]["x"])) < 1e-4  # full insurance beyond eps_full
        assert df.pi[e] == pytest.approx(pibar, abs=1e-4)
    assert df.I_at_x1[0.12] == pytest.approx(0.71, abs=0.01)
    assert df.I_at_x1[0.26] == pytest.approx(0.86, abs=0.01)
    assert df.coverage_at_x0[0.0] == pytest.approx(0.5, abs=1e-4)
    assert 0.5 < df.coverage_at_x0[0.12] < df.coverage_at_x0[0.26] < 1.0
    assert 0.0 < df.exposure_utility[0.26] < df.exposure_utility[0.12] < df.exposure_utility[0.0]
    assert df.exposure_utility[0.5] == pytest.approx(0.0, abs=1e-6)


def test_condition_518_gives_dominance_and_monotone_expenditure(econ, sweep) -> None:
    c = condition_518(econ)
    assert c["lhs_gt_2"] and c["rhs_lt_1"]
    df, sols = sweep
    assert np.all(np.diff(df.pi) >= -1e-9)
    for s in sols.values():
        assert np.all(s["I"] >= sols[0.0]["I"] - 1e-7)
