"""exp_9: rank-dependent duality (Proposition 7.1, Theorem 7.2) on synthetic CARA instances."""
import numpy as np
import pytest

from data.generate_synthetic import section7_atom, section7_smooth
from src import rdu

P = np.linspace(0.0, 1.0, 4001)


def test_omega_is_probability_weighting_and_decreasing_in_eps() -> None:
    inst = section7_smooth()
    r = np.linspace(0.0, 1.0, 501)
    om = [rdu.omega(inst, e, r) for e in (0.0, 0.5, 1.0)]
    for o in om:
        assert o[0] == pytest.approx(0.0, abs=1e-12) and o[-1] == pytest.approx(1.0, abs=1e-9)
        assert np.all(np.diff(o) > 0)
    assert np.all(om[1] <= om[0] + 1e-12) and np.all(om[2] <= om[1] + 1e-12)


@pytest.mark.parametrize("inst", [section7_smooth(), section7_atom()])
def test_premium_and_rdu_value_identities(inst: rdu.RduInstance) -> None:
    k = lambda p: np.minimum(inst.q_x(p), 0.7)
    assert rdu.premium_p_form(inst, k, P) == pytest.approx(rdu.premium_r_form(inst, k, P), abs=1e-6)
    for eps in (0.0, 0.4):
        fp = rdu.value_p_form(inst, k, 1.0, P, eps)
        fr = rdu.value_rdu_form(inst, k, 1.0, P, eps)
        assert fr == pytest.approx(fp, rel=1e-3)


def test_full_insurance_condition_threshold_one_third_with_atom() -> None:
    inst = section7_atom()
    r = np.linspace(0.5, 1.0, 2001)
    slack = lambda e: ((1 + inst.theta) * r - inst.theta - rdu.omega(inst, e, r)).min()
    assert slack(0.3) < -1e-3 and slack(0.34) >= -1e-12


def test_convex_order_call_function_detects_spread() -> None:
    v, w = np.array([1.0, 3.0]), np.array([0.5, 0.5])
    t = np.linspace(0, 4, 401)
    gap, mean_gap = rdu.convex_order_gap(np.array([2.0]), np.array([1.0]), v, w, t)
    assert gap <= 1e-12 and mean_gap == 0.0
    gap_rev, _ = rdu.convex_order_gap(v, w, np.array([2.0]), np.array([1.0]), t)
    assert gap_rev > 0.1


def test_strassen_coupling_conditional_means_and_marginals() -> None:
    n = 30
    z = np.linspace(1.0, 3.0, n)
    h = 2.0 + 0.3 * np.sin(2 * np.pi * (np.arange(n) + 0.5) / n)
    pi = rdu.strassen_coupling(h, z)
    assert pi is not None
    assert np.allclose(pi.sum(1), 1.0 / n, atol=1e-8) and np.allclose(pi.sum(0), 1.0 / n, atol=1e-8)
    assert np.allclose(pi @ z * n, h, atol=1e-8)


def test_strassen_coupling_infeasible_outside_support() -> None:
    z = np.linspace(1.0, 3.0, 20)
    assert rdu.strassen_coupling(np.full(20, 5.0), z) is None
