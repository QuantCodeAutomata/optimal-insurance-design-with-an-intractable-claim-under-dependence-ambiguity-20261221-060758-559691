"""Tests for exp_2 (Example 3.1): premiums, KKT residual, BVP vs convex solve, regions, coinsurance rate."""
from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import example_3_1
from exp import exp2_multisegment as e2
from src import config as C

N_CELLS, N_BVP = 1000, 2000


@pytest.fixture(scope="module")
def results() -> dict[float, dict]:
    econ = example_3_1()
    return {eps: e2.analyse(econ, eps, N_CELLS, N_BVP) for eps in (0.0, 0.8, 1.0)}


def test_premium_increasing_and_close_to_paper(results):
    pi = [results[e]["sol"]["pi"] for e in (0.0, 0.8, 1.0)]
    assert pi[0] < pi[1] < pi[2]
    assert pi == pytest.approx([0.24, 0.69, 0.80], abs=0.01)


def test_kkt_residual_small(results):
    for r in results.values():
        assert r["sol"]["residual"] < 1e-8


def test_indemnity_feasible(results):
    for r in results.values():
        cov = r["cov"]
        assert cov.min() > -1e-8 and cov.max() < 1 + 1e-8
        assert np.all(r["sol"]["I"] >= -1e-8)


def test_eps0_constant_indemnity_after_deductible(results):
    r = results[0.0]
    x = r["sol"]["disc"].x_mid
    assert r["cov"][x > 1.0].max() < 1e-3
    assert r["sol"]["I"][-1] == pytest.approx(0.27, abs=0.01)


def test_eps1_multi_segment_structure(results):
    r = results[1.0]
    seq = [C_ for C_, _, _ in e2.segments(r["sol"]["disc"].x, r["code"], C.EX31_MIN_SEG_CELLS)]
    assert seq == [0, 2, 1, 0, 2, 0]  # deductible, full, coinsurance, retention, renewed full, cap


def test_double_obstacle_agrees_with_convex_solution(results):
    for r in results.values():
        assert r["dev_K"] < 2e-3
        assert r["bvp"]["info"]["minmax_residual"] < 1e-6


def test_coinsurance_rate_matches_hedging_gradient(results):
    for eps in (0.8, 1.0):
        dev = e2.coinsurance_deviation(results[eps])
        assert dev["n_interior_cells"] > 50
        assert dev["mean_abs_dev_interior"] < 5e-3


def test_eps08_paper_values(results):
    r = results[0.8]
    x, cov = r["sol"]["disc"].x_mid, r["cov"]
    assert r["sol"]["I"][np.searchsorted(r["sol"]["x"], 1.0)] == pytest.approx(0.43, abs=0.01)
    assert np.interp(1.0, x, cov) == pytest.approx(0.80, abs=0.01)
