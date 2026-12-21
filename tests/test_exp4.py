"""Tests of exp_4: tail-coverage phase transition of Example 4.2 (Corollary 4.5), small fast grids."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from data.generate_synthetic import example_4_2
from exp import exp4_tail_phase as E4
from src import config as C


@lru_cache(maxsize=None)
def _case(beta: float, eps: float) -> dict:
    return E4.run_case(beta, eps, E4.grid_for(1, 300, 900, 1e-10))


def test_indices():
    kap = E4.kappa_w_numeric()
    assert kap["local_slope"] == pytest.approx(1 - C.EX42_B_W ** 2, abs=0.01)
    assert kap["ratio_at_s2"] == pytest.approx(0.64, abs=0.03)
    idx = E4.indices_table().set_index("beta_Y")
    assert idx.beta_crit.iloc[0] == pytest.approx(1.5625)
    assert idx.loc[1.18, "nu"] == pytest.approx(1 / 1.18)
    assert idx.loc[1.18, "predicted_slope_one"] and not idx.loc[2.1, "predicted_slope_one"]
    assert idx.loc[1.18, "s_gamma_limit_numeric"] > 0 > idx.loc[2.1, "s_gamma_limit_numeric"]
    assert idx.loc[1.18, "s_gamma_limit_numeric"] == pytest.approx(idx.loc[1.18, "nu_minus_kappa"], abs=0.02)


def test_tail_slope_sign_below_and_above_beta_crit():
    below, above = _case(1.18, 0.1), _case(2.10, 0.1)
    assert below["tail_slope"] < 1e-3 and below["width"] > 1.0
    assert above["tail_slope"] > 0.999 and above["width"] == 0.0
    assert below["I_at_xbar"] == pytest.approx(3.3, abs=0.15)
    assert above["I_at_xbar"] == pytest.approx(above["I_at_3"], abs=1e-6)  # flat cap
    assert above["I_at_3"] == pytest.approx(1.15, abs=0.05)


def test_cap_at_eps_zero_for_any_beta():
    caps = [_case(b, 0.0)["I_at_xbar"] for b in (1.18, 2.10)]
    assert caps[0] == pytest.approx(caps[1], abs=1e-6)
    assert _case(1.18, 0.0)["width"] == 0.0
    assert caps[0] == pytest.approx(0.83, abs=0.06)


def test_terminal_width_shrinks_with_eps():
    widths = [_case(1.30, e)["width"] for e in (0.25, 0.08, 0.02, 0.005)]
    assert all(a > b > 0 for a, b in zip(widths, widths[1:]))
    assert _case(1.30, 0.25)["I_at_xbar"] == pytest.approx(3.9, abs=0.1)
    assert _case(1.30, 0.005)["I_at_xbar"] == pytest.approx(1.05, abs=0.05)


def test_width_grid_convergence():
    coarse = E4.run_case(1.30, 0.02, E4.grid_for(1, 150, 450, 1e-10))
    fine = E4.run_case(1.30, 0.02, E4.grid_for(1, 600, 1800, 1e-10))
    assert abs(coarse["width"] - fine["width"]) < 0.02
    assert fine["width"] == pytest.approx(0.73, abs=0.03)


def test_economy_indices_from_model():
    econ = example_4_2(1.18)
    assert econ.extra["kappa_W"] == pytest.approx(0.64)
    assert econ.extra["nu"] == pytest.approx(C.EX42_ETA / 1.18)
