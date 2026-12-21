"""Tests of exp_11: Prelec pricing tail flip of Example D.3 (small fast grids)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from exp import exp11_prelec_flip as E11
from src import config as C


@lru_cache(maxsize=None)
def _case(c: float, eps: float) -> dict:
    return E11.run_case(c, eps, E11.grid_for(1, 300, 750))


def test_indices():
    idx = E11.indices_table().set_index("c")
    assert np.allclose(idx.kappa_P_r1e6, 1.0, atol=2e-3)
    assert np.allclose(idx.nu_r1e6, 1.0, atol=2e-3)
    assert idx.Qprime_positive.all() and idx.fd_sign_check.all()
    assert np.isfinite(idx.H_Y_1).all() and (idx.kernel_consistency_err < 1e-9).all()
    assert (idx["dw_formula_vs_direct_err"] < 1e-9).all()


def test_product_dichotomy():
    r_hi = np.array([1e3, 1e5])
    for c in (0.35, 0.55, 0.90):
        lp = E11.log_product(c, r_hi)
        assert lp[1] < lp[0] < -3
    lp = E11.log_product(1.5, r_hi)
    assert lp[1] > lp[0] > 0
    boundary = E11.log_product(C.EXD3_BETA, np.array([1e2, 1e6, 1e12]))
    assert (np.diff(boundary) < 0).all()


@pytest.mark.parametrize("c, paper", [(0.35, 1.45), (0.55, 1.25), (0.90, 0.85)])
def test_terminal_slope_one_for_c_below_beta(c, paper):
    v = _case(c, 0.05)
    assert v["verdict"] == "slope-one terminal layer" and v["tail_retention_slope"] < 1e-6
    assert v["incr"] == pytest.approx(paper, abs=0.06)
    assert v["width"] == pytest.approx(v["incr"], abs=0.05)


def test_flat_cap_above_beta_and_eps0_cap():
    v = _case(1.5, 0.05)
    assert v["verdict"] == "flat cap" and v["incr"] < 1e-6
    assert v["I_at_3"] == pytest.approx(C.EXD3_PAPER_CAP_C15, abs=0.05)
    assert _case(1.5, 0.05)["I_at_xbar"] == pytest.approx(v["I_at_3"], abs=1e-6)
    for c in (0.35, 1.5):
        z = _case(c, 0.0)
        assert z["verdict"] == "flat cap" and z["I_at_xbar"] == pytest.approx(C.EXD3_PAPER_CAP_EPS0, abs=0.05)
