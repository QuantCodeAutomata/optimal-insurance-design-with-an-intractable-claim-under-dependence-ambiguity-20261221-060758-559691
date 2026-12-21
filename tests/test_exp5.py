"""Tests of exp_5: terminal-layer scaling laws and eps^{7/4} welfare cost of Example 4.3 (small fast grids)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from exp import exp5_terminal_layer as E5

EPS = [2e-5, 1e-4, 1e-3, 1e-2]


@lru_cache(maxsize=None)
def _sweep():
    return E5.sweep(E5.grid_for(1, 200, 700), EPS)


def test_reference_constants():
    _, ref = _sweep()
    assert ref["z0"] == pytest.approx(0.5, abs=1e-6)
    assert ref["K0_top"] == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < ref["lambda0"] < 1.5 and ref["uprime_CE0"] > 0


def test_terminal_layer_scaling():
    df, _ = _sweep()
    assert (np.diff(df.s_eps) > 0).all() and (np.diff(df.L_s_eps) > 0).all()
    assert E5.loglog_slope(df.eps, df.s_eps) == pytest.approx(2.0, abs=0.2)
    assert E5.loglog_slope(df.eps, df.L_s_eps) == pytest.approx(0.25, abs=0.03)
    assert df.s_over_sasym.iloc[0] == pytest.approx(1.0, abs=0.4)
    assert np.allclose(df.L_s_eps, df.s_eps ** (1 / 8), rtol=0.1)


def test_welfare_cost_is_nonquadratic():
    df, _ = _sweep()
    assert (df.regret_R > 0).all() and (df.P_eps >= df.regret_R).all()
    slope = E5.loglog_slope(df.eps[:3], df.P_eps[:3])
    assert 1.5 < slope < 1.9
    assert (np.diff(df.P_over_eps2) < 0).all()
    assert df.P_over_eps2.iloc[0] > 3 * df.P_over_eps2.iloc[2]
    assert 0.4 < df.P_over_Pasym.iloc[0] < 1.2


def test_stable_and_naive_regret_agree_and_grid_converged():
    df, _ = _sweep()
    assert (abs(df.regret_naive - df.regret_R) / df.regret_R < 1e-3).all()
    fine, _ = E5.sweep(E5.grid_for(1, 400, 1400), [1e-3])
    assert fine.P_eps.iloc[0] == pytest.approx(df.P_eps.iloc[2], rel=0.05)
