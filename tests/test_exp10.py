"""Tests of exp_10: comparative statics on the common baseline of Appendix D.4."""
from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import example_d4
from exp.exp10_comparative_statics import build_economy, default_grid, expected_loss, panel_a, solve_pi
from src import config as C
from src.evaluate import solve_economy

GRID = default_grid(0.25)


@pytest.fixture(scope="module")
def pa():
    return panel_a(GRID)


def test_baseline_mean_loss() -> None:
    assert expected_loss(build_economy("wang", None), GRID) == pytest.approx(1.125, abs=1e-3)


def test_cara_economy_matches_generator() -> None:
    mine = solve_economy(build_economy("wang", None), 0.5, GRID)
    ref = solve_economy(example_d4("wang", None, C.EXD4_TAU_Y), 0.5, GRID)
    assert mine["pi"] == pytest.approx(ref["pi"], abs=1e-9)


def test_panel_a_contract_shapes(pa) -> None:
    df, sols = pa
    d = df.set_index("distortion")
    ident = d.loc["identity", [f"I_x{k}" for k in range(1, 6)]].to_numpy()
    assert np.allclose(np.diff(ident), 1.0, atol=1e-6)  # straight deductible: slope one above it
    assert 0.0 < 1.0 - ident[0] < 1.0
    quad, expo = (d.loc[n, [f"I_x{k}" for k in range(1, 6)]].to_numpy() for n in ("quadratic", "exponential"))
    assert quad[0] < 1e-6 and expo[0] < 1e-6  # positive deductible, then strict coinsurance
    assert np.all(np.diff(quad[1:]) < 1.0 - 1e-3) or np.all(np.diff(quad[1:]) <= 1.0 + 1e-6)
    assert quad[2] == pytest.approx(1.75, abs=0.05) and expo[2] == pytest.approx(1.0, abs=0.05)
    wang = d.loc["wang", [f"I_x{k}" for k in range(1, 6)]].to_numpy()
    assert wang[2] == pytest.approx(wang[3], abs=1e-6) == pytest.approx(wang[4], abs=1e-6)  # terminal cap
    assert wang[2] == pytest.approx(1.6, abs=0.1)
    assert np.all(df.cs_residual < 1e-7)
    assert d.loc["identity", "pi"] > d.loc["quadratic", "pi"] > d.loc["exponential", "pi"]


def test_expenditure_wealth_sensitivity_and_cara_invariance() -> None:
    pi = {w: [solve_pi(build_economy("wang", w), e, GRID) for e in (0.0, 1.0)] for w in (1.5, 3.0, 6.0)}
    assert pi[1.5][0] > pi[3.0][0] > pi[6.0][0]  # DARA: expenditure decreasing in wealth
    assert pi[1.5][1] > pi[3.0][1] > pi[6.0][1]
    assert all(p[1] > p[0] for p in pi.values())  # ambiguity raises expenditure
    cara = [solve_pi(build_economy("wang", None), e, GRID) for e in (0.0, 1.0)]
    cara_other_wealth = build_economy("wang", None)
    cara_other_wealth.varpi = 10.0
    assert solve_pi(cara_other_wealth, 1.0, GRID) == pytest.approx(cara[1], abs=1e-8)
    assert cara[0] == pytest.approx(0.52, abs=0.03) and cara[1] == pytest.approx(1.28, abs=0.03)
    assert pi[3.0][0] == pytest.approx(0.79, abs=0.03) and pi[3.0][1] == pytest.approx(1.51, abs=0.03)


def test_dispersion_panel() -> None:
    lo, hi = (solve_pi(build_economy("wang", None, t), 1.0, GRID) for t in (0.5, 1.5))
    assert hi > lo
    flat = [solve_pi(build_economy("wang", None, t), 0.0, GRID) for t in (0.5, 1.5)]
    assert flat[0] == pytest.approx(flat[1], abs=1e-8)  # CARA + independence: dispersion-invariant
