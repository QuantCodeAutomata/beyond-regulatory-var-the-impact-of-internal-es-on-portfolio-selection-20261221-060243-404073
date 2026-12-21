import numpy as np
import pytest

from src import config as C
from src.lognormal_market import (
    LognormalMarket,
    epsilon_constraint_solution,
    es_critical_gamma,
    scalarization_grid_solution,
    scalarization_solution_set,
)


@pytest.fixture
def mkt() -> LognormalMarket:
    return LognormalMarket(C.E1_RISK_FREE, C.E1_LOG_MEAN, C.E1_LOG_VAR, C.E1_VAR_LEVEL, C.E1_ES_LEVEL)


def test_paper_constants(mkt):
    assert mkt.excess_mean == pytest.approx(0.201, abs=1e-3)
    assert mkt.var_const == pytest.approx(0.46, abs=5e-3)
    assert mkt.es_const == pytest.approx(0.41, abs=2e-3)


def test_es_scalarization_jumps_at_critical_gamma(mkt):
    g = es_critical_gamma(mkt)
    assert g == pytest.approx(0.33, abs=2e-3)
    assert scalarization_solution_set(g - 0.01, mkt, "es", 0.01, 0.0) == (1.0, 1.0)
    assert scalarization_solution_set(g + 0.01, mkt, "es", 0.01, 0.0) == (0.0, 0.0)
    assert scalarization_solution_set(g, mkt, "es", 0.01, 0.0) == (0.0, 1.0)


def test_ve_scalarization_has_unique_interior_solution(mkt):
    lo, hi = scalarization_solution_set(0.32, mkt, "ve", 0.01, 0.0)
    assert lo == hi
    assert lo == pytest.approx((0.01 - 0.0) / (mkt.var_const - mkt.es_const))
    assert 0 < lo < 1
    assert scalarization_solution_set(0.29, mkt, "ve", 0.01, 0.0) == (1.0, 1.0)


@pytest.mark.parametrize("gamma", [0.15, 0.31, 0.32, 0.35, 0.45])
def test_exact_and_grid_scalarization_agree(mkt, gamma):
    for kind in ("es", "ve"):
        exact = scalarization_solution_set(gamma, mkt, kind, 0.01, 0.0)
        grid = scalarization_grid_solution(gamma, mkt, kind, 0.01, 0.0, 2001)
        assert exact == pytest.approx(grid, abs=1e-3)


def test_epsilon_constraint_is_affine_and_equal_for_both_measures(mkt):
    nus = np.linspace(0, 0.2, 11)
    for kind in ("es", "ve"):
        sol = np.array([epsilon_constraint_solution(n, mkt, kind, 0.01, 0.0, 2001)[0] for n in nus])
        assert np.allclose(sol, nus / mkt.excess_mean)
        grid = np.array([epsilon_constraint_solution(n, mkt, kind, 0.01, 0.0, 2001)[1] for n in nus])
        assert np.allclose(sol, grid, atol=1e-3)


def test_unattainable_nu_raises(mkt):
    with pytest.raises(ValueError):
        epsilon_constraint_solution(0.5, mkt, "es", 0.01, 0.0, 101)
