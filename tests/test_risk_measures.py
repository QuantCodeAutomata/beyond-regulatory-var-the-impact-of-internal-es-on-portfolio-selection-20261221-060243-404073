import numpy as np
import pytest

from data.generate_synthetic import simulate_lognormal_returns
from src.risk_measures import (
    adjusted_var_es,
    es_curve_from_tail,
    es_empirical,
    lognormal_es,
    lognormal_var,
    var_empirical,
)


def test_var_es_on_uniform_grid():
    x = np.arange(1.0, 101.0)  # 1..100
    assert var_empirical(x, 0.05) == pytest.approx(-5.0)
    assert es_empirical(x, 0.05) == pytest.approx(-3.0)  # mean of 1..5
    assert es_empirical(x, 0.025) == pytest.approx(-(1 + 2 + 2.5 * 0 + 0.5 * 3) / 2.5)


def test_es_dominates_var_and_is_monotone_in_level():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000)
    assert es_empirical(x, 0.05) >= var_empirical(x, 0.05)
    assert es_empirical(x, 0.01) >= es_empirical(x, 0.05) >= es_empirical(x, 0.10)


def test_cash_additivity_and_positive_homogeneity():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(5000)
    assert var_empirical(x + 0.3, 0.05) == pytest.approx(var_empirical(x, 0.05) - 0.3)
    assert es_empirical(2 * x, 0.05) == pytest.approx(2 * es_empirical(x, 0.05))


def test_tail_curve_matches_direct_es():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(10000)
    tail = np.sort(x)[:1100]
    qs = np.array([0.005, 0.02, 0.05, 0.1])
    out = es_curve_from_tail(tail, x.size, qs)
    for q, v in zip(qs, out):
        assert v == pytest.approx(es_empirical(x, q))


def test_adjusted_var_es_is_max_of_components():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(10000)
    v = adjusted_var_es(x, 0.01, 0.05, 0.02, -0.1)
    assert v == pytest.approx(max(var_empirical(x, 0.01) - 0.02, es_empirical(x, 0.05) + 0.1))
    assert adjusted_var_es(x, 0.05, 0.05, 0.0, -0.1) == pytest.approx(es_empirical(x, 0.05) + 0.1)
    with pytest.raises(ValueError):
        adjusted_var_es(x, 0.05, 0.01, 0.0, 0.0)


def test_lognormal_closed_forms_match_monte_carlo():
    r = simulate_lognormal_returns(1_000_000, 0.15, 0.1, seed=5)
    assert lognormal_var(0.01, 0.15, 0.1) == pytest.approx(var_empirical(r, 0.01), abs=3e-3)
    assert lognormal_es(0.05, 0.15, 0.1) == pytest.approx(es_empirical(r, 0.05), abs=3e-3)


def test_level_validation():
    with pytest.raises(ValueError):
        var_empirical(np.arange(10.0), 1.5)
