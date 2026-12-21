import numpy as np
import pytest

from data.generate_synthetic import simulate_black_scholes_returns, simulate_multivariate_lognormal_returns
from src import config as C
from src.case_study import (
    d_statistic,
    delta_eel,
    delta_i,
    delta_r,
    solve_var_optimal,
    solve_ve_optimal,
    tail_probability_difference,
)
from src.empirical_study import annualized_moments, covariance_from_upper, table3_moments
from src.multiasset_opt import solve_multiasset
from src.risk_measures import es_empirical, var_empirical
from src.scenario_market import ScenarioMarket


def test_d_statistic_equals_integral_of_cdf_difference():
    rng = np.random.default_rng(0)
    x_ve, x_var = rng.normal(0, 1, 5000), rng.normal(0.1, 1.1, 5000)
    u = np.linspace(-1.2, -0.4, 4001)
    integral = np.trapz(tail_probability_difference(x_ve, x_var, u), u) / 0.8
    assert d_statistic(x_ve, x_var, -1.2, -0.4) == pytest.approx(integral, abs=2e-4)


def test_delta_eel_zero_for_identical_samples_and_signed():
    x = np.random.default_rng(1).normal(size=1000)
    assert delta_eel(x, x, -0.4) == 0.0
    assert delta_eel(x - 1.0, x, -0.4) > 0.0


def test_delta_r_delta_i_definitions():
    assert delta_r(-2.1, -2.0) == pytest.approx(-0.05)
    assert delta_i(1.0, -0.2, 0.5) == pytest.approx((1.0 + 0.2 - 0.5) / 0.5)
    assert delta_i(0.0, 0.0, 1.0) == 0.0  # clipped at zero


def test_table3_moments_are_valid_covariances():
    for half in ("H1", "H2"):
        mean, cov = table3_moments(half)
        assert mean.shape == (5,) and np.allclose(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > -1e-3
    assert table3_moments("H1")[0][0] == pytest.approx(0.4697)
    assert table3_moments("H1")[1][0, 0] == pytest.approx(0.8898)


def test_covariance_from_upper_roundtrip_and_validation():
    m = covariance_from_upper((1.0, 0.5, 2.0), 2)
    assert np.allclose(m, [[1.0, 0.5], [0.5, 2.0]])
    with pytest.raises(ValueError):
        covariance_from_upper((1.0, 2.0), 2)


def test_annualized_moments_scale_by_days():
    import pandas as pd
    r = pd.DataFrame(np.random.default_rng(2).normal(0.001, 0.01, (300, 2)))
    mean, cov = annualized_moments(r, 252)
    assert mean == pytest.approx(r.mean().to_numpy() * 252)
    assert cov == pytest.approx(r.cov().to_numpy() * 252)


def test_var_optimal_is_feasible_and_ve_not_better_in_var_than_var_optimal():
    ret = simulate_black_scholes_returns(
        50_000, C.BS_RISK_FREE, np.array(C.BS_LAMBDA), np.array(C.BS_SIGMA), C.BS_HORIZON, seed=3
    )
    market = ScenarioMarket(ret, C.BS_RISK_FREE, C.BS_VAR_LEVEL)
    sv = solve_var_optimal(market, 0.10, -1.0, 2.0, 0.01)
    se = solve_ve_optimal(market, 0.10, 0.05, 0.0, -0.20, -1.0, 2.0, 0.01)
    assert sv.slack >= -1e-9 and se.slack >= -1e-9
    var_v = var_empirical(market.payoff(sv.pi), C.BS_VAR_LEVEL)
    var_e = var_empirical(market.payoff(se.pi), C.BS_VAR_LEVEL)
    assert var_v <= var_e + 1e-9  # pi*_V minimizes VaR over the same feasible set


def test_multiasset_solution_satisfies_constraints():
    mean = np.array([0.3, 0.0, 0.1])
    cov = np.diag([0.2, 0.001, 0.05])
    ret = simulate_multivariate_lognormal_returns(40_000, mean, cov, seed=4)
    upper = np.array([0.5, 1.0, 0.5])
    sol = solve_multiasset(ret, upper, 0.05, 0.005, 0.05, 0.0, -0.05, n_starts=3, window=40, search_n=20_000, seed=1)
    assert sol.pi.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.abs(sol.pi) <= upper + 1e-9)
    assert sol.mean >= 0.05 - 1e-6
    x = ret @ sol.pi
    assert sol.risk == pytest.approx(max(var_empirical(x, 0.005), es_empirical(x, 0.05) + 0.05))
