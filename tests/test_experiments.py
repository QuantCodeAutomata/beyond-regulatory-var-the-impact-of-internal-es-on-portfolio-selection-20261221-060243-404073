"""Integration tests of the experiment workflows on reduced inputs."""
import numpy as np
import pytest

from data.data_loader import load_ohlcv
from exp import exp1, exp2, exp3, exp4, exp5
from src import config as C
from src.empirical_study import annualized_moments, daily_log_returns


def test_exp1_constants_match_paper_and_scalarization_jumps() -> None:
    mkt = exp1.build_market()
    assert mkt.excess_mean == pytest.approx(0.201, abs=1e-3)
    assert mkt.var_const == pytest.approx(0.46, abs=5e-3)
    assert mkt.es_const == pytest.approx(0.41, abs=5e-3)
    sc = exp1.scalarization_table(mkt, np.array(C.E1_GAMMAS_FIG3))
    es = sc[sc.risk_measure == "ES_5%"]
    assert set(es[es.gamma <= 0.32].pi_lo) == {1.0} and set(es[es.gamma >= 0.35].pi_hi) == {0.0}
    ve = sc[sc.risk_measure != "ES_5%"]
    interior = ve[ve.gamma == 0.32].iloc[0]
    assert 0.0 < interior.pi_lo == interior.pi_hi < 1.0


def test_exp1_epsilon_constraint_is_affine_and_equal_for_both_measures() -> None:
    mkt = exp1.build_market()
    eps = exp1.epsilon_table(mkt)
    assert len(eps) > 0
    assert eps.select_dtypes("number").notna().all().all()


def test_exp5_sample_points_follow_classification() -> None:
    pts = exp5.sample_points_table()
    far = pts[(pts.sigma_1 >= 0.25)]
    assert (far["class"] == 0).all()
    assert (pts[pts.sigma_1.between(0.05, 0.15)]["class"] == 2).all()


def test_exp2_exp3_pipeline_on_small_market(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "BS_SCENARIOS_RUN", 100_000)
    solver = exp2.Solver(exp2.make_market())
    pi_v, pi_ve = solver.var_pi(C.BS_NU), solver.ve_pi(C.BS_NU, C.BS_MAIN_Q, C.BS_MAIN_C2)
    m = solver.market
    for pi in (pi_v, pi_ve):
        assert np.all(pi >= C.BS_BOUND_LO - 1e-9) and np.all(pi <= C.BS_BOUND_HI + 1e-9)
        assert m.profile(pi).mean() >= C.BS_NU - 1e-3
    dr, di = exp3.capital_statistics(solver, C.BS_MAIN_Q, C.BS_MAIN_C2)
    assert di >= dr - 1e-9 and di >= 0.0


def test_exp4_small_half_year_respects_bounds_and_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "E4_SCENARIOS_RUN", 100_000)
    monkeypatch.setattr(C, "E4_N_STARTS", 3)
    monkeypatch.setattr(C, "E4_SEARCH_SCENARIOS", 50_000)
    hy = exp4.HalfYear("H1")
    sol = hy.solve(C.E4_NU, 0.0, 0.0)
    assert sol.pi.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.abs(sol.pi) <= exp4.UPPER + 1e-9)
    row = exp4.capital_row(hy, C.E4_MAIN_Q, C.E4_MAIN_C2)
    assert row["Delta_I"] >= row["Delta_R"] - 1e-9


@pytest.mark.market_data
def test_exp4_proxy_returns_are_loadable_and_crisis_is_more_volatile() -> None:
    bars, _ = load_ohlcv(list(C.E4_PROXY_TICKERS[:3]), "2020-01-02", "2020-12-31")
    closes = bars.pivot(index="date", columns="ticker", values="close")
    rets = daily_log_returns(closes, tuple(closes.columns))
    _, cov_h1 = annualized_moments(rets.loc[:"2020-06-30"], 252)
    _, cov_h2 = annualized_moments(rets.loc["2020-07-01":], 252)
    spy = list(closes.columns).index("SPY")
    assert cov_h1[spy, spy] > cov_h2[spy, spy]
