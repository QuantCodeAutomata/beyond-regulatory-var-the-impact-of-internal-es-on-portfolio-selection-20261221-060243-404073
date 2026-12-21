import numpy as np
import pytest

from src.arbitrage import NO_ARBITRAGE, NOT_APPLICABLE, STRONG_ARBITRAGE, boundary_m, classify, criterion_value

P, Q, R = 0.005, 0.025, 0.02


def test_boundary_solves_equality():
    sig = np.linspace(0.02, 0.4, 30)
    m = boundary_m(sig, P, Q, R)
    assert np.allclose(criterion_value(m, sig, P, Q), -R, atol=1e-10)


def test_classification_on_both_sides_of_boundary():
    s = np.array(0.2)
    mb = float(boundary_m(s, P, Q, R))
    assert classify(np.array(mb + 0.02), s, P, Q, R, 1e-10) == STRONG_ARBITRAGE
    assert classify(np.array(mb - 0.02), s, P, Q, R, 1e-10) == NO_ARBITRAGE
    assert classify(np.array(0.0), np.array(0.05), P, Q, R, 1e-10) == NOT_APPLICABLE


def test_criterion_decreases_in_m_and_matches_closed_forms():
    from src.risk_measures import lognormal_es, lognormal_var

    m, s = 0.1, 0.2
    a = float(criterion_value(m, s, P, Q))
    assert a == pytest.approx(max(lognormal_var(P, m, s**2), lognormal_es(Q, m, s**2)))
    assert criterion_value(m + 0.1, s, P, Q) < a
