"""Adjusted VaR-ES arbitrage classification for the lognormal one-asset market (paper Cor. 3.6, Ex. 3.7)."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

NO_ARBITRAGE = 0
ARBITRAGE_NOT_STRONG = 1
STRONG_ARBITRAGE = 2
NOT_APPLICABLE = -1  # mu_1 <= r: outside the setting of Ex. 3.7


def criterion_value(m: np.ndarray, sigma: np.ndarray, p: float, q: float) -> np.ndarray:
    """A(m, sigma) = max{1 - exp(m + sigma Phi^{-1}(p)), 1 - exp(m + sigma^2/2) Phi(Phi^{-1}(q) - sigma)/q}.

    Equals max{VaR_p(R^1), ES_q(R^1)} for 1 + R^1 ~ LN(m, sigma^2) (Ex. 3.7).
    """
    m = np.asarray(m, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    var_term = 1.0 - np.exp(m + sigma * norm.ppf(p))
    es_term = 1.0 - np.exp(m + 0.5 * sigma**2) * norm.cdf(norm.ppf(q) - sigma) / q
    return np.maximum(var_term, es_term)


def classify(m: np.ndarray, sigma: np.ndarray, p: float, q: float, r: float, tol: float) -> np.ndarray:
    """Classify each (m, sigma): strong arbitrage if A < -r, arbitrage without strong if |A + r| <= tol,
    no arbitrage if A > -r (Cor. 3.6 with pi = 1/(mu_1 - r) > 0); NOT_APPLICABLE where mu_1 <= r.
    """
    a = criterion_value(m, sigma, p, q)
    out = np.full(a.shape, NO_ARBITRAGE, dtype=int)
    out[a < -r - tol] = STRONG_ARBITRAGE
    out[np.abs(a + r) <= tol] = ARBITRAGE_NOT_STRONG
    mu1 = np.exp(np.asarray(m, dtype=float) + 0.5 * np.asarray(sigma, dtype=float) ** 2) - 1.0
    out[mu1 <= r] = NOT_APPLICABLE
    return out


def boundary_m(sigma: np.ndarray, p: float, q: float, r: float) -> np.ndarray:
    """Smallest m with A(m, sigma) = -r, i.e. the lower edge of the strong-arbitrage region.

    A is strictly decreasing in m and A <= -r iff both terms are <= -r, so the boundary is the larger of
    the two single-term solutions.
    """
    sigma = np.asarray(sigma, dtype=float)
    m_var = np.log(1.0 + r) - sigma * norm.ppf(p)
    m_es = np.log((1.0 + r) * q / norm.cdf(norm.ppf(q) - sigma)) - 0.5 * sigma**2
    return np.maximum(m_var, m_es)
