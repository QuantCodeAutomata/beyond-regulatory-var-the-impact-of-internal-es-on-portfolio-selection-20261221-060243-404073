"""Value-at-Risk, Expected Shortfall and the adjusted VaR-ES (paper Sec. 2, Eq. (2.1)).

Sign convention of the paper: a risk measure is positive for losses, VaR_p(X) = -q_p(X), where q_p is the
lower p-quantile of the payoff X, and ES_q(X) = (1/q) * int_0^q VaR_u(X) du.
The adjusted VaR-ES is VE_{p,q}^{c1,c2}(X) = max{VaR_p(X) - c1, ES_q(X) - c2} for p < q; for p = q it is
ES_p(X) - c2 (footnote to Tab. 1).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {level}")


def var_empirical(x: np.ndarray, p: float) -> float:
    """Empirical VaR_p: minus the ceil(p*N)-th smallest outcome."""
    _check_level(p)
    n = x.shape[0]
    k = max(math.ceil(p * n - 1e-9), 1)
    return float(-np.partition(x, k - 1)[k - 1])


def es_empirical(x: np.ndarray, q: float) -> float:
    """Empirical ES_q: minus the average of the q*N smallest outcomes (fractional weight on the boundary)."""
    _check_level(q)
    n = x.shape[0]
    qn = q * n
    k = int(math.floor(qn + 1e-9))
    frac = qn - k
    if abs(frac) < 1e-9:
        frac = 0.0
    kk = min(k + 1, n)
    part = np.partition(x, kk - 1)[:kk]
    part = np.sort(part)
    total = part[:k].sum() + (frac * part[k] if frac > 0.0 and k < n else 0.0)
    return float(-total / qn)


def es_curve_from_tail(sorted_tail: np.ndarray, n: int, qs: np.ndarray) -> np.ndarray:
    """ES_q for several levels from the ascending-sorted lowest outcomes of a sample of size n.

    ``sorted_tail`` must contain at least floor(max(qs)*n)+1 smallest outcomes in ascending order.
    """
    csum = np.concatenate(([0.0], np.cumsum(sorted_tail)))
    out = np.empty(len(qs))
    for i, q in enumerate(qs):
        _check_level(float(q))
        qn = q * n
        k = int(math.floor(qn + 1e-9))
        frac = qn - k
        if abs(frac) < 1e-9:
            frac = 0.0
        total = csum[k] + (frac * sorted_tail[k] if frac > 0.0 else 0.0)
        out[i] = -total / qn
    return out


def adjusted_var_es(x: np.ndarray, p: float, q: float, c1: float, c2: float) -> float:
    """Adjusted VaR-ES VE_{p,q}^{c1,c2}(x) = max{VaR_p(x) - c1, ES_q(x) - c2} (p < q), ES_p(x) - c2 if p = q."""
    if q < p:
        raise ValueError("the adjusted VaR-ES requires p <= q")
    if q == p:
        return es_empirical(x, q) - c2
    return max(var_empirical(x, p) - c1, es_empirical(x, q) - c2)


def lognormal_var(p: float, m: float, s2: float) -> float:
    """VaR_p(R) for 1 + R ~ LN(m, s2): 1 - exp(m + sigma * Phi^{-1}(p)) (paper Ex. 3.7)."""
    _check_level(p)
    return 1.0 - math.exp(m + math.sqrt(s2) * norm.ppf(p))


def lognormal_es(q: float, m: float, s2: float) -> float:
    """ES_q(R) for 1 + R ~ LN(m, s2): 1 - exp(m + s2/2) * Phi(Phi^{-1}(q) - sigma) / q (paper Ex. 3.7)."""
    _check_level(q)
    sigma = math.sqrt(s2)
    return 1.0 - math.exp(m + 0.5 * s2) * norm.cdf(norm.ppf(q) - sigma) / q
