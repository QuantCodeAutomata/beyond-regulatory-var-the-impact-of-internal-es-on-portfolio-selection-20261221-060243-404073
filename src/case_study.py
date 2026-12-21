"""Statistics comparing a VE-optimal portfolio with the VaR-optimal portfolio (Sec. 5.1, 5.2 and 6).

Sign convention of the paper: VaR_p(X) = -q_p(X), so risk values of profitable portfolios can be negative.
"""
from __future__ import annotations

import numpy as np

from src.scenario_market import ScenarioMarket, Solution, solve_epsilon_constraint_2d


def solve_var_optimal(market: ScenarioMarket, nu: float, lo: float, hi: float, coarse_step: float) -> Solution:
    """pi*_V: minimizer of VaR_p(X_pi) subject to E[X_pi] >= nu (Sec. 5.1)."""
    return solve_epsilon_constraint_2d(market, market.risk_functional(0.0, 0.0, 0.0), nu, lo, hi, coarse_step)


def solve_ve_optimal(
    market: ScenarioMarket, nu: float, q: float, c1: float, c2: float, lo: float, hi: float, coarse_step: float
) -> Solution:
    """pi*(c2, q): minimizer of VE_{p,q}^{c1,c2}(X_pi) subject to E[X_pi] >= nu (Sec. 5.1)."""
    return solve_epsilon_constraint_2d(market, market.risk_functional(q, c1, c2), nu, lo, hi, coarse_step)


def tail_probability_difference(x_ve: np.ndarray, x_var: np.ndarray, u: np.ndarray) -> np.ndarray:
    """u -> P(X_ve <= u) - P(X_var <= u) from empirical distribution functions (Fig. 6)."""
    s_ve, s_var = np.sort(x_ve), np.sort(x_var)
    return (np.searchsorted(s_ve, u, side="right") - np.searchsorted(s_var, u, side="right")) / x_ve.size


def d_statistic(x_ve: np.ndarray, x_var: np.ndarray, a: float, b: float) -> float:
    """D(a,b) = 1/(b-a) int_a^b [P(X_ve <= u) - P(X_var <= u)] du (Fig. 7).

    Uses int_a^b 1{X <= u} du = b - clip(X, a, b), so the integral is exact for the empirical distributions.
    """
    if not a < b:
        raise ValueError("need a < b")
    return float(np.mean(np.clip(x_var, a, b) - np.clip(x_ve, a, b)) / (b - a))


def delta_eel(x_ve: np.ndarray, x_var: np.ndarray, u: float) -> float:
    """Delta EEL(u) = E[(u - X_ve)^+] - E[(u - X_var)^+] (Fig. 7)."""
    return float(np.mean(np.maximum(u - x_ve, 0.0)) - np.mean(np.maximum(u - x_var, 0.0)))


def delta_r(var_ve: float, var_v: float) -> float:
    """Delta_R = (VaR_p(X_ve) - VaR_p(X_V)) / |VaR_p(X_V)|: relative change of the reported VaR (Sec. 5.2)."""
    return (var_ve - var_v) / abs(var_v)


def delta_i(es_q: float, c2: float, var_v: float) -> float:
    """Delta_I = max{ES_q(X_ve) - c2 - VaR_p(X_V), 0} / |VaR_p(X_V)|: overall capital increase (Sec. 5.2)."""
    return max(es_q - c2 - var_v, 0.0) / abs(var_v)
