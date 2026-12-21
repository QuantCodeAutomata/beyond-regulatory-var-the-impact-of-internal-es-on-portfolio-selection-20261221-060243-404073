"""Scalarization vs. epsilon-constraint in the one-asset lognormal market (paper Sec. 4, Fig. 3).

Market: X_pi = pi * (R^1 - r), pi in [0, 1], 1 + R^1 ~ LN(m, s2). By positive homogeneity VaR_p(X_pi) = pi
VaR_p(R^1 - r) and ES_q(X_pi) = pi ES_q(R^1 - r) for pi >= 0, so every risk measure used here is a
piecewise-linear convex function of pi.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.risk_measures import lognormal_es, lognormal_var


@dataclass(frozen=True)
class LognormalMarket:
    """Constants of the one-period lognormal market (Sec. 4)."""

    r: float
    m: float
    s2: float
    var_level: float
    es_level: float

    @property
    def excess_mean(self) -> float:
        """mu_1 - r with mu_1 = exp(m + s2/2) - 1."""
        return float(np.exp(self.m + 0.5 * self.s2) - 1.0 - self.r)

    @property
    def var_const(self) -> float:
        """V = VaR_p(R^1 - r) (cash additivity: VaR_p(R^1) + r)."""
        return lognormal_var(self.var_level, self.m, self.s2) + self.r

    @property
    def es_const(self) -> float:
        """E = ES_q(R^1 - r)."""
        return lognormal_es(self.es_level, self.m, self.s2) + self.r


def risk_of_pi(pi: np.ndarray | float, mkt: LognormalMarket, measure: str, c1: float, c2: float) -> np.ndarray:
    """rho(X_pi) for pi >= 0: 'es' -> pi*E; 've' -> max{pi*V - c1, pi*E - c2}."""
    pi = np.asarray(pi, dtype=float)
    if np.any(pi < 0):
        raise ValueError("closed forms require pi >= 0")
    if measure == "es":
        return pi * mkt.es_const
    if measure == "ve":
        return np.maximum(pi * mkt.var_const - c1, pi * mkt.es_const - c2)
    raise ValueError(f"unknown measure {measure}")


def scalarization_objective(
    pi: np.ndarray | float, gamma: float, mkt: LognormalMarket, measure: str, c1: float, c2: float
) -> np.ndarray:
    """(1 - gamma) E[X_pi] - gamma rho(X_pi) (paper Eq. (3.2))."""
    pi = np.asarray(pi, dtype=float)
    return (1.0 - gamma) * pi * mkt.excess_mean - gamma * risk_of_pi(pi, mkt, measure, c1, c2)


def scalarization_solution_set(
    gamma: float, mkt: LognormalMarket, measure: str, c1: float, c2: float, tol: float = 1e-9
) -> tuple[float, float]:
    """Exact solution set [lo, hi] of the scalarization problem over pi in [0, 1].

    The objective is concave and piecewise linear with kinks at pi = 0, the breakpoint
    pi* = (c1 - c2)/(V - E) (adjusted VaR-ES, Prop. 4.6) and pi = 1, so the argmax set is the convex hull
    of the maximizing points among these candidates.
    """
    candidates = [0.0, 1.0]
    if measure == "ve":
        denom = mkt.var_const - mkt.es_const
        if abs(denom) > 0:
            pi_star = (c1 - c2) / denom
            if 0.0 < pi_star < 1.0:
                candidates.append(pi_star)
    cand = np.array(sorted(candidates))
    values = scalarization_objective(cand, gamma, mkt, measure, c1, c2)
    best = values.max()
    argmax = cand[values >= best - tol]
    return float(argmax.min()), float(argmax.max())


def scalarization_grid_solution(
    gamma: float, mkt: LognormalMarket, measure: str, c1: float, c2: float, n_grid: int, tol: float = 1e-9
) -> tuple[float, float]:
    """Numerical solution set (min, max of the grid argmax set) from a pi-grid on [0, 1]."""
    grid = np.linspace(0.0, 1.0, n_grid)
    values = scalarization_objective(grid, gamma, mkt, measure, c1, c2)
    argmax = grid[values >= values.max() - tol]
    return float(argmax.min()), float(argmax.max())


def es_critical_gamma(mkt: LognormalMarket) -> float:
    """gamma at which D_q(gamma) = mu_1 - r - gamma (mu_1 + ES_q(R^1)) = 0 (Cor. 4.5)."""
    mu1 = mkt.excess_mean + mkt.r
    es_r1 = mkt.es_const - mkt.r
    return mkt.excess_mean / (mu1 + es_r1)


def epsilon_constraint_solution(
    nu: float, mkt: LognormalMarket, measure: str, c1: float, c2: float, n_grid: int
) -> tuple[float, float]:
    """Analytic and grid solution of min rho(X_pi) s.t. E[X_pi] >= nu, pi in [0,1] (Eq. (3.1)).

    Returns (analytic, grid). Analytic solution: pi = nu / (mu_1 - r) (risk is increasing in pi here).
    """
    if nu > mkt.excess_mean + 1e-12:
        raise ValueError("nu is not attainable")
    analytic = min(1.0, nu / mkt.excess_mean)
    grid = np.linspace(0.0, 1.0, n_grid)
    feasible = grid * mkt.excess_mean >= nu - 1e-12
    risk = np.where(feasible, risk_of_pi(grid, mkt, measure, c1, c2), np.inf)
    return float(analytic), float(grid[int(np.argmin(risk))])
