"""Scenario-based (empirical) mean-risk portfolio selection for the Monte Carlo markets of Sec. 5 and 6.

The epsilon-constraint problem (3.1) min_{pi in I, E[X_pi] >= nu} rho(X_pi) is solved on one fixed scenario
matrix (common random numbers). VaR_p and ES_q of a portfolio are evaluated with the empirical estimators of
``src.risk_measures``; evaluations are cached per portfolio on a fixed grid of ES levels so that many
(q, c2) problems share the same scenario evaluations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.risk_measures import es_curve_from_tail

SLACK_STEP_FACTOR = 5.0  # coarser line spacing for the slack > 0 lines (search heuristic)
Z_STEP = 0.005  # spacing of the cached ES-level grid (0.5%): all levels used in Sec. 5 are multiples of it


@dataclass
class ScenarioMarket:
    """N scenarios of simple returns, risk-free rate and a cache of risk profiles per portfolio."""

    returns: np.ndarray  # (N, d) simple returns R
    risk_free: float
    var_level: float  # p of the VaR component
    max_q: float = 0.10  # largest ES level that is cached
    cache: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.returns.ndim != 2:
            raise ValueError("returns must be a 2-d array (scenarios x assets)")
        self.excess = self.returns - self.risk_free
        self.mu = self.excess.mean(axis=0)  # empirical E[R - r]
        self.n = self.returns.shape[0]
        self.q_grid = Z_STEP * np.arange(1, int(round(self.max_q / Z_STEP)) + 1)
        self._k_tail = int(math.floor(self.max_q * self.n + 1e-9)) + 2

    def payoff(self, pi: np.ndarray) -> np.ndarray:
        """X_pi = pi^T (R - r 1) for all scenarios."""
        return self.excess @ np.asarray(pi, dtype=float)

    def profile(self, pi: np.ndarray) -> np.ndarray:
        """[VaR_p, ES_{q_1}, ..., ES_{q_K}] of X_pi (cached); q_k = Z_STEP * k."""
        pi = np.asarray(pi, dtype=float)
        key = tuple(np.round(pi, 10))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        x = self.payoff(pi)
        tail = np.sort(np.partition(x, self._k_tail - 1)[: self._k_tail])
        k_var = max(math.ceil(self.var_level * self.n - 1e-9), 1)
        var = -tail[k_var - 1]
        es = es_curve_from_tail(tail, self.n, self.q_grid)
        out = np.concatenate(([var], es))
        self.cache[key] = out
        return out

    def var_of(self, prof: np.ndarray) -> float:
        """VaR_p component of a cached profile."""
        return float(prof[0])

    def es_of(self, prof: np.ndarray, q: float) -> float:
        """ES_q component of a cached profile; q must be a multiple of Z_STEP within the grid."""
        k = int(round(q / Z_STEP))
        if abs(k * Z_STEP - q) > 1e-9 or not 1 <= k <= len(self.q_grid):
            raise ValueError(f"ES level {q} is not on the cached grid")
        return float(prof[k])

    def risk_functional(self, q: float, c1: float, c2: float) -> Callable[[np.ndarray], float]:
        """Return pi -> VE_{p,q}^{c1,c2}(X_pi); q = 0 means the plain VaR_p - c1; q = p means ES_p - c2."""
        if q == 0.0:
            return lambda prof: self.var_of(prof) - c1
        if abs(q - self.var_level) < 1e-12:
            return lambda prof: self.es_of(prof, q) - c2
        if q < self.var_level:
            raise ValueError("ES level q must be 0 or at least the VaR level p")
        return lambda prof: max(self.var_of(prof) - c1, self.es_of(prof, q) - c2)


def line_geometry(mu: np.ndarray, nu: float, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Base point pi0, unit tangent tau and the interval [t_min, t_max] of the line {pi : pi.mu = nu} in [lo,hi]^2."""
    if mu.shape != (2,):
        raise ValueError("line search is implemented for two assets")
    pi0 = nu * mu / float(mu @ mu)
    tau = np.array([-mu[1], mu[0]]) / float(np.linalg.norm(mu))
    t_min, t_max = -np.inf, np.inf
    for i in range(2):
        if abs(tau[i]) < 1e-14:
            continue
        a, b = (lo - pi0[i]) / tau[i], (hi - pi0[i]) / tau[i]
        t_min, t_max = max(t_min, min(a, b)), min(t_max, max(a, b))
    if t_min > t_max:
        raise ValueError("the constraint line does not meet the box")
    return pi0, tau, float(t_min), float(t_max)


@dataclass(frozen=True)
class Solution:
    """Optimizer output: weights, risk value and the slack E[X_pi] - nu."""

    pi: np.ndarray
    risk: float
    slack: float


def solve_epsilon_constraint_2d(
    market: ScenarioMarket,
    risk: Callable[[np.ndarray], float],
    nu: float,
    lo: float,
    hi: float,
    coarse_step: float = 0.002,
    n_refine_rounds: int = 3,
    refine_points: int = 81,
) -> Solution:
    """Solve min risk(X_pi) s.t. E[X_pi] >= nu, pi in [lo, hi]^2 on the scenario set.

    The risk is non-convex (empirical VaR), so the search is global along the constraint line
    {pi : pi.mu = nu} (dense grid of step ``coarse_step`` in pi-space, then repeated local refinement),
    after which the same is done for positive slack values on a coarse grid; the best candidate is returned.
    """
    mu = market.mu
    if nu > 0 and not _feasible_point_exists(mu, nu, lo, hi):
        raise ValueError(f"nu = {nu} is not attainable in [{lo}, {hi}]^2")
    best: Solution | None = None
    for slack in _slack_levels(nu, mu, lo, hi):
        step = coarse_step if slack == 0.0 else SLACK_STEP_FACTOR * coarse_step
        cand = _search_line(market, risk, nu + slack, lo, hi, step, n_refine_rounds, refine_points)
        if cand is not None and (best is None or cand.risk < best.risk - 1e-14):
            best = Solution(cand.pi, cand.risk, float(cand.pi @ mu - nu))
    if best is None:
        raise ValueError("no feasible portfolio found")
    return best


def _feasible_point_exists(mu: np.ndarray, nu: float, lo: float, hi: float) -> bool:
    corners = np.array([[a, b] for a in (lo, hi) for b in (lo, hi)])
    return bool((corners @ mu).max() >= nu - 1e-12)


def _slack_levels(nu: float, mu: np.ndarray, lo: float, hi: float) -> list[float]:
    """Slack values tested in addition to the binding constraint (slack 0)."""
    corners = np.array([[a, b] for a in (lo, hi) for b in (lo, hi)])
    max_ret = float((corners @ mu).max())
    levels = [0.0]
    for frac in (0.25, 0.5, 0.75, 1.0):
        s = frac * (max_ret - nu)
        if s > 1e-9:
            levels.append(s)
    return levels


def _search_line(
    market: ScenarioMarket,
    risk: Callable[[np.ndarray], float],
    level: float,
    lo: float,
    hi: float,
    coarse_step: float,
    n_rounds: int,
    n_points: int,
) -> Solution | None:
    try:
        pi0, tau, t_min, t_max = line_geometry(market.mu, level, lo, hi)
    except ValueError:
        return None
    n_coarse = max(int(math.ceil((t_max - t_min) / coarse_step)) + 1, 2)
    ts = np.linspace(t_min, t_max, n_coarse)
    vals = np.array([risk(market.profile(pi0 + t * tau)) for t in ts])
    j = int(np.argmin(vals))
    t_best, v_best = float(ts[j]), float(vals[j])
    half = (t_max - t_min) / (n_coarse - 1)
    for _ in range(n_rounds):
        grid = np.clip(np.linspace(t_best - half, t_best + half, n_points), t_min, t_max)
        v = np.array([risk(market.profile(pi0 + t * tau)) for t in grid])
        k = int(np.argmin(v))
        if v[k] <= v_best:
            t_best, v_best = float(grid[k]), float(v[k])
        half = half * 2.0 / (n_points - 1)
    pi = pi0 + t_best * tau
    return Solution(pi, v_best, float(pi @ market.mu - level))
