"""Scenario-based epsilon-constraint problem with budget constraint and box bounds for d assets (Sec. 6).

min_{pi in I} VE_{p,q}^{c1,c2}(pi^T R)  s.t.  E[pi^T R] >= nu,  I = {pi : sum_i pi_i = 1, -u_i <= pi_i <= u_i}.

The empirical VaR is non-convex, so the problem is solved by a multi-start search on a scenario subsample
(epigraph form with kernel-window gradients of VaR and tail-average gradients of ES, solved with SLSQP),
followed by a polish on the full scenario set; every candidate is ranked by the exact empirical risk measure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize

from src.risk_measures import adjusted_var_es, es_empirical, var_empirical


@dataclass(frozen=True)
class MultiAssetSolution:
    """Optimizer output: weights, exact empirical risk value and the realized mean E[pi^T R]."""

    pi: np.ndarray
    risk: float
    mean: float


def exact_risk(returns: np.ndarray, pi: np.ndarray, p: float, q: float, c1: float, c2: float) -> float:
    """Exact empirical risk of pi^T R: VaR_p - c1 if q = 0, ES_p - c2 if q = p, else VE_{p,q}^{c1,c2}."""
    x = returns @ pi
    if q == 0.0:
        return var_empirical(x, p) - c1
    if abs(q - p) < 1e-12:
        return es_empirical(x, p) - c2
    return adjusted_var_es(x, p, q, c1, c2)


def _var_es_with_gradients(
    returns: np.ndarray, pi: np.ndarray, p: float, q: float, window: int
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """VaR_p, ES_q and their (sub)gradients with respect to pi, using the lowest outcomes of x = R pi."""
    n = returns.shape[0]
    x = returns @ pi
    k = min(int(math.ceil(max(p, q) * n)) + window + 2, n - 1)
    idx = np.argpartition(x, k)[:k]
    idx = idx[np.argsort(x[idx])]
    k_var = max(int(math.ceil(p * n - 1e-9)), 1)
    lo, hi = max(k_var - 1 - window, 0), k_var + window
    var = -x[idx[k_var - 1]]
    g_var = -returns[idx[lo:hi]].mean(axis=0)
    m = max(int(math.floor(q * n + 1e-9)), 1) if q > 0 else 1
    es = -x[idx[:m]].mean()
    g_es = -returns[idx[:m]].mean(axis=0)
    return float(var), g_var, float(es), g_es


def _random_feasible_starts(
    mu: np.ndarray, upper: np.ndarray, nu: float, n_starts: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Interior-ish feasible points: midpoints of random vertices of {sum = 1, |pi_i| <= u_i, mu.pi >= nu}."""
    d = mu.size
    bounds = [(-u, u) for u in upper]
    a_eq, b_eq = np.ones((1, d)), [1.0]
    a_ub, b_ub = -mu[None, :], [-nu]
    verts = []
    for _ in range(2 * n_starts):
        res = linprog(rng.standard_normal(d), A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.status != 0:
            raise ValueError(f"nu = {nu} is not attainable within the bounds")
        verts.append(res.x)
    return [0.5 * (verts[2 * i] + verts[2 * i + 1]) for i in range(n_starts)]


def _local_solve(
    returns: np.ndarray,
    mu: np.ndarray,
    upper: np.ndarray,
    nu: float,
    p: float,
    q: float,
    c1: float,
    c2: float,
    pi0: np.ndarray,
    window: int,
    maxiter: int,
) -> np.ndarray:
    """SLSQP in epigraph form min t s.t. VaR_p - c1 <= t, ES_q - c2 <= t (only the VaR row if q = 0)."""
    d = pi0.size
    use_es = q > 0.0
    cache: dict[bytes, tuple[float, np.ndarray, float, np.ndarray]] = {}

    def eval_(z: np.ndarray):
        key = z[:d].tobytes()
        if key not in cache:
            cache.clear()
            cache[key] = _var_es_with_gradients(returns, z[:d], p, q if use_es else p, window)
        return cache[key]

    cons = [
        {"type": "eq", "fun": lambda z: z[:d].sum() - 1.0, "jac": lambda z: np.append(np.ones(d), 0.0)},
        {"type": "ineq", "fun": lambda z: z[:d] @ mu - nu, "jac": lambda z: np.append(mu, 0.0)},
        {"type": "ineq", "fun": lambda z: z[d] - (eval_(z)[0] - c1),
         "jac": lambda z: np.append(eval_(z)[1], 0.0) * -1.0 + np.append(np.zeros(d), 1.0)},
    ]
    if use_es:
        cons.append({"type": "ineq", "fun": lambda z: z[d] - (eval_(z)[2] - c2),
                     "jac": lambda z: np.append(-eval_(z)[3], 1.0)})
    t0 = max(eval_(np.append(pi0, 0.0))[0] - c1, eval_(np.append(pi0, 0.0))[2] - c2 if use_es else -np.inf)
    z0 = np.append(pi0, t0)
    bounds = [(-u, u) for u in upper] + [(None, None)]
    res = minimize(lambda z: z[d], z0, jac=lambda z: np.append(np.zeros(d), 1.0), constraints=cons,
                   bounds=bounds, method="SLSQP", options={"maxiter": maxiter, "ftol": 1e-10})
    return res.x[:d]


def _repair(pi: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Clip to the box; the budget equality is enforced by SLSQP to numerical precision."""
    return np.clip(pi, -upper, upper)


def solve_multiasset(
    returns: np.ndarray,
    upper: np.ndarray,
    nu: float,
    p: float,
    q: float,
    c1: float,
    c2: float,
    n_starts: int,
    window: int,
    search_n: int,
    seed: int,
    maxiter: int = 60,
    n_polish: int = 3,
) -> MultiAssetSolution:
    """Solve the d-asset epsilon-constraint problem; q = 0 selects the plain VaR_p objective."""
    if returns.ndim != 2 or returns.shape[1] != upper.size:
        raise ValueError("returns must be (scenarios x assets) matching the bounds")
    rng = np.random.default_rng(seed)
    mu = returns.mean(axis=0)
    sub = returns[rng.choice(returns.shape[0], size=min(search_n, returns.shape[0]), replace=False)]
    mu_sub = sub.mean(axis=0)
    w_sub = max(int(round(window * sub.shape[0] / returns.shape[0])), 10)
    starts = _random_feasible_starts(mu_sub, upper, nu, n_starts, rng)
    found = [_repair(_local_solve(sub, mu_sub, upper, nu, p, q, c1, c2, s, w_sub, maxiter), upper) for s in starts]
    found = [f for f in found if abs(f.sum() - 1.0) < 1e-6]
    ranked = sorted(found, key=lambda f: exact_risk(sub, f, p, q, c1, c2))[:n_polish]
    polished = [_repair(_local_solve(returns, mu, upper, nu, p, q, c1, c2, f, window, maxiter), upper) for f in ranked]
    cands = [c for c in polished + ranked if abs(c.sum() - 1.0) < 1e-6 and c @ mu >= nu - 1e-6]
    if not cands:
        raise ValueError("no feasible candidate found")
    best = min(cands, key=lambda c: exact_risk(returns, c, p, q, c1, c2))
    return MultiAssetSolution(best, exact_risk(returns, best, p, q, c1, c2), float(best @ mu))
