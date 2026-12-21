"""Monte Carlo scenario generators for the simulated markets of the paper (Sec. 4, 5 and 6)."""
from __future__ import annotations

import numpy as np


def simulate_lognormal_returns(n: int, log_mean: float, log_var: float, seed: int) -> np.ndarray:
    """Draw n simple returns R of one asset with log(1 + R) ~ N(log_mean, log_var) (Sec. 4)."""
    rng = np.random.default_rng(seed)
    return np.exp(log_mean + np.sqrt(log_var) * rng.standard_normal(n)) - 1.0


def black_scholes_moments(
    risk_free: float, lam: np.ndarray, sigma: np.ndarray, horizon: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mean vector and covariance matrix of the Gaussian log-returns of the Black-Scholes market (Sec. 5).

    dS_i = S_i((r + sum_j sigma_ij lambda_j) dt + sum_j sigma_ij dW_j)  =>
    log(S_i(T)/S_i(0)) ~ N((r + (sigma lambda)_i - 0.5 (sigma sigma^T)_ii) T, (sigma sigma^T)_ij T).
    """
    lam = np.asarray(lam, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    cov = sigma @ sigma.T * horizon
    mean = (risk_free + sigma @ lam - 0.5 * np.diag(sigma @ sigma.T)) * horizon
    return mean, cov


def simulate_multivariate_lognormal_returns(
    n: int, log_mean: np.ndarray, log_cov: np.ndarray, seed: int
) -> np.ndarray:
    """Draw n vectors of simple returns R = exp(Z) - 1 with Z ~ N(log_mean, log_cov)."""
    log_mean = np.asarray(log_mean, dtype=float)
    log_cov = np.asarray(log_cov, dtype=float)
    d = log_mean.shape[0]
    if log_cov.shape != (d, d):
        raise ValueError("covariance shape does not match the mean vector")
    rng = np.random.default_rng(seed)
    # Eigen-decomposition tolerates exactly singular covariances (e.g. an all-zero asset row).
    w, v = np.linalg.eigh(log_cov)
    factor = v * np.sqrt(np.clip(w, 0.0, None))
    z = rng.standard_normal((n, d)) @ factor.T + log_mean
    return np.expm1(z)


def simulate_black_scholes_returns(
    n: int, risk_free: float, lam: np.ndarray, sigma: np.ndarray, horizon: float, seed: int
) -> np.ndarray:
    """Draw n one-period simple returns R^i = S_i(T)/S_i(0) - 1 of the Black-Scholes market (Sec. 5.1)."""
    mean, cov = black_scholes_moments(risk_free, lam, sigma, horizon)
    return simulate_multivariate_lognormal_returns(n, mean, cov, seed)
