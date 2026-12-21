"""Calibration helpers for the 2020 empirical study (Sec. 6, Tab. 3, Fig. 9)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C


def covariance_from_upper(upper: tuple[float, ...], d: int) -> np.ndarray:
    """Symmetric d x d matrix from its row-wise upper triangle (diagonal included)."""
    if len(upper) != d * (d + 1) // 2:
        raise ValueError("wrong number of upper-triangle entries")
    m = np.zeros((d, d))
    m[np.triu_indices(d)] = upper
    return m + m.T - np.diag(np.diag(m))


def table3_moments(half: str) -> tuple[np.ndarray, np.ndarray]:
    """Annualized mean and covariance of the log-returns reported in Tab. 3 for 'H1' or 'H2'."""
    if half == "H1":
        mean, upper = C.E4_TABLE3_MEAN_H1, C.E4_TABLE3_COV_UPPER_H1
    elif half == "H2":
        mean, upper = C.E4_TABLE3_MEAN_H2, C.E4_TABLE3_COV_UPPER_H2
    else:
        raise ValueError("half must be 'H1' or 'H2'")
    return np.array(mean), covariance_from_upper(upper, len(mean))


def daily_log_returns(closes: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Daily log-returns on the dates where all assets have a close."""
    px = closes[list(columns)].dropna()
    return np.log(px).diff().dropna()


def annualized_moments(log_returns: pd.DataFrame, days: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample mean and covariance of daily log-returns scaled by the number of trading days per year."""
    if len(log_returns) < 2:
        raise ValueError("need at least two observations")
    return log_returns.mean().to_numpy() * days, log_returns.cov().to_numpy() * days
