"""Experiment 5: adjusted VaR-ES arbitrage regions for a lognormal one-asset market (Sec. 3, Ex. 3.7, Fig. 2)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from src import config as C
from src.arbitrage import (
    ARBITRAGE_NOT_STRONG,
    NO_ARBITRAGE,
    NOT_APPLICABLE,
    STRONG_ARBITRAGE,
    boundary_m,
    classify,
    criterion_value,
)


def region_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classification on the (sigma_1, m) grid of Fig. 2 (sigma_1 > 0)."""
    sig = np.linspace(1e-3, C.E5_SIGMA_MAX, C.E5_GRID_POINTS)
    m = np.linspace(0.0, C.E5_M_MAX, C.E5_GRID_POINTS)
    s_mesh, m_mesh = np.meshgrid(sig, m)
    cls = classify(m_mesh, s_mesh, C.E5_VAR_LEVEL, C.E5_ES_LEVEL, C.E5_RISK_FREE, C.E5_BOUNDARY_TOL)
    return sig, m, cls


def sample_points_table() -> pd.DataFrame:
    """Classification at the (sigma_1, m) values listed with Fig. 2, and the boundary m(sigma_1)."""
    rows = []
    for s, m in C.E5_FIG2_AXIS_POINTS:
        s_eff = max(s, 1e-6)
        a = float(criterion_value(m, s_eff, C.E5_VAR_LEVEL, C.E5_ES_LEVEL))
        cls = int(classify(np.array(m), np.array(s_eff), C.E5_VAR_LEVEL, C.E5_ES_LEVEL, C.E5_RISK_FREE, C.E5_BOUNDARY_TOL))
        bm = float(boundary_m(np.array(s_eff), C.E5_VAR_LEVEL, C.E5_ES_LEVEL, C.E5_RISK_FREE))
        rows.append((s, m, a, -C.E5_RISK_FREE, bm, cls))
    return pd.DataFrame(rows, columns=["sigma_1", "m", "A", "minus_r", "boundary_m", "class"])


def plot_regions(sig: np.ndarray, m: np.ndarray, cls: np.ndarray, path: str) -> None:
    """Static Fig. 2: no-arbitrage / strong-arbitrage regions in the (sigma_1, m) plane."""
    fig, ax = plt.subplots(figsize=(7, 5))
    cmap = ListedColormap(["#dddddd", "#9ecae1", "#fdae6b"])
    shown = np.where(cls == NOT_APPLICABLE, -1, cls)
    ax.pcolormesh(sig, m, shown, cmap=cmap, vmin=-1, vmax=2, shading="auto")
    ax.plot(sig, boundary_m(sig, C.E5_VAR_LEVEL, C.E5_ES_LEVEL, C.E5_RISK_FREE), "k-", lw=1.2)
    pts = np.array(C.E5_FIG2_AXIS_POINTS)
    ax.plot(pts[:, 0], pts[:, 1], "k.", ms=5)
    ax.set_xlabel("$\\sigma_1$")
    ax.set_ylabel("$m$")
    ax.set_xlim(0, C.E5_SIGMA_MAX)
    ax.set_ylim(0, C.E5_M_MAX)
    ax.set_title("$VE^{c_1,c_2}_{0.5\\%,2.5\\%}$-arbitrage regions, $r=2\\%$")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#dddddd"),
        plt.Rectangle((0, 0), 1, 1, color="#9ecae1"),
        plt.Rectangle((0, 0), 1, 1, color="#fdae6b"),
    ]
    ax.legend(
        handles,
        ["$\\mu_1 \\leq r$ (outside Ex. 3.7)", "no adjusted VaR-ES arbitrage", "strong adjusted VaR-ES arbitrage"],
        loc="upper left",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    sig, m, cls = region_grid()
    pts = sample_points_table()
    valid = cls != NOT_APPLICABLE
    shares = {
        "share_no_arbitrage": float(np.mean(cls[valid] == NO_ARBITRAGE)),
        "share_arbitrage_not_strong": float(np.mean(cls[valid] == ARBITRAGE_NOT_STRONG)),
        "share_strong_arbitrage": float(np.mean(cls[valid] == STRONG_ARBITRAGE)),
        "share_mu_le_r": float(np.mean(~valid)),
    }
    sigma_grid = np.array([0.05, 0.10, 0.15, 0.20, 0.22, 0.25, 0.30, 0.35, 0.40])
    boundary = pd.DataFrame(
        {"sigma_1": sigma_grid, "boundary_m": boundary_m(sigma_grid, C.E5_VAR_LEVEL, C.E5_ES_LEVEL, C.E5_RISK_FREE)}
    )
    pts.to_csv(f"{C.RESULTS_DIR}/exp5_sample_points.csv", index=False)
    boundary.to_csv(f"{C.RESULTS_DIR}/exp5_boundary.csv", index=False)
    with open(f"{C.RESULTS_DIR}/exp5_summary.json", "w") as fh:
        json.dump(shares, fh, indent=2)
    plot_regions(sig, m, cls, f"{C.RESULTS_DIR}/exp5_fig2_regions.png")
    print(pts.to_string(index=False))
    print(boundary.to_string(index=False))
    print(json.dumps(shares, indent=2))


if __name__ == "__main__":
    main()
